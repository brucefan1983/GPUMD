/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Major contributors:
  Benrui Tang: Initial implementation.
  Zheyong Fan: Fix XYZ header parsing and uniform sampling on the deposition plane.
------------------------------------------------------------------------------*/

#include "deposition.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

void Deposition::copy_file(const std::string& in_file, const std::string& out_file)
{
  std::ifstream in(in_file, std::ios::binary);
  std::ofstream out(out_file, std::ios::binary);
  if (!in || !out) {
    std::cout << "Failed to open " << in_file << " for copy to " << out_file << "." << std::endl;
    exit(1);
  }
  out << in.rdbuf();
}

static int
get_deposit_atom_type(const std::string& token, const std::vector<std::string>& atom_symbols)
{
  int atom_type = 0;
  if (is_valid_int(token, &atom_type)) {
    PRINT_INPUT_ERROR("deposit atom species should be specified using an element symbol.\n");
  }

  for (int n = 0; n < static_cast<int>(atom_symbols.size()); ++n) {
    if (atom_symbols[n] == token) {
      return n;
    }
  }

  std::string error = "deposit atom species " + token + " is not supported by the potential file.";
  PRINT_INPUT_ERROR(error.c_str());
  return -1;
}

void Deposition::parse_deposition(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();

  if (num_param < 6) {
    PRINT_INPUT_ERROR("deposit should have at least 5 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &interval)) {
    PRINT_INPUT_ERROR("deposit interval should be an integer.\n");
  }
  if (interval <= 0) {
    PRINT_INPUT_ERROR("deposit interval should be positive.\n");
  }

  if (!is_valid_int(tokens[2], &direction)) {
    PRINT_INPUT_ERROR("deposit direction should be -1 or 0 (x), 1 (y), 2 (z).\n");
  }
  if (direction < -1 || direction > 2) {
    PRINT_INPUT_ERROR("deposit direction should be -1 or 0 (x), 1 (y), 2 (z).\n");
  }

  if (!is_valid_real(tokens[3], &height_min)) {
    PRINT_INPUT_ERROR("deposit height should be a real number.\n");
  }
  if (direction >= 0 && height_min <= 0) {
    PRINT_INPUT_ERROR("deposit height_min should be positive.\n");
  }

  int idx = 4;
  if (tokens[idx] == "atom" || tokens[idx] == "file") {
    height_max = height_min;
    has_height_range = false;
  } else {
    if (!is_valid_real(tokens[idx], &height_max)) {
      PRINT_INPUT_ERROR("deposit height_max should be a real number, 'atom', or 'file'.\n");
    }
    if (direction >= 0 && height_max < height_min) {
      PRINT_INPUT_ERROR("deposit height_max should >= height_min.\n");
    }
    has_height_range = true;
    ++idx;
  }

  if (idx >= num_param || (tokens[idx] != "atom" && tokens[idx] != "file")) {
    PRINT_INPUT_ERROR("deposit should have 'atom' or 'file' keyword.\n");
  }

  if (tokens[idx] == "atom") {
    if (direction == -1) {
      PRINT_INPUT_ERROR("deposit with direction=-1 does not support 'atom' mode.\n");
    }
    has_file = false;
    ++idx;

    atom_types.clear();
    num_atoms.clear();
    velocities.clear();
    masses.clear();
    while (idx < num_param) {
      if (idx + 3 > num_param) {
        PRINT_INPUT_ERROR("deposit atom species requires element, number, and velocity.\n");
      }

      int atom_type = get_deposit_atom_type(tokens[idx], atom_symbols);
      register_compact_nep_required_species(atom_symbols[atom_type]);
      ++idx;

      int number = 0;
      if (!is_valid_int(tokens[idx], &number)) {
        PRINT_INPUT_ERROR("deposit num_atoms should be an integer.\n");
      }
      if (number <= 0) {
        PRINT_INPUT_ERROR("deposit num_atoms should be positive.\n");
      }
      ++idx;

      double velocity = 0.0;
      if (!is_valid_real(tokens[idx], &velocity)) {
        PRINT_INPUT_ERROR("deposit velocity should be a real number.\n");
      }
      ++idx;

      double mass = 0.0;
      if (idx < num_param && is_valid_real(tokens[idx], &mass)) {
        if (mass <= 0) {
          PRINT_INPUT_ERROR("deposit mass should be positive.\n");
        }
        ++idx;
      }

      atom_types.emplace_back(atom_type);
      num_atoms.emplace_back(number);
      velocities.emplace_back(velocity);
      masses.emplace_back(mass);
    }

    if (atom_types.empty()) {
      PRINT_INPUT_ERROR("deposit should have at least one atom species.\n");
    }
  } else {
    has_file = true;
    ++idx;
    if (idx >= num_param) {
      PRINT_INPUT_ERROR("deposit file keyword should be followed by a file name.\n");
    }
    add_atom_file = tokens[idx];
    ++idx;

    if (direction < 0) {
      if (idx != num_param) {
        PRINT_INPUT_ERROR(
          "deposit file mode with direction=-1 should not have parameters after the file name.\n");
      }
      has_file_velocity = false;
    } else {
      if (idx >= num_param) {
        PRINT_INPUT_ERROR("deposit file mode with a direction should be followed by a velocity.\n");
      }
      if (!is_valid_real(tokens[idx], &file_velocity)) {
        PRINT_INPUT_ERROR("deposit file velocity should be a real number.\n");
      }
      has_file_velocity = true;
      ++idx;
      if (idx != num_param) {
        PRINT_INPUT_ERROR(
          "deposit file mode should not have extra parameters after the velocity.\n");
      }
    }
    read_file_atoms();
  }
}

static int
find_property(const std::vector<std::pair<std::string, int>>& properties, const std::string& name)
{
  for (const auto& property : properties) {
    if (property.first == name) {
      return property.second;
    }
  }
  return 0;
}

static std::vector<std::pair<std::string, int>>
read_deposition_header(std::ifstream& input, int& count, std::string& line, Box& box)
{
  const auto first = get_tokens(input);
  count = first.size() == 1 ? get_int_from_token(first[0], __FILE__, __LINE__) : 0;
  if (count <= 0) {
    PRINT_INPUT_ERROR("Invalid atom count in the xyz file for deposit.");
  }
  std::getline(input, line);
  auto fields = get_tokens_without_unwanted_spaces(line);
  for (auto& field : fields) {
    convert_to_lowercase(field);
  }

  bool has_lattice = false;
  std::string properties;
  const std::string lattice_key = "lattice=";
  const std::string properties_key = "properties=";
  for (size_t n = 0; n < fields.size(); ++n) {
    if (fields[n].find(lattice_key) == 0) {
      if (
        has_lattice || fields.size() - n < 9 || fields[n].find("lattice=\"") != 0 ||
        fields[n + 8].back() != '"') {
        PRINT_INPUT_ERROR("deposit requires one quoted lattice with nine values in the xyz file.");
      }
      has_lattice = true;
      fields[n].erase(0, lattice_key.size() + 1);
      fields[n + 8].pop_back();
      for (int m = 0; m < 9; ++m) {
        if (!is_valid_real(fields[n + m], &box.cpu_h[3 * (m % 3) + m / 3])) {
          PRINT_INPUT_ERROR("Invalid lattice value in the xyz file for deposit.");
        }
      }
      n += 8;
    } else if (fields[n].find(properties_key) == 0) {
      if (!properties.empty() || fields[n].size() == properties_key.size()) {
        PRINT_INPUT_ERROR("deposit requires one nonempty properties field in the xyz file.");
      }
      properties = fields[n].substr(properties_key.size());
    }
  }
  if (!has_lattice) {
    PRINT_INPUT_ERROR("Missing lattice in the xyz file for deposit.");
  }
  const double volume = box.get_volume();
  if (!std::isfinite(volume) || volume == 0.0) {
    PRINT_INPUT_ERROR(
      "Invalid lattice in the xyz file for deposit: expected a finite nonzero volume.");
  }

  box.get_inverse();
  for (int n = 9; n < 18; ++n) {
    if (!std::isfinite(box.cpu_h[n])) {
      PRINT_INPUT_ERROR("Invalid inverse lattice in the xyz file for deposit.");
    }
  }

  if (
    properties.empty() || properties.front() == ':' || properties.back() == ':' ||
    properties.find("::") != std::string::npos) {
    PRINT_INPUT_ERROR("Missing or invalid properties in the xyz file for deposit.");
  }
  std::replace(properties.begin(), properties.end(), ':', ' ');
  const auto tokens = get_tokens(properties);
  if (tokens.size() % 3 != 0) {
    PRINT_INPUT_ERROR("Incomplete properties in the xyz file for deposit.");
  }
  std::vector<std::pair<std::string, int>> result;
  int columns = 0;
  for (size_t k = 0; k < tokens.size(); k += 3) {
    const int width = get_int_from_token(tokens[k + 2], __FILE__, __LINE__);
    if (width < 1 || width > INT_MAX - columns) {
      PRINT_INPUT_ERROR("Invalid property column count in the xyz file for deposit.");
    }
    if (find_property(result, tokens[k])) {
      PRINT_INPUT_ERROR("Duplicate property in the xyz file for deposit.");
    }
    columns += width;
    result.emplace_back(tokens[k], width);
  }
  return result;
}

static int get_deposition_axis(const Box& box, int direction)
{
  int axis = -1;
  int count = 0;
  for (int j = 0; j < 3; ++j) {
    if (box.cpu_h[3 * direction + j] != 0.0) {
      axis = j;
      ++count;
    }
  }
  if (count != 1) {
    PRINT_INPUT_ERROR(
      "deposit atom requires two cell vectors perpendicular to the deposition direction.");
  }
  return axis;
}

void Deposition::analyze_run(const RunInput& run_input)
{
  bool has_deposit = false;
  bool has_run = false;
  int total_steps = 0;
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty())
      continue;
    if (tokens[0] == "deposit") {
      if (has_deposit)
        PRINT_INPUT_ERROR("deposit should appear only once in run.in.\n");
      parse_deposition(tokens);
      has_deposit = true;
    } else if (tokens[0] == "run") {
      if (has_run)
        PRINT_INPUT_ERROR("run should appear only once in run.in when deposit is used.\n");
      if (tokens.size() != 2 || !is_valid_int(tokens[1], &total_steps))
        PRINT_INPUT_ERROR("number of steps should be an integer.\n");
      has_run = true;
    } else if (has_run && line.first_subrun_only()) {
      PRINT_INPUT_ERROR((tokens[0] + " should appear before run when deposit is used.").c_str());
    }
  }
  if (!has_run)
    PRINT_INPUT_ERROR("run.in should contain a run keyword when deposit is used.");

  if (total_steps % interval != 0) {
    PRINT_INPUT_ERROR("total steps should be divisible by deposition interval.\n");
  }
  const int deposit_runs = total_steps / interval;
  if (deposit_runs < 1) {
    PRINT_INPUT_ERROR("total steps should be at least the deposition interval.\n");
  }

  num_subruns = has_vel_ ? deposit_runs : deposit_runs + 1;
}

void Deposition::read_file_atoms()
{
  std::ifstream input(add_atom_file);
  if (!input.is_open()) {
    std::cout << "Failed to open " << add_atom_file << "." << std::endl;
    exit(1);
  }

  file_atoms.clear();
  std::string raw_line;
  while (std::getline(input, raw_line)) {
    const size_t comment_pos = raw_line.find('#');
    const std::string line =
      (comment_pos == std::string::npos) ? raw_line : raw_line.substr(0, comment_pos);
    std::vector<std::string> tokens = get_tokens(line);
    if (tokens.empty()) {
      continue;
    }

    if (tokens.size() != 7 && tokens.size() != 8) {
      PRINT_INPUT_ERROR("deposit file should have 7 columns: element x y z vx vy vz (plus an "
                        "optional mass column).\n");
    }

    FileAtom fa;
    fa.type = get_deposit_atom_type(tokens[0], atom_symbols);
    register_compact_nep_required_species(atom_symbols[fa.type]);
    for (int d = 0; d < 3; ++d) {
      if (!is_valid_real(tokens[1 + d], &fa.pos[d])) {
        PRINT_INPUT_ERROR("deposit file position should be a real number.\n");
      }
    }
    for (int d = 0; d < 3; ++d) {
      if (!is_valid_real(tokens[4 + d], &fa.vel[d])) {
        PRINT_INPUT_ERROR("deposit file velocity should be a real number.\n");
      }
    }
    fa.mass = 0.0;
    if (tokens.size() == 8) {
      if (!is_valid_real(tokens[7], &fa.mass)) {
        PRINT_INPUT_ERROR("deposit file mass should be a real number.\n");
      }
      if (fa.mass <= 0) {
        PRINT_INPUT_ERROR("deposit file mass should be positive.\n");
      }
    }

    file_atoms.emplace_back(fa);
  }
  input.close();

  if (file_atoms.empty()) {
    PRINT_INPUT_ERROR("deposit file should have at least one atom.\n");
  }
}

double Deposition::sample_height(std::uniform_real_distribution<double>& dist01)
{
  return has_height_range ? height_min + dist01(rng_) * (height_max - height_min) : height_min;
}

void Deposition::add_atom_line(
  std::ostream& out,
  const std::vector<std::pair<std::string, int>>& properties,
  int atom_type,
  const double pos[3],
  const double vel[3],
  double mass) const
{
  if (atom_type >= int(atom_symbols.size())) {
    PRINT_INPUT_ERROR(
      "deposit atom_type exceeds the number of atom types in the potential file.\n");
  }
  const std::string symbol = atom_symbols[atom_type];

  std::ostringstream atom_line;
  atom_line << std::setprecision(10);

  for (size_t p = 0; p < properties.size(); ++p) {
    const std::string& name = properties[p].first;
    const int length = properties[p].second;
    const char* sep = (p == 0) ? "" : " ";
    if (name == "species") {
      atom_line << sep << symbol;
    } else if (name == "pos") {
      for (int d = 0; d < 3; ++d) {
        atom_line << ((p == 0 && d == 0) ? "" : " ") << pos[d];
      }
    } else if (name == "mass") {
      atom_line << sep << ((mass > 0.0) ? mass : Atom::default_mass(symbol));
    } else if (name == "vel") {
      for (int d = 0; d < 3; ++d) {
        atom_line << ((p == 0 && d == 0) ? "" : " ") << vel[d];
      }
    } else if (name == "group") {
      for (int g = 0; g < length; ++g) {
        atom_line << ((p == 0 && g == 0) ? "" : " ") << deposited_groups_[g];
      }
    } else {
      const std::string error =
        "deposit does not support the '" + name + "' property in the xyz file.";
      PRINT_INPUT_ERROR(error.c_str());
    }
  }
  out << atom_line.str() << "\n";
}

void Deposition::deposit(const std::string& input_xyz, const std::string& output_xyz)
{
  std::ifstream input(input_xyz);
  if (!input) {
    std::cout << "Failed to open " << input_xyz << "." << std::endl;
    exit(1);
  }

  int original_num_atoms;
  std::string comment_line;
  Box box;
  const auto properties = read_deposition_header(input, original_num_atoms, comment_line, box);
  const int axis = has_file ? -1 : get_deposition_axis(box, direction);
  const int num_group_methods = find_property(properties, "group");
  const bool has_group = num_group_methods > 0;
  int group_offset = -1;
  int column_offset = 0;
  for (const auto& property : properties) {
    if (property.first == "group") {
      group_offset = column_offset;
      break;
    }
    column_offset += property.second;
  }

  size_t total_new_atoms = 0;
  if (has_file) {
    total_new_atoms = file_atoms.size();
  } else {
    for (const int n : num_atoms) {
      total_new_atoms += n;
    }
  }
  if (total_new_atoms > static_cast<size_t>(INT_MAX - original_num_atoms)) {
    PRINT_INPUT_ERROR("Too many atoms for deposit.");
  }

#ifdef DEBUG
  rng_.seed(12345678 + deposition_count_);
#endif
  ++deposition_count_;

  std::uniform_real_distribution<double> dist01(0.0, 1.0);

  std::ofstream out(output_xyz);
  if (!out) {
    std::cout << "Failed to open " << output_xyz << " for writing." << std::endl;
    exit(1);
  }

  out << original_num_atoms + total_new_atoms << "\n";
  out << comment_line << "\n";

  std::string line;
  std::vector<int> max_group;
  for (int n = 0; n < original_num_atoms; ++n) {
    if (!std::getline(input, line)) {
      PRINT_INPUT_ERROR("Missing atom record in the xyz file for deposit.");
    }
    out << line << "\n";
    if (has_group) {
      const auto tokens = get_tokens(line);
      if (tokens.size() < static_cast<size_t>(group_offset + num_group_methods)) {
        PRINT_INPUT_ERROR("Missing group label in the xyz file for deposit.");
      }
      if (n == 0) {
        max_group.resize(num_group_methods, -1);
      }
      for (int g = 0; g < num_group_methods; ++g) {
        const int group_label = get_int_from_token(tokens[group_offset + g], __FILE__, __LINE__);
        if (group_label < 0 || group_label >= original_num_atoms) {
          PRINT_INPUT_ERROR("Invalid group label in the xyz file for deposit.");
        }
        max_group[g] = std::max(max_group[g], group_label);
      }
    }
  }
  input.close();

  if (has_group && deposited_groups_.empty()) {
    deposited_groups_.resize(num_group_methods);
    for (int g = 0; g < num_group_methods; ++g) {
      deposited_groups_[g] = max_group[g] + 1;
    }
  }

  if (has_file) {
    for (const auto& fa : file_atoms) {
      double pos[3] = {fa.pos[0], fa.pos[1], fa.pos[2]};
      if (direction >= 0) {
        pos[direction] = sample_height(dist01);
      }

      double vel[3] = {fa.vel[0], fa.vel[1], fa.vel[2]};
      if (has_file_velocity) {
        vel[direction] = file_velocity;
      }

      add_atom_line(out, properties, fa.type, pos, vel, fa.mass);
    }
  } else {
    for (size_t s = 0; s < atom_types.size(); ++s) {
      const double velocity = velocities[s];
      for (int n = 0; n < num_atoms[s]; ++n) {
        double fractional[3] = {dist01(rng_), dist01(rng_), dist01(rng_)};
        const double height = sample_height(dist01);
        fractional[axis] = height / box.cpu_h[3 * direction + axis];
        double pos[3];
        for (int d = 0; d < 3; ++d) {
          const double* row = box.cpu_h + 3 * d;
          pos[d] = d == direction
                     ? height
                     : row[0] * fractional[0] + row[1] * fractional[1] + row[2] * fractional[2];
        }

        double vel[3] = {0.0, 0.0, 0.0};
        vel[direction] = velocity;

        add_atom_line(out, properties, atom_types[s], pos, vel, masses[s]);
      }
    }
  }
}

void Deposition::initialize_rng()
{
#ifndef DEBUG
  rng_ = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
}

void Deposition::initialize(const RunInput& run_input)
{
  initialize_rng();

  std::string potential_filename = get_last_potential_filename(run_input);
  atom_symbols = get_atom_symbols(potential_filename);

  std::ifstream model_input("model.xyz");
  if (!model_input) {
    PRINT_INPUT_ERROR("Failed to open model.xyz for deposit.");
  }
  int num_atoms_in_model;
  std::string line;
  Box box;
  const auto properties = read_deposition_header(model_input, num_atoms_in_model, line, box);
  has_group_ = find_property(properties, "group") > 0;
  has_vel_ = find_property(properties, "vel") > 0;
  has_mass_ = find_property(properties, "mass") > 0;

  analyze_run(run_input);
  if (!has_file) {
    get_deposition_axis(box, direction);
  }
  copy_file("run.in", "run.in.original");
  copy_file("model.xyz", "model.xyz.original");
  printf("Split run.in into %d sub-runs.\n", num_subruns);
}

RunInput Deposition::prepare_subrun(const RunInput& run_input, int run_idx)
{
  printf("Running sub-run %d / %d.\n", run_idx + 1, num_subruns);
  fflush(stdout);

  std::ofstream out("run.in");
  if (!out.is_open()) {
    std::cout << "Failed to open run.in for writing." << std::endl;
    exit(1);
  }
  const int index = has_vel_ ? run_idx + 1 : run_idx;
  std::vector<std::string> lines;
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if ((!tokens.empty() && tokens[0] == "deposit") || (run_idx && line.first_subrun_only()))
      continue;
    if (!tokens.empty() && tokens[0] == "run") {
      lines.emplace_back(
        "dump_xyz " + std::to_string(interval) + " deposited_" + std::to_string(index) + ".xyz" +
        (has_mass_ ? " mass" : "") + " velocity" + (has_group_ ? " group_labels" : ""));
      lines.emplace_back("run " + std::to_string(interval));
    } else {
      lines.push_back(line.raw_line);
    }
  }
  for (const auto& line : lines)
    out << line << "\n";
  out.close();

  if (run_idx)
    deposit("deposited_" + std::to_string(index - 1) + ".xyz", "model.xyz");
  else if (has_vel_)
    deposit("model.xyz.original", "model.xyz");

  return RunInput(lines);
}
