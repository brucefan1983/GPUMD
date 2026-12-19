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
Split a run.in file with mc gcmc into sub-runs of N_md steps and perform grand
canonical insertions and deletions between consecutive sub-runs.

Major contributors:
  Shuhei Shinzato: Initial implementation.
------------------------------------------------------------------------------*/

#include "gcmc_driver.cuh"
#include "main_gpumd/run.cuh"
#include "mc_ensemble_gcmc.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "model/read_xyz.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/nep_io/nep_file.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace
{

const char* SUBRUN_XYZ = "gcmc_subrun.xyz";

void copy_file(const std::string& in_file, const std::string& out_file)
{
  std::ifstream input(in_file, std::ios::binary);
  if (!input.is_open()) {
    std::string error = "Failed to open " + in_file + ".";
    PRINT_INPUT_ERROR(error.c_str());
  }
  std::ofstream output(out_file, std::ios::binary);
  if (!output.is_open()) {
    std::string error = "Failed to open " + out_file + " for writing.";
    PRINT_INPUT_ERROR(error.c_str());
  }
  output << input.rdbuf();
}

int find_nep_type(const std::vector<std::string>& atom_symbols, const std::string& symbol)
{
  for (int n = 0; n < (int)atom_symbols.size(); ++n) {
    if (atom_symbols[n] == symbol) {
      return n;
    }
  }
  return -1;
}

bool is_one_shot_keyword(const std::string& keyword)
{
  static const char* one_shot_keywords[] = {
    "replicate",
    "change_box",
    "minimize",
    "compute_phonon",
    "compute_hessian",
    "compute_cohesive",
    "compute_elastic",
    "velocity_ramp"};
  for (const char* one_shot_keyword : one_shot_keywords) {
    if (keyword == one_shot_keyword) {
      return true;
    }
  }
  return false;
}

std::string format_real(const double value)
{
  char buffer[32];
  snprintf(buffer, sizeof(buffer), "%.17g", value);
  return buffer;
}

std::string join_tokens(const std::vector<std::string>& tokens)
{
  std::string result = tokens[0];
  for (size_t n = 1; n < tokens.size(); ++n) {
    result += " " + tokens[n];
  }
  return result;
}

std::vector<int> get_schedule_indices(const std::vector<std::string>& tokens)
{
  std::vector<int> indices;
  if (tokens.size() < 2) {
    return indices;
  }
  const std::string& name = tokens[1];
  if (
    name == "nvt_ber" || name == "npt_ber" || name == "nvt_nhc" || name == "nvt_lan" ||
    name == "nvt_bdp" || name == "nvt_bao" || name == "nvt_qtb" || name == "npt_scr") {
    indices.push_back(2);
  } else if (name == "nvt_mttk" || name == "npt_mttk" || name == "nph_mttk" || name == "npt_qtb") {
    int i = 2;
    while (i < (int)tokens.size()) {
      const std::string& key = tokens[i];
      if (key == "couple") {
        i += 2;
      } else if (
        key == "temp" || key == "iso" || key == "aniso" || key == "tri" || key == "x" ||
        key == "y" || key == "z" || key == "xy" || key == "xz" || key == "yz") {
        indices.push_back(i + 1);
        i += 3;
      } else {
        ++i;
      }
    }
  }
  return indices;
}

std::string
get_subrun_ensemble_line(const RunInputLine& line, const int subrun, const int num_subruns)
{
  std::vector<std::string> tokens = line.tokens;
  bool has_schedule = false;
  for (const int i : get_schedule_indices(tokens)) {
    double start = 0.0;
    double stop = 0.0;
    if (
      i + 1 >= (int)tokens.size() || !is_valid_real(tokens[i], &start) ||
      !is_valid_real(tokens[i + 1], &stop) || start == stop) {
      continue;
    }
    has_schedule = true;
    tokens[i] = format_real(start + (stop - start) * subrun / num_subruns);
    tokens[i + 1] = format_real(start + (stop - start) * (subrun + 1) / num_subruns);
  }
  if (!has_schedule) {
    return line.raw_line;
  }
  return join_tokens(tokens);
}

bool is_periodic_output_keyword(const std::string& keyword)
{
  static const char* periodic_output_keywords[] = {
    "dump_thermo",
    "dump_xyz",
    "dump_restart",
    "dump_dipole",
    "dump_polarizability",
    "dump_cg",
    "active"};
  for (const char* periodic_output_keyword : periodic_output_keywords) {
    if (keyword == periodic_output_keyword) {
      return true;
    }
  }
  return false;
}

void check_output_intervals(const std::vector<std::string>& tokens, const int num_steps_md)
{
  int interval = 0;
  if (is_periodic_output_keyword(tokens[0])) {
    if (
      tokens.size() >= 2 && is_valid_int(tokens[1], &interval) && interval > 0 &&
      num_steps_md % interval != 0 && interval % num_steps_md != 0) {
      const std::string error =
        tokens[0] + " interval should divide or be a multiple of N_md of mc gcmc.\n";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (tokens[0] == "dump_xyz" && tokens.size() >= 3 && tokens[2].back() == '*') {
      PRINT_INPUT_ERROR("dump_xyz with a filename ending in * cannot be used with mc gcmc.\n");
    }
  } else if (tokens[0] == "dump_observer") {
    for (int i = 1; i <= 2 && i < (int)tokens.size(); ++i) {
      if (is_valid_int(tokens[i], &interval) && interval > 0 && num_steps_md % interval != 0) {
        PRINT_INPUT_ERROR("dump_observer intervals should divide N_md of mc gcmc.\n");
      }
    }
  } else if (tokens[0] == "compute" && tokens.size() >= 4) {
    int sample_interval = 0;
    int output_interval = 0;
    if (
      is_valid_int(tokens[2], &sample_interval) && is_valid_int(tokens[3], &output_interval) &&
      sample_interval > 0 && output_interval > 0 &&
      num_steps_md % ((long long)sample_interval * output_interval) != 0) {
      PRINT_INPUT_ERROR(
        "compute sample_interval * output_interval should divide N_md of mc gcmc.\n");
    }
  }
}

bool get_subrun_output_line(
  const RunInputLine& line, const int num_steps_md, const int subrun, std::string& subrun_line)
{
  std::vector<std::string> tokens = line.tokens;
  int interval = 0;
  subrun_line = line.raw_line;
  if (tokens.size() < 2 || !is_valid_int(tokens[1], &interval) || interval <= num_steps_md) {
    return true;
  }
  if ((long long)(subrun + 1) * num_steps_md % interval != 0) {
    return false;
  }
  tokens[1] = std::to_string(num_steps_md);
  subrun_line = join_tokens(tokens);
  return true;
}

void write_model(
  const std::string& filename,
  const int num_original_atoms,
  Atom& atom,
  const Box& box,
  const std::vector<Group>& groups,
  const int grouping_method,
  const int group_id)
{
  const int cap = atom.number_of_atoms;
  atom.position_per_atom.copy_to_host(atom.cpu_position_per_atom.data());
  atom.velocity_per_atom.copy_to_host(atom.cpu_velocity_per_atom.data());

  int num_atoms = 0;
  for (int n = 0; n < cap; ++n) {
    if (atom.cpu_type[n] >= 0) {
      ++num_atoms;
    }
  }
  if (num_atoms < 2) {
    PRINT_INPUT_ERROR("mc gcmc left fewer than 2 atoms, which the next sub-run cannot use.\n");
  }

  FILE* fid = my_fopen(filename.c_str(), "w");
  fprintf(fid, "%d\n", num_atoms);
  const double* h = box.cpu_h;
  fprintf(
    fid,
    "Lattice=\"%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\" pbc=\"%c %c %c\" "
    "Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3",
    h[0],
    h[3],
    h[6],
    h[1],
    h[4],
    h[7],
    h[2],
    h[5],
    h[8],
    box.pbc_x ? 'T' : 'F',
    box.pbc_y ? 'T' : 'F',
    box.pbc_z ? 'T' : 'F');
  if (!groups.empty()) {
    fprintf(fid, ":group:I:%d", (int)groups.size());
  }
  fprintf(fid, "\n");

  const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
  for (int n = 0; n < cap; ++n) {
    if (atom.cpu_type[n] < 0) {
      continue;
    }
    fprintf(
      fid,
      "%s %.17g %.17g %.17g %.17g %.17g %.17g %.17g",
      atom.get_symbol(n).c_str(),
      atom.cpu_position_per_atom[n],
      atom.cpu_position_per_atom[n + cap],
      atom.cpu_position_per_atom[n + 2 * cap],
      atom.cpu_mass[n],
      atom.cpu_velocity_per_atom[n] * natural_to_A_per_fs,
      atom.cpu_velocity_per_atom[n + cap] * natural_to_A_per_fs,
      atom.cpu_velocity_per_atom[n + 2 * cap] * natural_to_A_per_fs);
    for (int m = 0; m < (int)groups.size(); ++m) {
      if (n < num_original_atoms) {
        fprintf(fid, " %d", groups[m].cpu_label[n]);
      } else {
        fprintf(fid, " %d", m == grouping_method ? group_id : 0);
      }
    }
    fprintf(fid, "\n");
  }
  fclose(fid);
}

class GCMC_Driver
{
public:
  int num_subruns = 0;

  void initialize(const RunInput& run_input);
  RunInput prepare_subrun(int run_idx);
  void mc_step(int run_idx);

private:
  void parse_gcmc(const std::vector<std::string>& tokens);
  void analyze_run(const RunInput& run_input);
  void build_subruns(const RunInput& run_input);
  void create_ensemble(const RunInput& run_input, const Atom& atom);

  std::vector<std::string> input_raw_lines_;
  std::vector<std::vector<std::string>> subrun_lines_;
  std::vector<std::string> atom_symbols_in_nep_;
  std::vector<std::string> type_symbols_;
  std::unique_ptr<MC_Ensemble_GCMC> gcmc_;

  int gcmc_line_ = -1;
  int run_line_ = -1;
  int num_steps_md_ = 0;
  int num_steps_total_ = 0;
  double temperature_initial_ = 0.0;
  double temperature_final_ = 0.0;
  int num_grouping_methods_ = 0;
  int grouping_method_ = -1;
  int group_id_ = -1;

  std::vector<std::string> gcmc_species_;
  std::vector<double> gcmc_mu_;
  std::vector<double> gcmc_mass_;
  std::vector<double> gcmc_e0_;
  std::vector<int> gcmc_e0_auto_;
  std::vector<std::pair<std::string, double>> overlap_cutoffs_;
  int num_gcmc_sweeps_ = 0;
  int n_sep_ = 3;
  double a_plus_ = 0.5;
  bool gcmc_parallel_ = false;
  bool has_seed_ = false;
  int seed_ = 0;
};

void GCMC_Driver::parse_gcmc(const std::vector<std::string>& tokens)
{
  printf("Perform GCMC MCMD:\n");

  const int num_param = tokens.size();
  if (num_param < 13) {
    PRINT_INPUT_ERROR("mc gcmc needs at least: N_md N_sweeps T_i T_f a_plus n_sep N_species "
                      "(species mu mass e0)...\n");
  }

  int idx = 2;
  if (!is_valid_int(tokens[idx++], &num_steps_md_) || num_steps_md_ <= 0) {
    PRINT_INPUT_ERROR("number of MD steps for GCMC should be a positive integer.\n");
  }
  if (!is_valid_int(tokens[idx++], &num_gcmc_sweeps_) || num_gcmc_sweeps_ < 1) {
    PRINT_INPUT_ERROR("gcmc number of sweeps should be a positive integer.\n");
  }
  if (!is_valid_real(tokens[idx++], &temperature_initial_) || temperature_initial_ <= 0) {
    PRINT_INPUT_ERROR("initial temperature for GCMC should be a positive number.\n");
  }
  if (!is_valid_real(tokens[idx++], &temperature_final_) || temperature_final_ <= 0) {
    PRINT_INPUT_ERROR("final temperature for GCMC should be a positive number.\n");
  }
  printf(
    "    %d sweeps after every %d MD steps, T from %g to %g K.\n",
    num_gcmc_sweeps_,
    num_steps_md_,
    temperature_initial_,
    temperature_final_);

  int num_species = 0;
  if (!is_valid_real(tokens[idx++], &a_plus_) || a_plus_ <= 0 || a_plus_ >= 1) {
    PRINT_INPUT_ERROR("gcmc insertion probability a_plus should be in (0, 1).\n");
  }
  if (!is_valid_int(tokens[idx++], &n_sep_) || n_sep_ < 1) {
    PRINT_INPUT_ERROR("gcmc domain separation factor should be a positive integer.\n");
  }
  if (!is_valid_int(tokens[idx++], &num_species) || num_species < 1) {
    PRINT_INPUT_ERROR("gcmc number of species should be a positive integer.\n");
  }
  if (idx + 4 * num_species > num_param) {
    PRINT_INPUT_ERROR("not enough (species mu mass e0) quadruples for gcmc.\n");
  }

  gcmc_species_.resize(num_species);
  gcmc_mu_.resize(num_species);
  gcmc_mass_.resize(num_species);
  gcmc_e0_.assign(num_species, 0.0);
  gcmc_e0_auto_.assign(num_species, 0);
  for (int s = 0; s < num_species; ++s) {
    gcmc_species_[s] = tokens[idx++];
    if (!is_valid_real(tokens[idx++], &gcmc_mu_[s])) {
      PRINT_INPUT_ERROR("gcmc chemical potential should be a number.\n");
    }
    if (!is_valid_real(tokens[idx++], &gcmc_mass_[s]) || gcmc_mass_[s] <= 0) {
      PRINT_INPUT_ERROR("gcmc mass should be a positive number.\n");
    }
    if (tokens[idx] == "auto") {
      gcmc_e0_auto_[s] = 1;
      ++idx;
    } else if (!is_valid_real(tokens[idx++], &gcmc_e0_[s])) {
      PRINT_INPUT_ERROR("gcmc isolated-atom energy e0 should be a number or 'auto'.\n");
    }
    if (find_nep_type(atom_symbols_in_nep_, gcmc_species_[s]) < 0) {
      PRINT_INPUT_ERROR("a gcmc species is not allowed in the NEP model.\n");
    }
    const double lambda = 17.45842 / sqrt(gcmc_mass_[s] * temperature_initial_);
    if (gcmc_e0_auto_[s]) {
      printf(
        "        species %s: mu = %g eV, mass = %g, e0 = auto, Lambda = %g A at %g K.\n",
        gcmc_species_[s].c_str(),
        gcmc_mu_[s],
        gcmc_mass_[s],
        lambda,
        temperature_initial_);
    } else {
      printf(
        "        species %s: mu = %g eV, mass = %g, e0 = %g eV, Lambda = %g A at %g K.\n",
        gcmc_species_[s].c_str(),
        gcmc_mu_[s],
        gcmc_mass_[s],
        gcmc_e0_[s],
        lambda,
        temperature_initial_);
    }
  }
  printf("    a_plus = %g, n_sep = %d.\n", a_plus_, n_sep_);

  while (idx < num_param) {
    if (tokens[idx] == "parallel") {
      gcmc_parallel_ = true;
      ++idx;
      printf("    use the GPU-parallel path.\n");
    } else if (tokens[idx] == "seed") {
      ++idx;
      if (idx >= num_param || !is_valid_int(tokens[idx++], &seed_) || seed_ < 0) {
        PRINT_INPUT_ERROR("mc gcmc 'seed' needs a non-negative integer.\n");
      }
      has_seed_ = true;
      printf("    random seed = %d.\n", seed_);
    } else if (tokens[idx] == "overlap_cutoff") {
      ++idx;
      int num_cutoffs = 0;
      if (idx >= num_param || !is_valid_int(tokens[idx++], &num_cutoffs) || num_cutoffs < 1) {
        PRINT_INPUT_ERROR("overlap_cutoff needs: N (species distance)...\n");
      }
      if (idx + 2 * num_cutoffs > num_param) {
        PRINT_INPUT_ERROR("not enough (species distance) pairs for overlap_cutoff.\n");
      }
      for (int k = 0; k < num_cutoffs; ++k) {
        std::string symbol = tokens[idx++];
        double d = 0.0;
        if (!is_valid_real(tokens[idx++], &d) || d < 0.0) {
          PRINT_INPUT_ERROR("overlap_cutoff distance should be a non-negative number.\n");
        }
        if (find_nep_type(atom_symbols_in_nep_, symbol) < 0) {
          PRINT_INPUT_ERROR("an overlap_cutoff species is not allowed in the NEP model.\n");
        }
        overlap_cutoffs_.emplace_back(symbol, d);
        printf("    overlap_cutoff: species %s -> %g A.\n", symbol.c_str(), d);
      }
    } else if (tokens[idx] == "group") {
      ++idx;
      if (
        idx + 1 >= num_param || !is_valid_int(tokens[idx++], &grouping_method_) ||
        grouping_method_ < 0) {
        PRINT_INPUT_ERROR("grouping method of mc gcmc should be a non-negative integer.\n");
      }
      if (!is_valid_int(tokens[idx++], &group_id_) || group_id_ < 0) {
        PRINT_INPUT_ERROR("group ID of mc gcmc should be a non-negative integer.\n");
      }
      printf(
        "    inserted atoms join group %d of grouping method %d, and only this group is deleted "
        "from.\n",
        group_id_,
        grouping_method_);
    } else {
      PRINT_INPUT_ERROR(
        "unknown option for mc gcmc (expected parallel, seed, overlap_cutoff or group).\n");
    }
  }
  if (gcmc_parallel_ && n_sep_ < 2) {
    PRINT_INPUT_ERROR("n_sep of mc gcmc should be at least 2 with parallel.\n");
  }

  for (const auto& symbol : gcmc_species_) {
    register_compact_nep_required_species(symbol);
  }
}

void GCMC_Driver::analyze_run(const RunInput& run_input)
{
  int number_of_potentials = 0;
  const std::vector<RunInputLine>& input_lines = run_input.lines();
  for (int n = 0; n < (int)input_lines.size(); ++n) {
    const std::vector<std::string>& tokens = input_lines[n].tokens;
    if (tokens.empty()) {
      continue;
    }
    if (std::find(tokens.begin(), tokens.end(), SUBRUN_XYZ) != tokens.end()) {
      PRINT_INPUT_ERROR("gcmc_subrun.xyz is reserved for mc gcmc and cannot be used in run.in.\n");
    }
    if (tokens[0] == "mc") {
      if (gcmc_line_ >= 0 || tokens.size() < 2 || tokens[1] != "gcmc") {
        PRINT_INPUT_ERROR("mc gcmc should be the only mc keyword in run.in.\n");
      }
      gcmc_line_ = n;
    } else if (tokens[0] == "deposit") {
      PRINT_INPUT_ERROR("mc gcmc cannot be used together with deposit.\n");
    } else if (tokens[0] == "add_indenter") {
      PRINT_INPUT_ERROR("add_indenter is not supported with mc gcmc.\n");
    } else if (tokens[0] == "dump_netcdf") {
      PRINT_INPUT_ERROR("mc gcmc cannot be used together with dump_netcdf.\n");
    } else if (
      tokens[0] == "ensemble" && tokens.size() >= 2 &&
      (tokens[1] == "pimd" || tokens[1] == "pimd_scr" || tokens[1] == "rpmd" ||
       tokens[1] == "trpmd")) {
      PRINT_INPUT_ERROR("mc gcmc cannot be used together with path-integral ensembles.\n");
    } else if (tokens[0] == "ensemble" && tokens.size() >= 2 && tokens[1] == "ti_nep") {
      PRINT_INPUT_ERROR("mc gcmc cannot be used together with ensemble ti_nep.\n");
    } else if (tokens[0] == "potential") {
      if (++number_of_potentials > 1) {
        PRINT_INPUT_ERROR("mc gcmc requires exactly one potential command.");
      }
    } else if (tokens[0] == "potential_mode") {
      PRINT_INPUT_ERROR("mc gcmc cannot be used together with potential_mode.");
    } else if (tokens[0] == "run") {
      if (run_line_ >= 0) {
        PRINT_INPUT_ERROR("run should appear only once in run.in when mc gcmc is used.\n");
      }
      if (tokens.size() < 2 || !is_valid_int(tokens[1], &num_steps_total_)) {
        PRINT_INPUT_ERROR("number of steps should be an integer.\n");
      }
      run_line_ = n;
    } else if (is_one_shot_keyword(tokens[0]) && run_line_ >= 0) {
      const std::string error = tokens[0] + " should appear before run when mc gcmc is used.\n";
      PRINT_INPUT_ERROR(error.c_str());
    }
  }
  if (run_line_ < 0) {
    PRINT_INPUT_ERROR("run.in should contain a run keyword when mc gcmc is used.\n");
  }

  parse_gcmc(input_lines[gcmc_line_].tokens);

  if (num_steps_total_ < num_steps_md_ || num_steps_total_ % num_steps_md_ != 0) {
    PRINT_INPUT_ERROR("number of steps in run should be a multiple of N_md of mc gcmc.\n");
  }
  num_subruns = num_steps_total_ / num_steps_md_;
  for (const auto& line : input_lines) {
    if (!line.tokens.empty()) {
      check_output_intervals(line.tokens, num_steps_md_);
    }
  }
}

void GCMC_Driver::build_subruns(const RunInput& run_input)
{
  const std::vector<RunInputLine>& input_lines = run_input.lines();
  std::string dump_line =
    "dump_xyz " + std::to_string(num_steps_md_) + " " + SUBRUN_XYZ + " mass velocity";
  if (num_grouping_methods_ > 0) {
    dump_line += " group_labels";
  }
  dump_line += " precision double";

  subrun_lines_.assign(num_subruns, std::vector<std::string>());
  for (int k = 0; k < num_subruns; ++k) {
    std::vector<std::string>& lines = subrun_lines_[k];
    for (int n = 0; n < (int)input_lines.size(); ++n) {
      const std::vector<std::string>& tokens = input_lines[n].tokens;
      if (n == gcmc_line_) {
        continue;
      }
      if (n == run_line_) {
        lines.emplace_back(dump_line);
        lines.emplace_back("run " + std::to_string(num_steps_md_));
      } else if (tokens.empty()) {
        lines.emplace_back(input_lines[n].raw_line);
      } else if (tokens[0] == "ensemble") {
        lines.emplace_back(get_subrun_ensemble_line(input_lines[n], k, num_subruns));
      } else if (is_periodic_output_keyword(tokens[0])) {
        std::string subrun_line;
        if (get_subrun_output_line(input_lines[n], num_steps_md_, k, subrun_line)) {
          lines.emplace_back(subrun_line);
        }
      } else if (k == 0 || !is_one_shot_keyword(tokens[0])) {
        lines.emplace_back(input_lines[n].raw_line);
      }
    }
  }
}

void GCMC_Driver::create_ensemble(const RunInput& run_input, const Atom& atom)
{
  const std::string potential_file_name = get_first_potential_filename(run_input);
  if (get_atom_symbols(potential_file_name) != atom.type_symbols) {
    PRINT_INPUT_ERROR("The MC potential type mapping does not match the atom type mapping.");
  }
  type_symbols_ = atom.type_symbols;

  std::vector<int> gcmc_types(gcmc_species_.size());
  for (int s = 0; s < (int)gcmc_species_.size(); ++s) {
    gcmc_types[s] = atom.get_type(gcmc_species_[s]);
  }

  gcmc_.reset(new MC_Ensemble_GCMC(run_input.lines()[gcmc_line_].tokens, 0, potential_file_name));
  if (has_seed_) {
    gcmc_->set_seed((unsigned)seed_);
  }
  if (!overlap_cutoffs_.empty()) {
    std::vector<float> overlap_cutoff2_by_type(type_symbols_.size(), 0.0f);
    for (const auto& cutoff : overlap_cutoffs_) {
      const int t = atom.get_type(cutoff.first);
      if (t >= 0) {
        overlap_cutoff2_by_type[t] = (float)(cutoff.second * cutoff.second);
      }
    }
    gcmc_->set_overlap_cutoffs(overlap_cutoff2_by_type);
  }
  gcmc_->set_gcmc_parameters(
    gcmc_species_,
    gcmc_types,
    gcmc_mu_,
    gcmc_mass_,
    gcmc_e0_,
    gcmc_e0_auto_,
    num_gcmc_sweeps_,
    a_plus_,
    n_sep_,
    gcmc_parallel_);
}

void GCMC_Driver::initialize(const RunInput& run_input)
{
  if (std::ifstream("model.xyz.original").is_open()) {
    PRINT_INPUT_ERROR(
      "model.xyz.original already exists; move or remove it before running mc gcmc.\n");
  }
  if (std::ifstream(SUBRUN_XYZ).is_open()) {
    PRINT_INPUT_ERROR(
      "gcmc_subrun.xyz already exists; move or remove it before running mc gcmc.\n");
  }

  for (const auto& line : run_input.lines()) {
    input_raw_lines_.emplace_back(line.raw_line);
  }
  const std::string potential_file_name = get_first_potential_filename(run_input);
  if (potential_file_name.empty()) {
    PRINT_INPUT_ERROR("There is no 'potential' keyword in run.in.");
  }
  if (!NEP_File::is_nep_header(get_potential_header(potential_file_name).front())) {
    PRINT_INPUT_ERROR("mc gcmc only supports NEP models.\n");
  }
  atom_symbols_in_nep_ = get_atom_symbols(potential_file_name);

  analyze_run(run_input);

  Atom atom;
  Box box;
  std::vector<Group> groups;
  int has_velocity_in_xyz = 0;
  initialize_position(run_input, has_velocity_in_xyz, box, groups, atom);
  if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    PRINT_INPUT_ERROR("mc gcmc needs periodic boundaries in all directions.\n");
  }
  if (atom.has_spin) {
    PRINT_INPUT_ERROR("mc gcmc does not support spin models.\n");
  }
  num_grouping_methods_ = groups.size();
  if (grouping_method_ >= num_grouping_methods_) {
    PRINT_INPUT_ERROR("grouping method of mc gcmc should be less than the number of grouping "
                      "methods in model.xyz.\n");
  }

  build_subruns(run_input);
  create_ensemble(run_input, atom);
  copy_file("model.xyz", "model.xyz.original");
  printf("Split run.in into %d sub-runs of %d steps for mc gcmc.\n", num_subruns, num_steps_md_);
}

RunInput GCMC_Driver::prepare_subrun(int run_idx)
{
  printf("Running sub-run %d / %d.\n", run_idx + 1, num_subruns);
  fflush(stdout);

  return RunInput(subrun_lines_[run_idx]);
}

void GCMC_Driver::mc_step(int run_idx)
{
  std::remove("model.xyz");
  if (std::rename(SUBRUN_XYZ, "model.xyz") != 0) {
    PRINT_INPUT_ERROR("Failed to move gcmc_subrun.xyz to model.xyz.");
  }

  RunInput run_input(input_raw_lines_);
  Atom atom;
  Box box;
  std::vector<Group> groups;
  GPU_Vector<double> thermo;
  int has_velocity_in_xyz = 0;
  initialize_position(run_input, has_velocity_in_xyz, box, groups, atom);
  if (atom.type_symbols != type_symbols_) {
    PRINT_INPUT_ERROR("The MC potential type mapping does not match the atom type mapping.");
  }
  allocate_memory_gpu(groups, atom, thermo);

  const int num_original_atoms = atom.number_of_atoms;
  gcmc_->add_ghost_slots(atom, box, gcmc_->get_max_insertions(box));

  const int md_step = (run_idx + 1) * num_steps_md_;
  const double temperature = temperature_initial_ + (md_step - 1) *
                                                      (temperature_final_ - temperature_initial_) /
                                                      num_steps_total_;
  gcmc_->compute(md_step, temperature, atom, box, groups, grouping_method_, group_id_);

  write_model("model.xyz", num_original_atoms, atom, box, groups, grouping_method_, group_id_);
}

} // namespace

bool has_gcmc(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "mc" && line.tokens[1] == "gcmc") {
      return true;
    }
  }
  return false;
}

void run_gcmc(const RunInput& run_input)
{
  GCMC_Driver driver;
  driver.initialize(run_input);
  for (int i = 0; i < driver.num_subruns; ++i) {
    RunInput subrun_input = driver.prepare_subrun(i);
    {
      Run run(subrun_input, 1);
    }
    driver.mc_step(i);
  }
}
