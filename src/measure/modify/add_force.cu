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
Add force to one or all groups of atoms.

Major contributors:
  Zheyong Fan: Initial implementation.
  YouQi: Nonperiodic force tables sampled in physical time.
------------------------------------------------------------------------------*/

#include "add_force.cuh"
#include "model/atom.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <fstream>
#include <limits>
#include <vector>

static void __global__ add_force(
  const int group_size,
  const int* g_group_contents,
  const double added_fx,
  const double added_fy,
  const double added_fz,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < group_size) {
    const int atom_id = g_group_contents[tid];
    g_fx[atom_id] += added_fx;
    g_fy[atom_id] += added_fy;
    g_fz[atom_id] += added_fz;
  }
}

static __global__ void add_table_force(
  int n,
  Group_Selection selected,
  const int* labels,
  int components,
  const double* left,
  const double* right,
  double weight,
  double* force)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < selected.count) {
    const int i = selected.ids ? selected.ids[tid] : tid;
    // A single group always uses the first column, regardless of its ID.
    const size_t offset = labels ? size_t(labels[i]) * components : 0;
    for (int c = 0; c < components; ++c) {
      force[i + size_t(c) * n] += (1.0 - weight) * left[offset + c] + weight * right[offset + c];
    }
  }
}

void Add_Force::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate&,
  std::vector<Group>& group,
  Atom& atom,
  Box&,
  Force&)
{
  if (!uses_time_table())
    return;

  std::ifstream input(table_file_);
  if (!input)
    PRINT_INPUT_ERROR(("Cannot open " + table_file_).c_str());
  const auto header = get_tokens(input);
  int num_groups;
  const int expected = table_.group < 0 ? group[table_.method].number : 1;
  if (header.size() != 4 || !is_valid_int(header[0], &table_length_) || table_length_ < 2)
    PRINT_INPUT_ERROR(("Expected N G interval components with N >= 2 in " + table_file_).c_str());
  if (!is_valid_int(header[1], &num_groups) || num_groups != expected)
    PRINT_INPUT_ERROR(
      ("Expected group count " + std::to_string(expected) + " in " + table_file_).c_str());
  if (!is_valid_real(header[2], &interval_fs_) || interval_fs_ <= 0.0)
    PRINT_INPUT_ERROR(("Expected a positive time interval in " + table_file_).c_str());
  if (header[3] == "xyz") {
    num_components_ = 3;
  } else if (header[3] == "x" || header[3] == "y" || header[3] == "z") {
    first_component_ = header[3][0] - 'x';
  } else {
    PRINT_INPUT_ERROR(("Expected x, y, z or xyz in " + table_file_).c_str());
  }

  time_step_fs_ = time_step * TIME_UNIT_CONVERSION;
  if (time_step_fs_ <= 0.0)
    PRINT_INPUT_ERROR("add_force table requires a positive time step.");
  const double last_frame = (offset_fs_ + number_of_steps * time_step_fs_) / interval_fs_;
  const double tolerance = 8 * std::numeric_limits<double>::epsilon() * table_length_;
  if (last_frame > table_length_ - 1 + tolerance)
    PRINT_INPUT_ERROR((table_file_ + " must cover the run including the final force.").c_str());

  row_width_ = size_t(num_groups) * num_components_;
  std::vector<double> values;
  if (row_width_ > values.max_size() / table_length_)
    PRINT_INPUT_ERROR(("Force table too large in " + table_file_).c_str());
  for (int n = 0; n < table_length_; ++n) {
    const auto row = get_tokens(input);
    if (row.size() != row_width_)
      PRINT_INPUT_ERROR(
        ("Wrong number of forces in " + table_file_ + " at frame " + std::to_string(n)).c_str());
    for (const auto& token : row) {
      double value;
      if (!is_valid_real(token, &value))
        PRINT_INPUT_ERROR(
          ("Invalid force in " + table_file_ + " at frame " + std::to_string(n)).c_str());
      values.push_back(value);
    }
  }
  std::string extra;
  if (input >> extra)
    PRINT_INPUT_ERROR(("Extra data in " + table_file_).c_str());

  time_tables_.resize(local_count());
  for (auto local_atoms : get_local_atoms(atom)) {
    auto& table = time_tables_[local_atoms.index];
    table.resize(values.size());
    table.copy_from_host_async(values.data(), local_atoms.stream);
    // Finish the upload before the temporary host buffer is released.
    CHECK(gpuStreamSynchronize(local_atoms.stream));
  }
}

void Add_Force::setup_force(
  const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force&)
{
  for (auto local_atoms : get_local_atoms(atom))
    apply_force(0, group, local_atoms);
}

void Add_Force::post_force(
  const int step, const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force&)
{
  for (auto local_atoms : get_local_atoms(atom))
    apply_force(step + 1, group, local_atoms);
}

void Add_Force::apply_force(
  int step, const std::vector<Group>& group, const Local_Atoms& local_atoms)
{
  const int n = local_atoms.atom.number_of_atoms;
  const auto& groups = local_atoms.groups(group);
  const bool all = table_.group < 0;
  const auto selected =
    all ? Group_Selection{n, nullptr} : select_group(n, groups, table_.method, table_.group);
  if (!selected.count)
    return;
  double* f = local_atoms.atom.force_per_atom.data();
  const int blocks = (selected.count - 1) / 64 + 1;
  if (uses_time_table()) {
    const double frame = (offset_fs_ + step * time_step_fs_) / interval_fs_;
    // At the final sample use the last interval with weight one.
    const int left = std::min(int(frame), table_length_ - 2);
    const double* row = time_tables_[local_atoms.index].data() + left * row_width_;
    add_table_force<<<blocks, 64, 0, local_atoms.stream>>>(
      n,
      selected,
      all ? groups[table_.method].label.data() : nullptr,
      num_components_,
      row,
      row + row_width_,
      std::min(frame - left, 1.0),
      f + size_t(first_component_) * n);
  } else {
    const auto& value = table_.at(step);
    add_force<<<blocks, 64, 0, local_atoms.stream>>>(
      selected.count, selected.ids, value[0], value[1], value[2], f, f + n, f + 2 * n);
  }
  GPU_CHECK_KERNEL
}

Add_Force::Add_Force(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  apply_every_step();
  const int num_param = tokens.size();
  action_name = "add_force";
  printf("Add force.\n");

  if (num_param == 4 || (num_param == 6 && tokens[3] != "table")) {
    table_.parse(tokens, group);
    return;
  }
  if ((num_param != 5 && num_param != 7) || tokens[3] != "table")
    PRINT_INPUT_ERROR(
      "Expected add_force <group_method> <group_id|all> table <file> [offset <time>].");
  table_.parse_group(tokens, group, true);
  table_file_ = tokens[4];
  if (
    num_param == 7 &&
    (tokens[5] != "offset" || !is_valid_real(tokens[6], &offset_fs_) || offset_fs_ < 0.0))
    PRINT_INPUT_ERROR("Expected offset followed by a nonnegative time in fs.");
  printf("    force table %s with offset %g fs.\n", table_file_.c_str(), offset_fs_);
}

void Force_Table::parse_group(
  const std::vector<std::string>& tokens, const std::vector<Group>& groups, bool allow_all)
{
  if (!is_valid_int(tokens[1], &method)) {
    PRINT_INPUT_ERROR("grouping method should be an integer.\n");
  }
  if (method < 0) {
    PRINT_INPUT_ERROR("grouping method should >= 0.\n");
  }
  if (static_cast<size_t>(method) >= groups.size()) {
    PRINT_INPUT_ERROR("grouping method should < maximum number of grouping methods.\n");
  }

  if (allow_all && tokens[2] == "all") {
    group = -1;
    printf("    for all groups of grouping method %d.\n", method);
    return;
  }
  if (!is_valid_int(tokens[2], &group)) {
    PRINT_INPUT_ERROR("group id should be an integer.\n");
  }
  if (group < 0) {
    PRINT_INPUT_ERROR("group id should >= 0.\n");
  }
  if (group >= groups[method].number) {
    PRINT_INPUT_ERROR("group id should < maximum number of groups in the grouping method.\n");
  }

  printf("    for atoms in group %d of grouping method %d.\n", group, method);
}

void Force_Table::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  parse_group(tokens, groups, false);
  const auto& name = tokens[0];
  const bool field = name == "add_efield";
  if (tokens.size() >= 6) {
    const char* labels[3] = {field ? "Ex" : "fx", field ? "Ey" : "fy", field ? "Ez" : "fz"};
    values.resize(1);
    for (int d = 0; d < 3; ++d) {
      if (!is_valid_real(tokens[3 + d], &values[0][d]))
        PRINT_INPUT_ERROR((std::string(labels[d]) + " should be a number.\n").c_str());
    }
    for (int d = 0; d < 3; ++d)
      printf("    %s = %g %s.\n", labels[d], values[0][d], field ? "V/A" : "eV/A");
    return;
  }

  std::ifstream input(tokens[3]);
  if (!input.is_open()) {
    printf("Failed to open %s.\n", tokens[3].c_str());
    exit(1);
  }
  const auto header = get_tokens(input);
  if (header.size() != 1)
    PRINT_INPUT_ERROR(("The first line of the " + name + " file should have 1 value.").c_str());
  const int length = get_int_from_token(header[0], __FILE__, __LINE__);
  if (length < 2)
    PRINT_INPUT_ERROR(("Number of steps in the " + name + " file should >= 2.\n").c_str());
  printf("    number of values in the %s file = %d.\n", name.c_str(), length);

  values.resize(length);
  for (auto& value : values) {
    const auto row = get_tokens(input);
    if (row.size() != 3)
      PRINT_INPUT_ERROR(
        field ? "Number of electric field components at each step should be 3."
              : "Number of force components at each step should be 3.");
    for (int d = 0; d < 3; ++d)
      value[d] = get_double_from_token(row[d], __FILE__, __LINE__);
  }
}
