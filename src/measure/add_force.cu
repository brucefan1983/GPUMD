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
Add force to a group of atoms.

Major contributors:
  Zheyong Fan: Initial implementation.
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
  const int group_size_sum,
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
    const int atom_id = g_group_contents[group_size_sum + tid];
    g_fx[atom_id] += added_fx;
    g_fy[atom_id] += added_fy;
    g_fz[atom_id] += added_fz;
  }
}

static __global__ void add_group_force(
  const int num_atoms,
  const int* labels,
  const int num_components,
  const double* left,
  const double* right,
  const double weight,
  double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_atoms) {
    for (int c = 0; c < num_components; ++c) {
      const size_t k = size_t(labels[i]) * num_components + c;
      force[i + size_t(c) * num_atoms] += (1.0 - weight) * left[k] + weight * right[k];
    }
  }
}

void Add_Force::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate&,
  std::vector<Group>& group,
  Atom&,
  Box&,
  Force&)
{
  if (!uses_group_table()) {
    return;
  }
  std::ifstream input(table_file_);
  if (!input) {
    PRINT_INPUT_ERROR(("Cannot open " + table_file_).c_str());
  }
  const auto header = get_tokens(input);
  int num_groups;
  if (
    header.size() != 4 || !is_valid_int(header[0], &table_length_) || table_length_ < 2 ||
    !is_valid_int(header[1], &num_groups) || num_groups != group[grouping_method_].number ||
    !is_valid_real(header[2], &interval_fs_) || interval_fs_ <= 0.0) {
    PRINT_INPUT_ERROR(("Invalid frame count, group count or interval in " + table_file_).c_str());
  }
  if (header[3] == "xyz") {
    num_components_ = 3;
  } else if (header[3] == "x" || header[3] == "y" || header[3] == "z") {
    first_component_ = header[3][0] - 'x';
  } else {
    PRINT_INPUT_ERROR(("Expected x, y, z or xyz in " + table_file_).c_str());
  }

  time_step_fs_ = time_step * TIME_UNIT_CONVERSION;
  const double last_frame = (offset_fs_ + number_of_steps * time_step_fs_) / interval_fs_;
  const double tolerance = 8 * std::numeric_limits<double>::epsilon() * table_length_;
  if (time_step_fs_ <= 0.0) {
    PRINT_INPUT_ERROR("add_force all requires a positive time step.");
  }
  if (last_frame > table_length_ - 1 + tolerance) {
    PRINT_INPUT_ERROR((table_file_ + " must cover the run including the final force.").c_str());
  }

  const size_t width = size_t(num_groups) * num_components_;
  std::vector<double> values;
  if (width > values.max_size() / table_length_) {
    PRINT_INPUT_ERROR(("Force table too large in " + table_file_).c_str());
  }
  for (int n = 0; n < table_length_; ++n) {
    const auto row = get_tokens(input);
    if (row.size() != width) {
      PRINT_INPUT_ERROR(
        ("Wrong number of forces in " + table_file_ + " at frame " + std::to_string(n)).c_str());
    }
    for (const auto& token : row) {
      double value;
      if (!is_valid_real(token, &value)) {
        PRINT_INPUT_ERROR(
          ("Invalid force in " + table_file_ + " at frame " + std::to_string(n)).c_str());
      }
      values.push_back(value);
    }
  }
  std::string extra;
  if (input >> extra) {
    PRINT_INPUT_ERROR(("Extra data in " + table_file_).c_str());
  }
  group_table_.resize(values.size());
  group_table_.copy_from_host(values.data());
}

void Add_Force::setup_force(
  const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force&)
{
  apply_force(0, group, atom);
}

void Add_Force::post_force(
  const int step, const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force&)
{
  apply_force(step + 1, group, atom);
}

void Add_Force::apply_force(const int md_step, std::vector<Group>& group, Atom& atom)
{
  if (uses_group_table()) {
    const Group& groups = group[grouping_method_];
    const int num_atoms = atom.number_of_atoms;
    const double frame = (offset_fs_ + md_step * time_step_fs_) / interval_fs_;
    // Use the last interval with weight one at the final sample.
    const int left = std::min(int(frame), table_length_ - 2);
    const size_t width = size_t(groups.number) * num_components_;
    const double* row = group_table_.data() + left * width;
    add_group_force<<<(num_atoms - 1) / 128 + 1, 128>>>(
      num_atoms,
      groups.label.data(),
      num_components_,
      row,
      row + width,
      std::min(frame - left, 1.0),
      atom.force_per_atom.data() + size_t(first_component_) * num_atoms);
    GPU_CHECK_KERNEL
    return;
  }
  const int table_index = md_step % table_length_;
  const double added_fx = force_table_[0 * table_length_ + table_index];
  const double added_fy = force_table_[1 * table_length_ + table_index];
  const double added_fz = force_table_[2 * table_length_ + table_index];
  const int num_atoms_total = atom.number_of_atoms;
  const int group_size = group[grouping_method_].cpu_size[group_id_];
  const int group_size_sum = group[grouping_method_].cpu_size_sum[group_id_];
  add_force<<<(group_size - 1) / 64 + 1, 64>>>(
    group_size,
    group_size_sum,
    group[grouping_method_].contents.data(),
    added_fx,
    added_fy,
    added_fz,
    atom.force_per_atom.data(),
    atom.force_per_atom.data() + num_atoms_total,
    atom.force_per_atom.data() + num_atoms_total * 2);
  GPU_CHECK_KERNEL
}

Add_Force::Add_Force(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  action_name = "add_force";
  printf("Add force.\n");

  // check the number of parameters
  const bool all_groups = num_param >= 3 && tokens[2] == "all";
  if (!all_groups && num_param != 6 && num_param != 4) {
    PRINT_INPUT_ERROR("add_force should have 5 or 3 parameters.\n");
  }

  // parse grouping method
  if (!is_valid_int(tokens[1], &grouping_method_)) {
    PRINT_INPUT_ERROR("grouping method should be an integer.\n");
  }
  if (grouping_method_ < 0) {
    PRINT_INPUT_ERROR("grouping method should >= 0.\n");
  }
  if (static_cast<size_t>(grouping_method_) >= group.size()) {
    PRINT_INPUT_ERROR("grouping method should < maximum number of grouping methods.\n");
  }

  if (all_groups) {
    if ((num_param != 5 && num_param != 7) || tokens[3] != "table") {
      PRINT_INPUT_ERROR("Expected add_force <group_method> all table <file> [offset <fs>].");
    }
    table_file_ = tokens[4];
    if (
      num_param == 7 &&
      (tokens[5] != "offset" || !is_valid_real(tokens[6], &offset_fs_) || offset_fs_ < 0.0)) {
      PRINT_INPUT_ERROR("Expected offset followed by a nonnegative time in fs.");
    }
    printf(
      "    for all groups of grouping method %d from %s.\n", grouping_method_, table_file_.c_str());
    return;
  }

  // parse group id
  if (!is_valid_int(tokens[2], &group_id_)) {
    PRINT_INPUT_ERROR("group id should be an integer.\n");
  }
  if (group_id_ < 0) {
    PRINT_INPUT_ERROR("group id should >= 0.\n");
  }
  if (group_id_ >= group[grouping_method_].number) {
    PRINT_INPUT_ERROR("group id should < maximum number of groups in the grouping method.\n");
  }

  printf("    for atoms in group %d of grouping method %d.\n", group_id_, grouping_method_);

  if (num_param == 6) {
    table_length_ = 1;
    force_table_.resize(table_length_ * 3);
    if (!is_valid_real(tokens[3], &force_table_[0])) {
      PRINT_INPUT_ERROR("fx should be a number.\n");
    }
    if (!is_valid_real(tokens[4], &force_table_[1])) {
      PRINT_INPUT_ERROR("fy should be a number.\n");
    }
    if (!is_valid_real(tokens[5], &force_table_[2])) {
      PRINT_INPUT_ERROR("fz should be a number.\n");
    }
    printf("    fx = %g eV/A.\n", force_table_[0]);
    printf("    fy = %g eV/A.\n", force_table_[1]);
    printf("    fz = %g eV/A.\n", force_table_[2]);
  } else {
    std::ifstream input(tokens[3]);
    if (!input.is_open()) {
      printf("Failed to open %s.\n", tokens[3].c_str());
      exit(1);
    }
    std::vector<std::string> tokens = get_tokens(input);
    if (tokens.size() != 1) {
      PRINT_INPUT_ERROR("The first line of the add_force file should have 1 value.");
    }
    table_length_ = get_int_from_token(tokens[0], __FILE__, __LINE__);
    if (table_length_ < 2) {
      PRINT_INPUT_ERROR("Number of steps in the add_force file should >= 2.\n");
    } else {
      printf("    number of values in the add_force file = %d.\n", table_length_);
    }
    force_table_.resize(table_length_ * 3);
    for (int n = 0; n < table_length_; ++n) {
      std::vector<std::string> tokens = get_tokens(input);
      if (tokens.size() != 3) {
        PRINT_INPUT_ERROR("Number of force components at each step should be 3.");
      }
      for (int t = 0; t < 3; ++t) {
        force_table_[t * table_length_ + n] = get_double_from_token(tokens[t], __FILE__, __LINE__);
      }
    }
  }
}
