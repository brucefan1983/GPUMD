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
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <fstream>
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

void Add_Force::setup_force(
  const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force&)
{
  for (auto local_atoms : get_local_atoms(atom))
    apply_force(0, local_atoms.groups(group), local_atoms.atom, local_atoms.stream);
}

void Add_Force::post_force(
  const int step, const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force&)
{
  for (auto local_atoms : get_local_atoms(atom))
    apply_force(step + 1, local_atoms.groups(group), local_atoms.atom, local_atoms.stream);
}

void Add_Force::apply_force(
  int step, const std::vector<Group>& groups, Atom& atom, gpuStream_t stream)
{
  const int n = atom.number_of_atoms;
  const auto selected = select_group(n, groups, table_.method, table_.group);
  if (!selected.count)
    return;
  const auto& value = table_.at(step);
  double* f = atom.force_per_atom.data();
  const int blocks = (selected.count - 1) / 64 + 1;
  add_force<<<blocks, 64, 0, stream>>>(
    selected.count, selected.ids, value[0], value[1], value[2], f, f + n, f + 2 * n);
  GPU_CHECK_KERNEL
}

Add_Force::Add_Force(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  apply_every_step();
  const int num_param = tokens.size();
  action_name = "add_force";
  printf("Add force.\n");

  // check the number of parameters
  if (num_param != 6 && num_param != 4) {
    PRINT_INPUT_ERROR("add_force should have 5 or 3 parameters.\n");
  }

  table_.parse(tokens, group);
}

void Force_Table::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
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
