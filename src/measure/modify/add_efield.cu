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
Add electric field to a group of atoms.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "add_efield.cuh"
#include "force/force.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <vector>

static void __global__ add_efield(
  const int group_size,
  const int* g_group_contents,
  const double Ex,
  const double Ey,
  const double Ez,
  const float* g_charge,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < group_size) {
    const int atom_id = g_group_contents[tid];
    const double charge = g_charge[atom_id];
    g_fx[atom_id] += charge * Ex;
    g_fy[atom_id] += charge * Ey;
    g_fz[atom_id] += charge * Ez;
  }
}

static void __global__ add_efield_bec(
  const int num_atoms,
  const int group_size,
  const int* g_group_contents,
  const double Ex,
  const double Ey,
  const double Ez,
  const float* g_bec,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < group_size) {
    const int atom_id = g_group_contents[tid];
    const double bec[9] = {
      g_bec[atom_id + 0 * num_atoms],
      g_bec[atom_id + 1 * num_atoms],
      g_bec[atom_id + 2 * num_atoms],
      g_bec[atom_id + 3 * num_atoms],
      g_bec[atom_id + 4 * num_atoms],
      g_bec[atom_id + 5 * num_atoms],
      g_bec[atom_id + 6 * num_atoms],
      g_bec[atom_id + 7 * num_atoms],
      g_bec[atom_id + 8 * num_atoms]};
    g_fx[atom_id] += bec[0] * Ex + bec[3] * Ey + bec[6] * Ez;
    g_fy[atom_id] += bec[1] * Ex + bec[4] * Ey + bec[7] * Ez;
    g_fz[atom_id] += bec[2] * Ex + bec[5] * Ey + bec[8] * Ez;
  }
}

void Add_Efield::setup_force(
  const double, Integrate&, std::vector<Group>& group, Atom& atom, Box&, Force& force)
{
  for (auto local_atoms : get_local_atoms(atom))
    apply_field(0, local_atoms.groups(group), local_atoms.atom, force, local_atoms.stream);
}

void Add_Efield::post_force(
  const int step,
  const double,
  Integrate&,
  std::vector<Group>& group,
  Atom& atom,
  Box&,
  Force& force)
{
  for (auto local_atoms : get_local_atoms(atom))
    apply_field(step + 1, local_atoms.groups(group), local_atoms.atom, force, local_atoms.stream);
}

void Add_Efield::apply_field(
  int step, const std::vector<Group>& groups, Atom& atom, Force& force, gpuStream_t stream)
{
  const int n = atom.number_of_atoms;
  const auto selected = select_group(n, groups, table_.method, table_.group);
  if (!selected.count)
    return;
  const auto& field = table_.at(step);
  double* f = atom.force_per_atom.data();
  const int blocks = (selected.count - 1) / 64 + 1;
  if (use_bec_) {
    const auto& bec = model_bec(atom, force);
    add_efield_bec<<<blocks, 64, 0, stream>>>(
      n,
      selected.count,
      selected.ids,
      field[0],
      field[1],
      field[2],
      bec.data(),
      f,
      f + n,
      f + 2 * n);
  } else {
    const auto& charge = is_nep_charge_ ? model_charge(atom, force) : atom.charge;
    add_efield<<<blocks, 64, 0, stream>>>(
      selected.count,
      selected.ids,
      field[0],
      field[1],
      field[2],
      charge.data(),
      f,
      f + n,
      f + 2 * n);
  }
  GPU_CHECK_KERNEL
}

Add_Efield::Add_Efield(
  const std::vector<std::string>& tokens, const std::vector<Group>& group, bool is_nep_charge)
{
  apply_every_step();
  const int num_param = tokens.size();
  action_name = "add_efield";
  printf("Add electric field.\n");

  if (num_param < 4 || num_param > 7)
    PRINT_INPUT_ERROR("add_efield should have 3, 4, 5 or 6 parameters.\n");

  is_nep_charge_ = is_nep_charge;
  use_bec_ = is_nep_charge;
  if (num_param == 5 || num_param == 7) {
    const auto& mode = tokens.back();
    if (mode != "charge" && mode != "bec")
      PRINT_INPUT_ERROR("Mode can only be charge or bec.\n");
    use_bec_ = mode == "bec";
  }

  if (use_bec_ && !is_nep_charge_)
    PRINT_INPUT_ERROR("Cannot use bec for non-qNEP models.\n");
  if (is_nep_charge_)
    printf(
      "    using the %s values predicted by the NEP-Charge model.\n", use_bec_ ? "BEC" : "charge");

  table_.parse(tokens, group);
}
