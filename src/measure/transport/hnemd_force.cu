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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "hnemd_force.cuh"
#include "measure/transport/reduction.cuh"
#include "transport_buffer.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

double get_hnemd_field_magnitude(const double fe_x, const double fe_y, const double fe_z)
{
  const double fe = sqrt(fe_x * fe_x + fe_y * fe_y + fe_z * fe_z);
  if (!std::isfinite(fe) || fe <= 0.0) {
    PRINT_INPUT_ERROR("The driving field magnitude must be finite and positive.");
  }
  return fe;
}

static __global__ void gpu_add_hnemd_force(
  int N,
  double fe_x,
  double fe_y,
  double fe_z,
  double* g_sxx,
  double* g_sxy,
  double* g_sxz,
  double* g_syx,
  double* g_syy,
  double* g_syz,
  double* g_szx,
  double* g_szy,
  double* g_szz,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    g_fx[i] += fe_x * g_sxx[i] + fe_y * g_syx[i] + fe_z * g_szx[i];
    g_fy[i] += fe_x * g_sxy[i] + fe_y * g_syy[i] + fe_z * g_szy[i];
    g_fz[i] += fe_x * g_sxz[i] + fe_y * g_syz[i] + fe_z * g_szz[i];
  }
}

static void add_hnemd_force(
  const int number_of_atoms,
  const double fe_x,
  const double fe_y,
  const double fe_z,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& force_sum,
  gpuStream_t stream)
{
  // the virial tensor:
  // xx xy xz    0 3 4
  // yx yy yz    6 1 5
  // zx zy zz    7 8 2
  gpu_add_hnemd_force<<<(number_of_atoms - 1) / 128 + 1, 128, 0, stream>>>(
    number_of_atoms,
    fe_x,
    fe_y,
    fe_z,
    virial_per_atom.data() + 0 * number_of_atoms,
    virial_per_atom.data() + 3 * number_of_atoms,
    virial_per_atom.data() + 4 * number_of_atoms,
    virial_per_atom.data() + 6 * number_of_atoms,
    virial_per_atom.data() + 1 * number_of_atoms,
    virial_per_atom.data() + 5 * number_of_atoms,
    virial_per_atom.data() + 7 * number_of_atoms,
    virial_per_atom.data() + 8 * number_of_atoms,
    virial_per_atom.data() + 2 * number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + 2 * number_of_atoms);

  sum_components(number_of_atoms, 3, force_per_atom.data(), force_sum.data(), 1, stream);
}

void apply_hnemd_force(
  const Local_Atom_Range& atoms, double fe_x, double fe_y, double fe_z, TransportBuffer& force_sum)
{
  for (const auto& local_atoms : atoms) {
    auto& atom_data = local_atoms.atom;
    if (!atom_data.number_of_atoms)
      continue;
    add_hnemd_force(
      atom_data.number_of_atoms,
      fe_x,
      fe_y,
      fe_z,
      atom_data.virial_per_atom,
      atom_data.force_per_atom,
      force_sum[local_atoms.index],
      local_atoms.stream);
  }
  force_sum.sum_to_all(atoms);
  for (const auto& local_atoms : atoms) {
    auto& atom_data = local_atoms.atom;
    if (atom_data.number_of_atoms)
      remove_mean_force(
        atom_data.number_of_atoms,
        atoms.number_of_atoms(),
        atom_data.force_per_atom.data(),
        force_sum[local_atoms.index].data(),
        local_atoms.stream);
  }
}
