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
The abstract base class (ABC) for the MC_Ensemble classes.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "mc_ensemble.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include <chrono>
#include <fstream>
#include <string>

MC_Ensemble::MC_Ensemble(
  const std::vector<std::string>& tokens,
  const std::string& potential_file_name,
  const std::string& column_description)
{
  const int num_param = tokens.size();
  mc_output_.open("mcmd.out", std::ios::app);
  mc_output_ << "# ";
  for (int n = 0; n < num_param; ++n) {
    mc_output_ << tokens[n] << " ";
  }
  mc_output_ << "\n";
  mc_output_ << "# " << column_description << std::endl;

  nep_energy_.initialize(potential_file_name.c_str());

#ifdef DEBUG
  rng_ = std::mt19937(13579);
#else
  rng_ = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
}

MC_Ensemble::~MC_Ensemble(void) {}

void MC_Ensemble::allocate_swap_workspace()
{
  const int n_max = 1000;
  const int m_max = 1000;
  NN_radial_.resize(n_max);
  NN_angular_.resize(n_max);
  local_type_before_.resize(n_max);
  local_type_after_.resize(n_max);
  t2_radial_before_.resize(n_max * m_max);
  t2_radial_after_.resize(n_max * m_max);
  t2_angular_before_.resize(n_max * m_max);
  t2_angular_after_.resize(n_max * m_max);
  x12_radial_.resize(n_max * m_max);
  y12_radial_.resize(n_max * m_max);
  z12_radial_.resize(n_max * m_max);
  x12_angular_.resize(n_max * m_max);
  y12_angular_.resize(n_max * m_max);
  z12_angular_.resize(n_max * m_max);
  pe_before_.resize(n_max);
  pe_after_.resize(n_max);
}

bool MC_Ensemble::check_if_small_box(const double rc, const Box& box)
{
  double volume = box.get_volume();
  double thickness_x = volume / box.get_area(0);
  double thickness_y = volume / box.get_area(1);
  double thickness_z = volume / box.get_area(2);
  bool is_small_box = false;
  if (box.pbc_x && thickness_x <= 2.0 * rc) {
    is_small_box = true;
  }
  if (box.pbc_y && thickness_y <= 2.0 * rc) {
    is_small_box = true;
  }
  if (box.pbc_z && thickness_z <= 2.0 * rc) {
    is_small_box = true;
  }
  return is_small_box;
}

void MC_Ensemble::prepare_swap(const Atom& atom, const Box& box)
{
  if (check_if_small_box(nep_energy_.paramb.rc_radial_max, box)) {
    printf("Cannot use small box for MCMD.\n");
    exit(1);
  }

  if (type_after_.size() < static_cast<size_t>(atom.number_of_atoms)) {
    type_after_.resize(atom.number_of_atoms);
  }
}

static __global__ void find_local_types(
  const int N_local,
  const int* atom_local,
  const int* g_type_before,
  const int* g_type_after,
  int* g_local_type_before,
  int* g_local_type_after)
{
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < N_local) {
    int n = atom_local[k];
    g_local_type_before[k] = g_type_before[n];
    g_local_type_after[k] = g_type_after[n];
  }
}

static __global__ void create_inputs_for_energy_calculator(
  const int N,
  const int N_local,
  const int* atom_local,
  const Box box,
  const float rc_radial_square,
  const float rc_angular_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* g_type_before,
  const int* g_type_after,
  int* g_NN_radial,
  int* g_NN_angular,
  int* g_t2_radial_before,
  int* g_t2_radial_after,
  int* g_t2_angular_before,
  int* g_t2_angular_after,
  float* g_x12_radial,
  float* g_y12_radial,
  float* g_z12_radial,
  float* g_x12_angular,
  float* g_y12_angular,
  float* g_z12_angular)
{
  int n2 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n2 < N) {
    double x2 = g_x[n2];
    double y2 = g_y[n2];
    double z2 = g_z[n2];

    for (int k = 0; k < N_local; ++k) {
      int n1 = atom_local[k];
      if (n1 == n2) {
        continue;
      }
      double x12 = x2 - g_x[n1];
      double y12 = y2 - g_y[n1];
      double z12 = z2 - g_z[n1];
      apply_mic(box, x12, y12, z12);
      float distance_square = float(x12 * x12 + y12 * y12 + z12 * z12);
      if (distance_square < rc_radial_square) {
        int count_radial = atomicAdd(&g_NN_radial[k], 1);
        int index_radial = count_radial * N_local + k;
        g_t2_radial_before[index_radial] = g_type_before[n2];
        g_t2_radial_after[index_radial] = g_type_after[n2];
        g_x12_radial[index_radial] = float(x12);
        g_y12_radial[index_radial] = float(y12);
        g_z12_radial[index_radial] = float(z12);
      }
      if (distance_square < rc_angular_square) {
        int count_angular = atomicAdd(&g_NN_angular[k], 1);
        int index_angular = count_angular * N_local + k;
        g_t2_angular_before[index_angular] = g_type_before[n2];
        g_t2_angular_after[index_angular] = g_type_after[n2];
        g_x12_angular[index_angular] = float(x12);
        g_y12_angular[index_angular] = float(y12);
        g_z12_angular[index_angular] = float(z12);
      }
    }
  }
}

float MC_Ensemble::compute_energy_difference(
  const Atom& atom, const Box& box, int num_local_atoms, const int* local_atoms)
{
  find_local_types<<<(num_local_atoms - 1) / 64 + 1, 64>>>(
    num_local_atoms,
    local_atoms,
    atom.type.data(),
    type_after_.data(),
    local_type_before_.data(),
    local_type_after_.data());
  GPU_CHECK_KERNEL

  CHECK(gpuMemset(NN_radial_.data(), 0, sizeof(int) * NN_radial_.size()));
  CHECK(gpuMemset(NN_angular_.data(), 0, sizeof(int) * NN_angular_.size()));
  create_inputs_for_energy_calculator<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
    atom.number_of_atoms,
    num_local_atoms,
    local_atoms,
    box,
    nep_energy_.paramb.rc_radial_max * nep_energy_.paramb.rc_radial_max,
    nep_energy_.paramb.rc_angular_max * nep_energy_.paramb.rc_angular_max,
    atom.position_per_atom.data(),
    atom.position_per_atom.data() + atom.number_of_atoms,
    atom.position_per_atom.data() + atom.number_of_atoms * 2,
    atom.type.data(),
    type_after_.data(),
    NN_radial_.data(),
    NN_angular_.data(),
    t2_radial_before_.data(),
    t2_radial_after_.data(),
    t2_angular_before_.data(),
    t2_angular_after_.data(),
    x12_radial_.data(),
    y12_radial_.data(),
    z12_radial_.data(),
    x12_angular_.data(),
    y12_angular_.data(),
    z12_angular_.data());
  GPU_CHECK_KERNEL

  nep_energy_.find_energy(
    num_local_atoms,
    NN_radial_.data(),
    NN_angular_.data(),
    local_type_before_.data(),
    t2_radial_before_.data(),
    t2_angular_before_.data(),
    x12_radial_.data(),
    y12_radial_.data(),
    z12_radial_.data(),
    x12_angular_.data(),
    y12_angular_.data(),
    z12_angular_.data(),
    pe_before_.data());

  nep_energy_.find_energy(
    num_local_atoms,
    NN_radial_.data(),
    NN_angular_.data(),
    local_type_after_.data(),
    t2_radial_after_.data(),
    t2_angular_after_.data(),
    x12_radial_.data(),
    y12_radial_.data(),
    z12_radial_.data(),
    x12_angular_.data(),
    y12_angular_.data(),
    z12_angular_.data(),
    pe_after_.data());

  std::vector<float> pe_before_cpu(num_local_atoms);
  std::vector<float> pe_after_cpu(num_local_atoms);
  pe_before_.copy_to_host(pe_before_cpu.data(), num_local_atoms);
  pe_after_.copy_to_host(pe_after_cpu.data(), num_local_atoms);
  float pe_before_total = 0.0f;
  float pe_after_total = 0.0f;
  for (int n = 0; n < num_local_atoms; ++n) {
    pe_before_total += pe_before_cpu[n];
    pe_after_total += pe_after_cpu[n];
  }
  return pe_after_total - pe_before_total;
}
