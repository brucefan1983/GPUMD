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
The canonical ensemble for MCMD.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "mc_ensemble_canonical.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cstring>

MC_Ensemble_Canonical::MC_Ensemble_Canonical(
  const std::vector<std::string>& tokens,
  int num_steps_mc_input,
  const std::string& potential_file_name)
  : MC_Ensemble(tokens, potential_file_name)
{
  num_steps_mc_ = num_steps_mc_input;
  NN_ij_.resize(1);
  NL_ij_.resize(1000);
}

MC_Ensemble_Canonical::~MC_Ensemble_Canonical(void) { mc_output_.close(); }

static __global__ void get_types(
  const int N,
  const int i,
  const int j,
  const int type_i,
  const int type_j,
  const int* g_type,
  int* g_type_before,
  int* g_type_after)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    g_type_before[n] = g_type[n];
    g_type_after[n] = g_type[n];
    if (n == i) {
      g_type_after[i] = type_j;
    }
    if (n == j) {
      g_type_after[j] = type_i;
    }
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

static __global__ void get_neighbors_of_i_and_j(
  const int N,
  const Box box,
  const int i,
  const int j,
  const float rc_radial_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  int* g_NN_ij,
  int* g_NL_ij,
  const int capacity)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    double x0 = g_x[n];
    double y0 = g_y[n];
    double z0 = g_z[n];
    double x0i = g_x[i] - x0;
    double y0i = g_y[i] - y0;
    double z0i = g_z[i] - z0;
    double x0j = g_x[j] - x0;
    double y0j = g_y[j] - y0;
    double z0j = g_z[j] - z0;

    apply_mic(box, x0i, y0i, z0i);
    float distance_square_i = float(x0i * x0i + y0i * y0i + z0i * z0i);
    apply_mic(box, x0j, y0j, z0j);
    float distance_square_j = float(x0j * x0j + y0j * y0j + z0j * z0j);

    if (distance_square_i < rc_radial_square || distance_square_j < rc_radial_square) {
      const int slot = atomicAdd(g_NN_ij, 1);
      GPU_CHECK_NEIGHBOR(slot, capacity);
      g_NL_ij[slot] = n;
    }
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
  float* g_z12_angular,
  const int radial_capacity,
  const int angular_capacity)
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
        GPU_CHECK_NEIGHBOR(count_radial, radial_capacity);
        int index_radial = count_radial * N_local + k;
        g_t2_radial_before[index_radial] = g_type_before[n2];
        g_t2_radial_after[index_radial] = g_type_after[n2];
        g_x12_radial[index_radial] = float(x12);
        g_y12_radial[index_radial] = float(y12);
        g_z12_radial[index_radial] = float(z12);
      }
      if (distance_square < rc_angular_square) {
        int count_angular = atomicAdd(&g_NN_angular[k], 1);
        GPU_CHECK_NEIGHBOR(count_angular, angular_capacity);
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

// a kernel with a single thread <<<1, 1>>>
static __global__ void exchange(
  const int i,
  const int j,
  const int type_i,
  const int type_j,
  int* g_type,
  double* g_mass,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  g_type[i] = type_j;
  g_type[j] = type_i;

  double mass_i = g_mass[i];
  g_mass[i] = g_mass[j];
  g_mass[j] = mass_i;

  double vx_i = g_vx[i];
  g_vx[i] = g_vx[j];
  g_vx[j] = vx_i;

  double vy_i = g_vy[i];
  g_vy[i] = g_vy[j];
  g_vy[j] = vy_i;

  double vz_i = g_vz[i];
  g_vz[i] = g_vz[j];
  g_vz[j] = vz_i;
}

void MC_Ensemble_Canonical::compute(
  int md_step,
  double temperature,
  Atom& atom,
  Box& box,
  std::vector<Group>& groups,
  int grouping_method,
  int group_id)
{
  if (check_if_small_box(nep_energy_.paramb.rc_radial_max, box)) {
    printf("Cannot use small box for MCMD.\n");
    exit(1);
  }

  if (type_before_.size() < static_cast<size_t>(atom.number_of_atoms)) {
    type_before_.resize(atom.number_of_atoms);
    type_after_.resize(atom.number_of_atoms);
  }

  int group_size =
    grouping_method >= 0 ? groups[grouping_method].cpu_size[group_id] : atom.number_of_atoms;
  std::uniform_int_distribution<int> r1(0, group_size - 1);

  int num_accepted = 0;
  for (int step = 0; step < num_steps_mc_; ++step) {

    int i = grouping_method >= 0
              ? groups[grouping_method]
                  .cpu_contents[groups[grouping_method].cpu_size_sum[group_id] + r1(rng_)]
              : r1(rng_);
    int type_i = atom.cpu_type[i];
    int j = 0, type_j = type_i;
    while (type_i == type_j) {
      j = grouping_method >= 0
            ? groups[grouping_method]
                .cpu_contents[groups[grouping_method].cpu_size_sum[group_id] + r1(rng_)]
            : r1(rng_);
      type_j = atom.cpu_type[j];
    }

    CHECK(gpuMemset(NN_ij_.data(), 0, sizeof(int)));
    get_neighbors_of_i_and_j<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
      atom.number_of_atoms,
      box,
      i,
      j,
      nep_energy_.paramb.rc_radial_max * nep_energy_.paramb.rc_radial_max,
      atom.position_per_atom.data(),
      atom.position_per_atom.data() + atom.number_of_atoms,
      atom.position_per_atom.data() + atom.number_of_atoms * 2,
      NN_ij_.data(),
      NL_ij_.data(),
      static_cast<int>(std::min(NL_ij_.size(), NN_radial_.size())));
    GPU_CHECK_KERNEL

    int NN_ij_cpu;
    NN_ij_.copy_to_host(&NN_ij_cpu);

    get_types<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
      atom.number_of_atoms,
      i,
      j,
      type_i,
      type_j,
      atom.type.data(),
      type_before_.data(),
      type_after_.data());
    GPU_CHECK_KERNEL

    find_local_types<<<(NN_ij_cpu - 1) / 64 + 1, 64>>>(
      NN_ij_cpu,
      NL_ij_.data(),
      type_before_.data(),
      type_after_.data(),
      local_type_before_.data(),
      local_type_after_.data());
    GPU_CHECK_KERNEL

    CHECK(gpuMemset(NN_radial_.data(), 0, sizeof(int) * NN_radial_.size()));
    CHECK(gpuMemset(NN_angular_.data(), 0, sizeof(int) * NN_angular_.size()));
    create_inputs_for_energy_calculator<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
      atom.number_of_atoms,
      NN_ij_cpu,
      NL_ij_.data(),
      box,
      nep_energy_.paramb.rc_radial_max * nep_energy_.paramb.rc_radial_max,
      nep_energy_.paramb.rc_angular_max * nep_energy_.paramb.rc_angular_max,
      atom.position_per_atom.data(),
      atom.position_per_atom.data() + atom.number_of_atoms,
      atom.position_per_atom.data() + atom.number_of_atoms * 2,
      type_before_.data(),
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
      z12_angular_.data(),
      static_cast<int>(t2_radial_before_.size() / std::max(NN_ij_cpu, 1)),
      static_cast<int>(t2_angular_before_.size() / std::max(NN_ij_cpu, 1)));
    GPU_CHECK_KERNEL

    nep_energy_.find_energy(
      NN_ij_cpu,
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
      NN_ij_cpu,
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

    std::vector<float> pe_before_cpu(NN_ij_cpu);
    std::vector<float> pe_after_cpu(NN_ij_cpu);
    pe_before_.copy_to_host(pe_before_cpu.data(), NN_ij_cpu);
    pe_after_.copy_to_host(pe_after_cpu.data(), NN_ij_cpu);
    float pe_before_total = 0.0f;
    float pe_after_total = 0.0f;
    for (int n = 0; n < NN_ij_cpu; ++n) {
      pe_before_total += pe_before_cpu[n];
      pe_after_total += pe_after_cpu[n];
    }
    // printf("        per-atom energy before swapping = %g eV.\n", pe_before_total / NN_ij_cpu);
    // printf("        per-atom energy after swapping = %g eV.\n", pe_after_total / NN_ij_cpu);
    float energy_difference = pe_after_total - pe_before_total;
    std::uniform_real_distribution<float> r2(0, 1);
    float random_number = r2(rng_);
    float probability = exp(-energy_difference / (K_B * temperature));

    if (random_number < probability) {
      ++num_accepted;

      atom.cpu_type[i] = type_j;
      atom.cpu_type[j] = type_i;

      double mass_i = atom.cpu_mass[i];
      atom.cpu_mass[i] = atom.cpu_mass[j];
      atom.cpu_mass[j] = mass_i;

      exchange<<<1, 1>>>(
        i,
        j,
        type_i,
        type_j,
        atom.type.data(),
        atom.mass.data(),
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + atom.number_of_atoms,
        atom.velocity_per_atom.data() + atom.number_of_atoms * 2);
    }
  }

  mc_output_ << md_step << "  " << num_accepted / double(num_steps_mc_) << std::endl;
}
