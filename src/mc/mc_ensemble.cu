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
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <chrono>
#include <climits>
#include <fstream>
#include <numeric>
#include <string>

static NEP_Model_File
read_mc_model(const std::string& filename, std::vector<double>& energy_reference)
{
  auto file = NEP_Model::read(filename.c_str());
  if (file.name != "nep")
    PRINT_INPUT_ERROR("MC requires model nep.");
  energy_reference = file.energy_reference;
  return file;
}

MC_Ensemble::MC_Ensemble(
  const std::vector<std::string>& tokens,
  const std::string& potential_file_name,
  const std::string& column_description)
  : nep_model_(read_mc_model(potential_file_name, energy_reference_), true, "    ")
{
  const int num_param = tokens.size();
  mc_output_.open("mcmd.out", std::ios::app);
  mc_output_ << "# ";
  for (int n = 0; n < num_param; ++n) {
    mc_output_ << tokens[n] << " ";
  }
  mc_output_ << "\n";
  mc_output_ << "# " << column_description << std::endl;

  num_centers_.resize(1);

#ifdef DEBUG
  rng_ = std::mt19937(13579);
#else
  rng_ = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
}

MC_Ensemble::~MC_Ensemble(void) {}

void MC_Ensemble::reserve_trial(int rows)
{
  if (pe_.size() >= static_cast<size_t>(rows))
    return;
  const size_t count = rows + static_cast<size_t>(rows) / 10;
  const size_t radial = count * nep_model_.paramb.MN_radial;
  const size_t angular = count * nep_model_.paramb.MN_angular;
  NN_radial_.resize(count);
  NN_angular_.resize(count);
  local_type_.resize(count);
  t2_radial_.resize(radial);
  t2_angular_.resize(angular);
  x12_radial_.resize(radial);
  y12_radial_.resize(radial);
  z12_radial_.resize(radial);
  x12_angular_.resize(angular);
  y12_angular_.resize(angular);
  z12_angular_.resize(angular);
  pe_.resize(count);
}

void MC_Ensemble::evaluate_trial(int rows, int centers, std::vector<float>& energy)
{
  energy.resize(rows);
  nep_model_.compute_energy(
    rows,
    NN_radial_.data(),
    NN_angular_.data(),
    local_type_.data(),
    t2_radial_.data(),
    t2_angular_.data(),
    x12_radial_.data(),
    y12_radial_.data(),
    z12_radial_.data(),
    x12_angular_.data(),
    y12_angular_.data(),
    z12_angular_.data(),
    pe_.data(),
    centers_.data(),
    centers);
  pe_.copy_to_host(energy.data(), rows);
}

static __global__ void find_trial_centers(
  int N,
  Box box,
  int i,
  int j,
  bool remove_site,
  float cutoff_square,
  const double* x,
  const double* y,
  const double* z,
  const int* type,
  int* num_centers,
  int* centers)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N || type[n] < 0 || (remove_site && n == i))
    return;
  double dx = x[i] - x[n];
  double dy = y[i] - y[n];
  double dz = z[i] - z[n];
  apply_mic(box, dx, dy, dz);
  bool include = float(dx * dx + dy * dy + dz * dz) < cutoff_square;
  if (j >= 0 && !include) {
    dx = x[j] - x[n];
    dy = y[j] - y[n];
    dz = z[j] - z[n];
    apply_mic(box, dx, dy, dz);
    include = float(dx * dx + dy * dy + dz * dz) < cutoff_square;
  }
  if (include)
    centers[atomicAdd(num_centers, 1)] = n;
}

static __device__ int trial_type(int n, int i, int j, int new_type, const int* type)
{
  if (n == i)
    return new_type;
  if (n == j)
    return type[i];
  return type[n];
}

static __global__ void prepare_trial(
  int num_centers,
  int i,
  int j,
  int new_type,
  const int* type,
  int* centers,
  int* local_type,
  int* NN_radial,
  int* NN_angular)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= num_centers)
    return;
  if (new_type < 0 && k == num_centers - 1)
    centers[k] = i;
  const int n = centers[k];
  local_type[k] = type[n];
  NN_radial[k] = NN_angular[k] = 0;
  if (n != i || new_type >= 0) {
    local_type[k + num_centers] = trial_type(n, i, j, new_type, type);
    NN_radial[k + num_centers] = NN_angular[k + num_centers] = 0;
  }
}

static __global__ void find_trial_neighbors(
  NEP_Model::ParaMB paramb,
  int N,
  int num_centers,
  int rows,
  int i,
  int j,
  int new_type,
  Box box,
  const double* x,
  const double* y,
  const double* z,
  const int* type,
  const int* centers,
  const int* local_type,
  int* NN_radial,
  int* NN_angular,
  int* t2_radial,
  int* t2_angular,
  float* x12_radial,
  float* y12_radial,
  float* z12_radial,
  float* x12_angular,
  float* y12_angular,
  float* z12_angular)
{
  const int n2 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n2 >= N || type[n2] < 0)
    return;
  const int type_after = trial_type(n2, i, j, new_type, type);
  const double x2 = x[n2];
  const double y2 = y[n2];
  const double z2 = z[n2];
  for (int k = 0; k < num_centers; ++k) {
    const int n1 = centers[k];
    if (n1 == n2)
      continue;
    double dx = x2 - x[n1];
    double dy = y2 - y[n1];
    double dz = z2 - z[n1];
    apply_mic(box, dx, dy, dz);
    const float d2 = float(dx * dx + dy * dy + dz * dz);
    if (d2 >= paramb.rc_radial_max * paramb.rc_radial_max)
      continue;
    for (int state = 0; state < 2; ++state) {
      const int row = k + state * num_centers;
      const int t2 = state ? type_after : type[n2];
      if (row >= rows || t2 < 0)
        continue;
      const int t1 = local_type[row];
      const float radial = 0.5f * (paramb.rc_radial[t1] + paramb.rc_radial[t2]);
      const float angular = 0.5f * (paramb.rc_angular[t1] + paramb.rc_angular[t2]);
      if (d2 < radial * radial) {
        const int slot = atomicAdd(NN_radial + row, 1);
        if (slot < paramb.MN_radial) {
          const size_t index = size_t(slot) * rows + row;
          t2_radial[index] = t2;
          x12_radial[index] = float(dx);
          y12_radial[index] = float(dy);
          z12_radial[index] = float(dz);
        }
      }
      if (d2 < angular * angular) {
        const int slot = atomicAdd(NN_angular + row, 1);
        if (slot < paramb.MN_angular) {
          const size_t index = size_t(slot) * rows + row;
          t2_angular[index] = t2;
          x12_angular[index] = float(dx);
          y12_angular[index] = float(dy);
          z12_angular[index] = float(dz);
        }
      }
    }
  }
}

double
MC_Ensemble::trial_energy_change(const Atom& atom, const Box& box, int i, int j, int new_type)
{
  const int N = atom.number_of_atoms;
  const int blocks = (N - 1) / 64 + 1;
  const auto* x = atom.position_per_atom.data();
  const auto* y = x + N;
  const auto* z = y + N;
  const float rc = nep_model_.paramb.rc_radial_max;
  const bool remove_site = new_type < 0;
  if (centers_.size() < static_cast<size_t>(N))
    centers_.resize(N);
  CHECK(gpuMemset(num_centers_.data(), 0, sizeof(int)));
  find_trial_centers<<<blocks, 64>>>(
    N,
    box,
    i,
    j,
    remove_site,
    rc * rc,
    x,
    y,
    z,
    atom.type.data(),
    num_centers_.data(),
    centers_.data());
  GPU_CHECK_KERNEL
  int centers;
  num_centers_.copy_to_host(&centers);
  if (remove_site)
    ++centers;
  if (centers <= 0 || centers > INT_MAX / 2)
    PRINT_INPUT_ERROR("Invalid number of MC trial centers.");
  const int rows = 2 * centers - int(remove_site);
  reserve_trial(rows);
  prepare_trial<<<(centers - 1) / 64 + 1, 64>>>(
    centers,
    i,
    j,
    new_type,
    atom.type.data(),
    centers_.data(),
    local_type_.data(),
    NN_radial_.data(),
    NN_angular_.data());
  GPU_CHECK_KERNEL
  find_trial_neighbors<<<blocks, 64>>>(
    nep_model_.paramb,
    N,
    centers,
    rows,
    i,
    j,
    new_type,
    box,
    x,
    y,
    z,
    atom.type.data(),
    centers_.data(),
    local_type_.data(),
    NN_radial_.data(),
    NN_angular_.data(),
    t2_radial_.data(),
    t2_angular_.data(),
    x12_radial_.data(),
    y12_radial_.data(),
    z12_radial_.data(),
    x12_angular_.data(),
    y12_angular_.data(),
    z12_angular_.data());
  GPU_CHECK_KERNEL
  std::vector<float> energy;
  evaluate_trial(rows, centers, energy);
  const auto middle = energy.begin() + centers;
  if (remove_site) {
    return std::accumulate(middle, energy.end(), 0.0) -
           std::accumulate(energy.begin(), middle, 0.0);
  }
  return std::accumulate(middle, energy.end(), 0.0f) -
         std::accumulate(energy.begin(), middle, 0.0f);
}
