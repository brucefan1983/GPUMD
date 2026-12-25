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
Initialize the velocities of the system:
    total linear momentum is zero
    total angular momentum is zero
If DEBUG is on in the makefile, the velocities are the same from run to run.
If DEBUG is off, the velocities are different in different runs.

Major contributors:
  Zheyong Fan: Initial implementation.
  Shuning Pan: Reproducible velocity initialization with a user-supplied seed.
------------------------------------------------------------------------------*/

#include "model/atom.cuh"
#include "model/group.cuh"
#include "model/local_atoms.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "velocity.cuh"
#include <algorithm>
#include <cstdlib>
#include <vector>

void Velocity::scale(
  const double initial_temperature,
  const std::vector<double>& cpu_mass,
  double* cpu_vx,
  double* cpu_vy,
  double* cpu_vz)
{
  const int N = cpu_mass.size();
  double temperature = 0.0;
  for (int n = 0; n < N; ++n) {
    double v2 = cpu_vx[n] * cpu_vx[n] + cpu_vy[n] * cpu_vy[n] + cpu_vz[n] * cpu_vz[n];
    temperature += cpu_mass[n] * v2;
  }
  temperature /= 3.0 * K_B * N;
  double factor = sqrt(initial_temperature / temperature);
  for (int n = 0; n < N; ++n) {
    cpu_vx[n] *= factor;
    cpu_vy[n] *= factor;
    cpu_vz[n] *= factor;
  }
}

static __host__ __device__ void
get_angular_velocity(const double I[3][3], const double L[3], double w[3])
{
  double inverse[3][3]; // inverse of I
  inverse[0][0] = I[1][1] * I[2][2] - I[1][2] * I[2][1];
  inverse[0][1] = -(I[0][1] * I[2][2] - I[0][2] * I[2][1]);
  inverse[0][2] = I[0][1] * I[1][2] - I[0][2] * I[1][1];
  inverse[1][0] = -(I[1][0] * I[2][2] - I[1][2] * I[2][0]);
  inverse[1][1] = I[0][0] * I[2][2] - I[0][2] * I[2][0];
  inverse[1][2] = -(I[0][0] * I[1][2] - I[0][2] * I[1][0]);
  inverse[2][0] = I[1][0] * I[2][1] - I[1][1] * I[2][0];
  inverse[2][1] = -(I[0][0] * I[2][1] - I[0][1] * I[2][0]);
  inverse[2][2] = I[0][0] * I[1][1] - I[0][1] * I[1][0];
  double determinant = I[0][0] * I[1][1] * I[2][2] + I[0][1] * I[1][2] * I[2][0] +
                       I[0][2] * I[1][0] * I[2][1] - I[0][0] * I[1][2] * I[2][1] -
                       I[0][1] * I[1][0] * I[2][2] - I[2][0] * I[1][1] * I[0][2];
  if (determinant > -1.0e-10 && determinant < 1.0e-10) {
    w[0] = w[1] = w[2] = 0.0;
    return;
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      inverse[i][j] /= determinant;
    }
  }
  // w = inv(I) * L, because L = I * w
  w[0] = inverse[0][0] * L[0] + inverse[0][1] * L[1] + inverse[0][2] * L[2];
  w[1] = inverse[1][0] * L[0] + inverse[1][1] * L[1] + inverse[1][2] * L[2];
  w[2] = inverse[2][0] * L[0] + inverse[2][1] * L[1] + inverse[2][2] * L[2];
}

static __host__ __device__ void add_center_sums(
  int n, int N, const double* mass, const double* position, const double* velocity, double* values)
{
  const double m = mass[n];
  values[0] += m;
  for (int d = 0; d < 3; ++d) {
    values[1 + d] += m * position[n + d * N];
    values[4 + d] += m * velocity[n + d * N];
  }
}

static __host__ __device__ void add_rotation_sums(
  int n,
  int N,
  const double* mass,
  const double* position,
  const double* velocity,
  const double* parameters,
  double* values)
{
  const double m = mass[n];
  const double x = position[n] - parameters[0];
  const double y = position[n + N] - parameters[1];
  const double z = position[n + 2 * N] - parameters[2];
  const double vx = velocity[n] - parameters[3];
  const double vy = velocity[n + N] - parameters[4];
  const double vz = velocity[n + 2 * N] - parameters[5];
  values[0] += m * (y * y + z * z);
  values[1] += m * (x * x + z * z);
  values[2] += m * (x * x + y * y);
  values[3] -= m * x * y;
  values[4] -= m * y * z;
  values[5] -= m * x * z;
  values[6] += m * (y * vz - z * vy);
  values[7] += m * (z * vx - x * vz);
  values[8] += m * (x * vy - y * vx);
}

static __host__ __device__ void
subtract_motion(int n, int N, const double* position, const double* parameters, double* velocity)
{
  const double x = position[n] - parameters[0];
  const double y = position[n + N] - parameters[1];
  const double z = position[n + 2 * N] - parameters[2];
  velocity[n] -= parameters[3];
  velocity[n + N] -= parameters[4];
  velocity[n + 2 * N] -= parameters[5];
  velocity[n] -= parameters[7] * z - parameters[8] * y;
  velocity[n + N] -= parameters[8] * x - parameters[6] * z;
  velocity[n + 2 * N] -= parameters[6] * y - parameters[7] * x;
}

static constexpr int CORRECTION_BLOCK_SIZE = 128;

template <int NUM_COMPONENTS>
static __device__ void sum_correction_components(double (&values)[NUM_COMPONENTS])
{
  __shared__ double s_values[NUM_COMPONENTS][CORRECTION_BLOCK_SIZE];
  const int tid = threadIdx.x;
  for (int d = 0; d < NUM_COMPONENTS; ++d) {
    s_values[d][tid] = values[d];
  }
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (tid < offset) {
      for (int d = 0; d < NUM_COMPONENTS; ++d) {
        s_values[d][tid] += s_values[d][tid + offset];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int d = 0; d < NUM_COMPONENTS; ++d) {
      values[d] = s_values[d][0];
    }
  }
}

static __global__ void find_center_sums(
  const int N,
  Group_Selection selection,
  const double* mass,
  const double* position,
  const double* velocity,
  double* sums)
{
  // Total mass, mass-weighted position, and linear momentum.
  double values[7] = {0.0};
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < selection.count;
       k += blockDim.x * gridDim.x) {
    const int n = selection.ids ? selection.ids[k] : k;
    add_center_sums(n, N, mass, position, velocity, values);
  }
  sum_correction_components(values);
  if (threadIdx.x == 0) {
    for (int d = 0; d < 7; ++d) {
      sums[d * gridDim.x + blockIdx.x] = values[d];
    }
  }
}

static __host__ __device__ void correction_center(const double* values, double* parameters)
{
  for (int d = 0; d < 6; ++d)
    parameters[d] = values[d + 1] / values[0];
}

static __host__ __device__ void correction_rotation(const double* values, double* parameters)
{
  const double I[3][3] = {
    {values[0], values[3], values[5]},
    {values[3], values[1], values[4]},
    {values[5], values[4], values[2]}};
  get_angular_velocity(I, values + 6, parameters + 6);
}

template <int count>
static __global__ void reduce_correction(int num_blocks, const double* sums, double* parameters)
{
  double values[count] = {};
  for (int k = threadIdx.x; k < num_blocks; k += blockDim.x)
    for (int d = 0; d < count; ++d)
      values[d] += sums[d * num_blocks + k];
  sum_correction_components(values);
  if (threadIdx.x == 0) {
    if (count == 7) {
      correction_center(values, parameters);
    } else {
      correction_rotation(values, parameters);
    }
  }
}

static __global__ void find_rotation_sums(
  const int N,
  Group_Selection selection,
  const double* mass,
  const double* position,
  const double* velocity,
  const double* parameters,
  double* sums)
{
  // Six independent inertia components followed by angular momentum.
  double values[9] = {0.0};
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < selection.count;
       k += blockDim.x * gridDim.x) {
    const int n = selection.ids ? selection.ids[k] : k;
    add_rotation_sums(n, N, mass, position, velocity, parameters, values);
  }
  sum_correction_components(values);
  if (threadIdx.x == 0) {
    for (int d = 0; d < 9; ++d) {
      sums[d * gridDim.x + blockIdx.x] = values[d];
    }
  }
}

static __global__ void apply_velocity_correction(
  const int N,
  Group_Selection selection,
  const double* position,
  const double* parameters,
  double* velocity)
{
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < selection.count;
       k += blockDim.x * gridDim.x) {
    const int n = selection.ids ? selection.ids[k] : k;
    subtract_motion(n, N, position, parameters, velocity);
  }
}

static __host__ __device__ double
interpolate_velocity(double r, double clo, double chi, double vlo, double vhi)
{
  if (r <= clo)
    return vlo;
  if (r >= chi)
    return vhi;
  const double fraction = (r - clo) / (chi - clo);
  return (1.0 - fraction) * vlo + fraction * vhi;
}

static __global__ void apply_velocity_ramp(
  Group_Selection selection,
  double vlo,
  double vhi,
  double clo,
  double chi,
  const double* position,
  double* velocity)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < selection.count) {
    const int n = selection.ids ? selection.ids[k] : k;
    velocity[n] += interpolate_velocity(position[n], clo, chi, vlo, vhi);
  }
}

void Velocity::apply_ramp(
  const int vdim,
  const double vlo,
  const double vhi,
  const int dim,
  const double clo,
  const double chi,
  const int method,
  const int label,
  const std::vector<Group>& group,
  const Local_Atom_Range& atoms)
{
  for (auto local_atoms : atoms) {
    auto& local_atom = local_atoms.atom;
    const int n = local_atom.number_of_atoms;
    const auto selection = select_group(n, local_atoms.groups(group), method, label);
    if (!selection.count)
      continue;
    apply_velocity_ramp<<<(selection.count - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      selection,
      vlo,
      vhi,
      clo,
      chi,
      local_atom.position_per_atom.data() + dim * n,
      local_atom.velocity_per_atom.data() + vdim * n);
    GPU_CHECK_KERNEL
  }
}

void Velocity::correct_velocity(
  int step, const std::vector<Group>& group, const Local_Atom_Range& atoms)
{
  if (!do_velocity_correction || step % velocity_correction_interval != 0)
    return;

  const int method = velocity_correction_group_method;
  const int num_groups = method < 0 ? 1 : group[method].number;
  for (auto local_atoms : atoms) {
    auto& atom = local_atoms.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    const auto stream = local_atoms.stream;
    const int max_blocks = std::min((n - 1) / CORRECTION_BLOCK_SIZE + 1, 1024);
    const size_t required = 9 * (max_blocks + 1);
    if (correction_sums_.size() < required)
      correction_sums_.resize(required);
    auto* sums = correction_sums_.data();
    auto* values = sums + 9 * max_blocks;
    const auto* x = atom.position_per_atom.data();
    auto* v = atom.velocity_per_atom.data();
    for (int label = 0; label < num_groups; ++label) {
      const auto selection = select_group(n, local_atoms.groups(group), method, label);
      if (!selection.count)
        continue;
      const int blocks = std::min((selection.count - 1) / CORRECTION_BLOCK_SIZE + 1, max_blocks);
      find_center_sums<<<blocks, CORRECTION_BLOCK_SIZE, 0, stream>>>(
        n, selection, atom.mass.data(), x, v, sums);
      GPU_CHECK_KERNEL
      reduce_correction<7><<<1, CORRECTION_BLOCK_SIZE, 0, stream>>>(blocks, sums, values);
      GPU_CHECK_KERNEL
      find_rotation_sums<<<blocks, CORRECTION_BLOCK_SIZE, 0, stream>>>(
        n, selection, atom.mass.data(), x, v, values, sums);
      GPU_CHECK_KERNEL
      reduce_correction<9><<<1, CORRECTION_BLOCK_SIZE, 0, stream>>>(blocks, sums, values);
      GPU_CHECK_KERNEL
      apply_velocity_correction<<<blocks, CORRECTION_BLOCK_SIZE, 0, stream>>>(
        n, selection, x, values, v);
      GPU_CHECK_KERNEL
    }
  }
}

void Velocity::initialize_cpu(const double initial_temperature, Atom& atom, bool use_seed, int seed)
{
  const int n = atom.number_of_atoms;
  const auto* mass = atom.cpu_mass.data();
  const auto* position = atom.cpu_position_per_atom.data();
  auto* velocity = atom.cpu_velocity_per_atom.data();
  double center[7] = {}, rotation[9] = {}, parameters[9];
  for (int i = 0; i < n; ++i) {
    for (int d = 0; d < 3; ++d) {
      if (use_seed)
        srand(static_cast<unsigned int>(seed) + 3u * i + d);
      velocity[i + d * n] = -1.0 + (rand() * 2.0) / RAND_MAX;
    }
    add_center_sums(i, n, mass, position, velocity, center);
  }
  correction_center(center, parameters);
  for (int i = 0; i < n; ++i)
    add_rotation_sums(i, n, mass, position, velocity, parameters, rotation);
  correction_rotation(rotation, parameters);
  for (int i = 0; i < n; ++i)
    subtract_motion(i, n, position, parameters, velocity);
  scale(initial_temperature, atom.cpu_mass, velocity, velocity + n, velocity + 2 * n);
}

void Velocity::finalize()
{
  do_velocity_correction = false;
  velocity_correction_group_method = -1;
}
