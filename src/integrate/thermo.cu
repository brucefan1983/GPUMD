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
Calculate global thermodynamic properties from basic per-atom data.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "thermo.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

struct Thermo_Inputs {
  const double* mass;
  const double* potential;
  const double* vx;
  const double* vy;
  const double* vz;
  const double* virial[6];

  Thermo_Inputs(
    int stride,
    const GPU_Vector<double>& masses,
    const GPU_Vector<double>& energies,
    const GPU_Vector<double>& velocities,
    const GPU_Vector<double>& virials)
    : mass(masses.data()),
      potential(energies.data()),
      vx(velocities.data()),
      vy(vx + stride),
      vz(vy + stride)
  {
    for (int d = 0; d < 6; ++d)
      virial[d] = virials.data() + d * stride;
  }
};

static __device__ __forceinline__ double pressure_sum(
  const int first,
  const int end,
  const int stride,
  const double* mass,
  const double* va,
  const double* vb,
  const double* virial)
{
  double sum = 0.0;
  for (int n = first; n < end; n += stride)
    sum += virial[n] + va[n] * vb[n] * mass[n];
  return sum;
}

static __device__ __forceinline__ double thermo_sum(
  const int quantity, const int first, const int end, const int stride, const Thermo_Inputs& input)
{
  double sum = 0.0;
  switch (quantity) {
    case 0:
      for (int n = first; n < end; n += stride) {
        const double vx = input.vx[n];
        const double vy = input.vy[n];
        const double vz = input.vz[n];
        sum += (vx * vx + vy * vy + vz * vz) * input.mass[n];
      }
      break;
    case 1:
      for (int n = first; n < end; n += stride)
        sum += input.potential[n];
      break;
    case 2:
      return pressure_sum(first, end, stride, input.mass, input.vx, input.vx, input.virial[0]);
    case 3:
      return pressure_sum(first, end, stride, input.mass, input.vy, input.vy, input.virial[1]);
    case 4:
      return pressure_sum(first, end, stride, input.mass, input.vz, input.vz, input.virial[2]);
    case 5:
      return pressure_sum(first, end, stride, input.mass, input.vx, input.vy, input.virial[3]);
    case 6:
      return pressure_sum(first, end, stride, input.mass, input.vx, input.vz, input.virial[4]);
    case 7:
      return pressure_sum(first, end, stride, input.mass, input.vy, input.vz, input.virial[5]);
  }
  return sum;
}

static __device__ __forceinline__ void reduce_thermo(double* s_data, double sum)
{
  const int tid = threadIdx.x;
  s_data[tid] = sum;
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset)
      s_data[tid] += s_data[tid + offset];
    __syncthreads();
  }
}

static __device__ __forceinline__ void
finish_thermo(double sum, int quantity, int degrees_of_freedom, double volume, double* thermo)
{
  if (quantity == 0)
    thermo[0] = sum / (degrees_of_freedom * K_B);
  else if (quantity == 1)
    thermo[1] = sum;
  else
    thermo[quantity] = sum / volume;
}

static __global__ void gpu_find_thermo_single(
  const int N,
  const int degrees_of_freedom,
  const double volume,
  const Thermo_Inputs input,
  double* g_thermo)
{
  const int quantity = blockIdx.x;
  const int start = blockIdx.y * N;
  const double sum = thermo_sum(quantity, start + threadIdx.x, start + N, blockDim.x, input);
  __shared__ double s_data[1024];
  reduce_thermo(s_data, sum);
  if (threadIdx.x == 0)
    finish_thermo(s_data[0], quantity, degrees_of_freedom, volume, g_thermo + blockIdx.y * 8);
}

static __global__ void
gpu_find_thermo_partial(const int N, const Thermo_Inputs input, double* g_partial)
{
  const int tid = threadIdx.x;
  const int quantity = blockIdx.y;
  const int partial_index = blockIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double sum = thermo_sum(quantity, partial_index * blockDim.x + tid, N, stride, input);
  __shared__ double s_data[256];
  reduce_thermo(s_data, sum);
  if (tid == 0)
    g_partial[quantity * gridDim.x + partial_index] = s_data[0];
}

// Second stage for large systems. The reduction order is fixed and no atomics
// are used, so repeated runs of the same executable remain deterministic.
static __global__ void gpu_reduce_thermo_partial(
  const int number_of_partial_blocks,
  const int N_temperature,
  const double volume,
  const double* g_partial,
  double* g_thermo)
{
  const int tid = threadIdx.x;
  const int quantity = blockIdx.x;
  double sum = 0.0;

  for (int n = tid; n < number_of_partial_blocks; n += blockDim.x) {
    sum += g_partial[quantity * number_of_partial_blocks + n];
  }

  __shared__ double s_data[1024];
  reduce_thermo(s_data, sum);
  if (tid == 0)
    finish_thermo(s_data[0], quantity, 3 * N_temperature, volume, g_thermo);
}

static void launch_thermo(
  int count,
  int atoms_per_system,
  int degrees_of_freedom,
  double volume,
  const Thermo_Inputs& input,
  GPU_Vector<double>& thermo,
  gpuStream_t stream,
  int block_size,
  int properties = 8)
{
  gpu_find_thermo_single<<<dim3(properties, count), block_size, 0, stream>>>(
    atoms_per_system, degrees_of_freedom, volume, input, thermo.data());
  GPU_CHECK_KERNEL
}

void Thermo::compute_batch(
  const int count,
  const int atoms_per_system,
  const int degrees_of_freedom,
  const double volume,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential,
  const GPU_Vector<double>& velocity,
  const GPU_Vector<double>& virial,
  GPU_Vector<double>& thermo,
  const gpuStream_t stream)
{
  const Thermo_Inputs input(count * atoms_per_system, mass, potential, velocity, virial);
  launch_thermo(count, atoms_per_system, degrees_of_freedom, volume, input, thermo, stream, 1024);
}

void Thermo::compute(
  const int number_of_atoms_for_temperature,
  const double volume,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<double>& velocity_per_atom,
  const GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& thermo,
  const gpuStream_t stream,
  int properties)
{
  if (properties < 1 || properties > 8)
    PRINT_INPUT_ERROR("Invalid number of thermodynamic properties.");
  const int number_of_atoms = mass.size();
  const Thermo_Inputs input(
    number_of_atoms, mass, potential_per_atom, velocity_per_atom, virial_per_atom);

  // Use the smallest power-of-two block that covers small systems.
  int block_size = 32;
  while (block_size < number_of_atoms && block_size < 1024) {
    block_size <<= 1;
  }

  // Use a two-stage reduction once 16 or more 256-thread partial blocks are
  // available. Smaller systems avoid the extra kernel launch.
  int number_of_partial_blocks = (number_of_atoms + 255) / 256;
  if (number_of_partial_blocks < 16) {
    launch_thermo(
      1,
      number_of_atoms,
      3 * number_of_atoms_for_temperature,
      volume,
      input,
      thermo,
      stream,
      block_size,
      properties);
    return;
  }

  if (number_of_sms_ == 0) {
    int device;
    CHECK(gpuGetDevice(&device));
    gpuDeviceProp device_prop;
    CHECK(gpuGetDeviceProperties(&device_prop, device));
    number_of_sms_ = device_prop.multiProcessorCount;
  }

  const int max_partial_blocks = number_of_sms_ * 2 < 1024 ? number_of_sms_ * 2 : 1024;
  if (number_of_partial_blocks > max_partial_blocks) {
    number_of_partial_blocks = max_partial_blocks;
  }

  const size_t partial_size = 8 * static_cast<size_t>(number_of_partial_blocks);
  if (partial_.size() < partial_size) {
    partial_.resize(partial_size);
  }

  const dim3 grid(number_of_partial_blocks, properties);
  gpu_find_thermo_partial<<<grid, 256, 0, stream>>>(number_of_atoms, input, partial_.data());
  GPU_CHECK_KERNEL

  int reduction_block_size = 32;
  while (reduction_block_size < number_of_partial_blocks && reduction_block_size < 1024) {
    reduction_block_size <<= 1;
  }
  gpu_reduce_thermo_partial<<<properties, reduction_block_size, 0, stream>>>(
    number_of_partial_blocks,
    number_of_atoms_for_temperature,
    volume,
    partial_.data(),
    thermo.data());
  GPU_CHECK_KERNEL
}
