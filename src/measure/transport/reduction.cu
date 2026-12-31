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

#include "reduction.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

static __global__ void
gpu_sum_components(size_t n, const double* values, double* sums, size_t stride)
{
  const int tid = threadIdx.x;
  __shared__ double partial[1024];
  double sum = 0.0;
  for (size_t i = tid; i < n; i += blockDim.x) {
    sum += values[i + n * blockIdx.x];
  }
  partial[tid] = sum;
  __syncthreads();
  for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
    if (tid < k) {
      partial[tid] += partial[tid + k];
    }
    __syncthreads();
  }
  if (tid == 0) {
    sums[stride * blockIdx.x] = partial[0];
  }
}

void sum_components(
  size_t n, int components, const double* values, double* sums, size_t stride, gpuStream_t stream)
{
  gpu_sum_components<<<components, 1024, 0, stream>>>(n, values, sums, stride);
  GPU_CHECK_KERNEL
}

static __global__ void
gpu_remove_mean_force(int n, double inverse_n, double* force, TransportSum<3> sums)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    force[i] -= sums[0] * inverse_n;
    force[i + n] -= sums[1] * inverse_n;
    force[i + 2 * n] -= sums[2] * inverse_n;
  }
}

void remove_mean_force(int n, int total, double* force, TransportSum<3> sums, gpuStream_t stream)
{
  gpu_remove_mean_force<<<(n - 1) / 128 + 1, 128, 0, stream>>>(n, 1.0 / total, force, sums);
  GPU_CHECK_KERNEL
}
