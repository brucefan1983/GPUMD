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

#pragma once

#include "model/box.cuh"
#include "reaxff_types.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

namespace reaxff
{

template <typename T>
static __device__ __forceinline__ T r_ldg(const T* ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <int LANES, typename T>
static __device__ __forceinline__ T subwarp_reduce_sum(T val)
{
#pragma unroll
  for (int offset = LANES / 2; offset > 0; offset >>= 1) {
#if defined(USE_HIP) || defined(__HIPCC__)
    val += __shfl_down(val, offset, LANES);
#else
    val += __shfl_down_sync(0xffffffffu, val, offset, LANES);
#endif
  }
  return val;
}

template <int BLOCK_SIZE>
static __device__ __forceinline__ double block_reduce_sum(double val, double* s_buf)
{
  const int tid = threadIdx.x;
  s_buf[tid] = val;
  __syncthreads();
  for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_buf[tid] += s_buf[tid + stride];
    __syncthreads();
  }
  return s_buf[0];
}

template <int BLOCK_SIZE>
static __device__ __forceinline__ void
block_reduce_sum2(double v0, double v1, double* s0, double* s1, double& out0, double& out1)
{
  const int tid = threadIdx.x;
  s0[tid] = v0;
  s1[tid] = v1;
  __syncthreads();
  for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s0[tid] += s0[tid + stride];
      s1[tid] += s1[tid + stride];
    }
    __syncthreads();
  }
  out0 = s0[0];
  out1 = s1[0];
}

template <int BLOCK_SIZE>
static __device__ __forceinline__ void block_reduce_sum4(
  double v0,
  double v1,
  double v2,
  double v3,
  double* s0,
  double* s1,
  double* s2,
  double* s3,
  double& out0,
  double& out1,
  double& out2,
  double& out3)
{
  const int tid = threadIdx.x;
  s0[tid] = v0;
  s1[tid] = v1;
  s2[tid] = v2;
  s3[tid] = v3;
  __syncthreads();
  for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s0[tid] += s0[tid + stride];
      s1[tid] += s1[tid + stride];
      s2[tid] += s2[tid + stride];
      s3[tid] += s3[tid + stride];
    }
    __syncthreads();
  }
  out0 = s0[0];
  out1 = s1[0];
  out2 = s2[0];
  out3 = s3[0];
}

template <typename real>
static __device__ __forceinline__ void
add_atom_virial(int a, int N, real rx, real ry, real rz, real fx, real fy, real fz, real* g_virial)
{
  const real w[9] = {
    rx * fx, ry * fy, rz * fz, rx * fy, rx * fz, ry * fz, ry * fx, rz * fx, rz * fy};
#pragma unroll
  for (int c = 0; c < 9; ++c) {
    atomicAdd(&g_virial[a + c * N], w[c]);
  }
}

template <typename real>
static __device__ __forceinline__ void add_owner_pair_force_virial(
  int owner,
  int target,
  int N,
  real r_ot_x,
  real r_ot_y,
  real r_ot_z,
  real gx,
  real gy,
  real gz,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  atomicAdd(&g_fx[owner], gx);
  atomicAdd(&g_fy[owner], gy);
  atomicAdd(&g_fz[owner], gz);
  atomicAdd(&g_fx[target], -gx);
  atomicAdd(&g_fy[target], -gy);
  atomicAdd(&g_fz[target], -gz);
  add_atom_virial<real>(target, N, -r_ot_x, -r_ot_y, -r_ot_z, gx, gy, gz, g_virial);
}

template <typename real>
static __device__ __forceinline__ void add_pair_force_virial(
  int a,
  int b,
  int N,
  real rx,
  real ry,
  real rz,
  real gx,
  real gy,
  real gz,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  atomicAdd(&g_fx[a], gx);
  atomicAdd(&g_fy[a], gy);
  atomicAdd(&g_fz[a], gz);
  atomicAdd(&g_fx[b], -gx);
  atomicAdd(&g_fy[b], -gy);
  atomicAdd(&g_fz[b], -gz);

  const real half = real(-0.5);
  const real w[9] = {
    half * rx * gx,
    half * ry * gy,
    half * rz * gz,
    half * rx * gy,
    half * rx * gz,
    half * ry * gz,
    half * ry * gx,
    half * rz * gx,
    half * rz * gy};

#pragma unroll
  for (int c = 0; c < 9; ++c) {
    atomicAdd(&g_virial[a + c * N], w[c]);
    atomicAdd(&g_virial[b + c * N], w[c]);
  }
}

} // namespace reaxff
