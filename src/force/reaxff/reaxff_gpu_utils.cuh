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

struct ExpandedBox {
  int num_cells[3] = {1, 1, 1};
  double h[18] = {0.0};
};

inline bool get_expanded_box(const double rc, const Box& box, ExpandedBox& ebox)
{
  const double volume = box.get_volume();
  const double tx = volume / box.get_area(0);
  const double ty = volume / box.get_area(1);
  const double tz = volume / box.get_area(2);

  ebox.num_cells[0] = box.pbc_x ? std::max(1, static_cast<int>(std::ceil(2.0 * rc / tx))) : 1;
  ebox.num_cells[1] = box.pbc_y ? std::max(1, static_cast<int>(std::ceil(2.0 * rc / ty))) : 1;
  ebox.num_cells[2] = box.pbc_z ? std::max(1, static_cast<int>(std::ceil(2.0 * rc / tz))) : 1;

  // Use small-box periodic-image path whenever any periodic thickness < 2*(rc + skin)
  const double min_large = 2.0 * (rc + 1.0);
  const bool is_small =
    (box.pbc_x && tx < min_large) || (box.pbc_y && ty < min_large) || (box.pbc_z && tz < min_large);

  if (is_small) {
    for (int col = 0; col < 3; ++col) {
      ebox.h[0 + col] = box.cpu_h[0 + col] * ebox.num_cells[col];
      ebox.h[3 + col] = box.cpu_h[3 + col] * ebox.num_cells[col];
      ebox.h[6 + col] = box.cpu_h[6 + col] * ebox.num_cells[col];
    }
    ebox.h[9] = ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7];
    ebox.h[10] = ebox.h[2] * ebox.h[7] - ebox.h[1] * ebox.h[8];
    ebox.h[11] = ebox.h[1] * ebox.h[5] - ebox.h[2] * ebox.h[4];
    ebox.h[12] = ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8];
    ebox.h[13] = ebox.h[0] * ebox.h[8] - ebox.h[2] * ebox.h[6];
    ebox.h[14] = ebox.h[2] * ebox.h[3] - ebox.h[0] * ebox.h[5];
    ebox.h[15] = ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6];
    ebox.h[16] = ebox.h[1] * ebox.h[6] - ebox.h[0] * ebox.h[7];
    ebox.h[17] = ebox.h[0] * ebox.h[4] - ebox.h[1] * ebox.h[3];

    const double det = ebox.h[0] * ebox.h[9] + ebox.h[1] * ebox.h[12] + ebox.h[2] * ebox.h[15];
    for (int n = 9; n < 18; ++n)
      ebox.h[n] /= det;
  }
  return is_small;
}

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

template <typename real>
static __device__ __forceinline__ void apply_mic_small_box(
  const Box& box,
  const ExpandedBox& ebox,
  const int ia,
  const int ib,
  const int ic,
  const double dx_raw,
  const double dy_raw,
  const double dz_raw,
  real& x12,
  real& y12,
  real& z12)
{
  const double dx = dx_raw + box.cpu_h[0] * ia + box.cpu_h[1] * ib + box.cpu_h[2] * ic;
  const double dy = dy_raw + box.cpu_h[3] * ia + box.cpu_h[4] * ib + box.cpu_h[5] * ic;
  const double dz = dz_raw + box.cpu_h[6] * ia + box.cpu_h[7] * ib + box.cpu_h[8] * ic;
  double sx = ebox.h[9] * dx + ebox.h[10] * dy + ebox.h[11] * dz;
  double sy = ebox.h[12] * dx + ebox.h[13] * dy + ebox.h[14] * dz;
  double sz = ebox.h[15] * dx + ebox.h[16] * dy + ebox.h[17] * dz;
  if (box.pbc_x == 1)
    sx -= nearbyint(sx);
  if (box.pbc_y == 1)
    sy -= nearbyint(sy);
  if (box.pbc_z == 1)
    sz -= nearbyint(sz);
  x12 = static_cast<real>(ebox.h[0] * sx + ebox.h[1] * sy + ebox.h[2] * sz);
  y12 = static_cast<real>(ebox.h[3] * sx + ebox.h[4] * sy + ebox.h[5] * sz);
  z12 = static_cast<real>(ebox.h[6] * sx + ebox.h[7] * sy + ebox.h[8] * sz);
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
