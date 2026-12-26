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
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include <vector>

namespace mlip
{

// Convert GPUMD column-major box.cpu_h to standard row-major 3x3 cell [a; b; c].
// Works for both T = float (FP32) and T = double (FP64).
template <typename T>
inline void pack_box(const Box& box, T cell[9])
{
  cell[0] = static_cast<T>(box.cpu_h[0]);
  cell[1] = static_cast<T>(box.cpu_h[3]);
  cell[2] = static_cast<T>(box.cpu_h[6]);
  cell[3] = static_cast<T>(box.cpu_h[1]);
  cell[4] = static_cast<T>(box.cpu_h[4]);
  cell[5] = static_cast<T>(box.cpu_h[7]);
  cell[6] = static_cast<T>(box.cpu_h[2]);
  cell[7] = static_cast<T>(box.cpu_h[5]);
  cell[8] = static_cast<T>(box.cpu_h[8]);
}

template <typename T>
__global__ void gpu_pack_positions_aos(
  const int N,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  T* __restrict__ pos_aos)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    pos_aos[3 * i + 0] = static_cast<T>(x[i]);
    pos_aos[3 * i + 1] = static_cast<T>(y[i]);
    pos_aos[3 * i + 2] = static_cast<T>(z[i]);
  }
}

// Convert GPUMD double SoA positions -> Device AoS [x0, y0, z0, ...] (FP32 or FP64).
template <typename T>
inline void pack_positions_aos(const int N, const GPU_Vector<double>& pos_soa, T* d_pos_aos)
{
  if (N <= 0) {
    return;
  }
  const int grid = (N - 1) / 128 + 1;
  gpu_pack_positions_aos<T>
    <<<grid, 128>>>(N, pos_soa.data(), pos_soa.data() + N, pos_soa.data() + 2 * N, d_pos_aos);
  GPU_CHECK_KERNEL
}

// Convert GPUMD double SoA positions -> Host AoS std::vector<T> (FP32 or FP64).
template <typename T>
inline void pack_positions_aos_host(
  const int N,
  const GPU_Vector<double>& pos_soa,
  std::vector<T>& h_pos_aos,
  GPU_Vector<T>& d_scratch)
{
  if (N <= 0) {
    h_pos_aos.clear();
    return;
  }
  if (d_scratch.size() < size_t(3) * N) {
    d_scratch.resize(3 * N);
  }
  h_pos_aos.resize(3 * N);
  pack_positions_aos<T>(N, pos_soa, d_scratch.data());
  d_scratch.copy_to_host(h_pos_aos.data(), 3 * N);
}

// All inputs are per-atom. Symmetric6 means xx yy zz xy xz yz.
enum class Virial { RowMajor, ColumnMajor, Symmetric6 };
struct Units {
  double energy = 1.0, force = 1.0, virial = 1.0;
};

// Keep one implementation for host layout tests and the device scatter kernel.
template <class T>
inline __host__ __device__ void add_atom(
  size_t i,
  size_t N,
  const T* e,
  const T* f,
  const T* v,
  double* energy,
  double* force,
  double* virial,
  Virial layout,
  Units units)
{
  energy[i] += units.energy * e[i];
  for (int d = 0; d < 3; ++d)
    force[d * N + i] += units.force * f[3 * i + d];
  const int row[] = {0, 4, 8, 1, 2, 5, 3, 6, 7};
  const int col[] = {0, 4, 8, 3, 6, 7, 1, 2, 5};
  const int sym[] = {0, 1, 2, 3, 4, 5, 3, 4, 5};
  v += i * (layout == Virial::Symmetric6 ? 6 : 9);
  for (int d = 0; d < 9; ++d) {
    const int k = layout == Virial::RowMajor      ? row[d]
                  : layout == Virial::ColumnMajor ? col[d]
                                                  : sym[d];
    virial[d * N + i] += units.virial * v[k];
  }
}

template <class T>
__global__ void scatter(
  int N,
  const T* e,
  const T* f,
  const T* v,
  double* energy,
  double* force,
  double* virial,
  Virial layout,
  Units units)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    add_atom(i, N, e, f, v, energy, force, virial, layout, units);
}

template <class T>
inline void accumulate(
  int N,
  const T* e,
  const T* f,
  const T* v,
  double* energy,
  double* force,
  double* virial,
  Virial layout,
  Units units)
{
  if (N <= 0)
    return;
  if (!e || !f || !v)
    PRINT_INPUT_ERROR("MLIP expects per-atom energy, forces and virials.");
  scatter<<<(N - 1) / 128 + 1, 128>>>(N, e, f, v, energy, force, virial, layout, units);
  GPU_CHECK_KERNEL
}
} // namespace mlip
