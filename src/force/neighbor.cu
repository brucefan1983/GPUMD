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
neighbor list.

Major contributors:
  Zheyong Fan: Initial implementation.
  Hekai Bu: Separate intralayer and interlayer neighbors.
  Yixin Deng: Fixed integer overflow in neighbor-list indexing and allocation.
  Xiaojian Sun: Compact neighbor lists and rebuild checks for deforming boxes.
------------------------------------------------------------------------------*/

#include "neighbor.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

static __device__ void find_cell_id(
  const Box& box,
  const double x,
  const double y,
  const double z,
  const double rc_inv,
  const int nx,
  const int ny,
  const int nz,
  int& cell_id)
{
  int cell_id_x, cell_id_y, cell_id_z;
  find_cell_id(box, x, y, z, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);
}

static __global__ void find_cell_counts(
  const Box box,
  const int N,
  int* cell_count,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    atomicAdd(&cell_count[cell_id], 1);
  }
}

static __global__ void find_cell_contents(
  const Box box,
  const int N,
  int* cell_count,
  const int* cell_count_sum,
  int* cell_contents,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

static __global__ void gpu_find_neighbor_ON1(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const float cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  int count = 0;
  if (n1 < N2) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          else if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          else if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          else if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              float x12 = x[n2] - x1;
              float y12 = y[n2] - y1;
              float z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const float d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (d2 < cutoff_square) {
                NL[static_cast<size_t>(N) * count++ + n1] = n2;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
  }
}

void find_cell_list(
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  const int N = position_per_atom.size() / 3;
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const int N_cells = num_bins[0] * num_bins[1] * num_bins[2];

  // number of cells is allowed to be larger than the number of atoms
  if (N_cells > cell_count.size()) {
    cell_count.resize(N_cells);
    cell_count_sum.resize(N_cells);
  }

  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));
  CHECK(gpuMemset(cell_count_sum.data(), 0, sizeof(int) * N_cells));
  CHECK(gpuMemset(cell_contents.data(), 0, sizeof(int) * N));

  find_cell_counts<<<grid_size, block_size>>>(
    box, N, cell_count.data(), x, y, z, num_bins[0], num_bins[1], num_bins[2], rc_inv);
  GPU_CHECK_KERNEL

  scan.run(cell_count.data(), cell_count_sum.data(), N_cells, nullptr);

  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));

  find_cell_contents<<<grid_size, block_size>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}

static void __global__ set_to_zero(int size, int* data)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < size) {
    data[n] = 0;
  }
}

void find_cell_list(
  gpuStream_t& stream,
  const double rc,
  const int* num_bins,
  Box& box,
  const int N,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  const int offset = position_per_atom.size() / 3;
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + offset;
  const double* z = position_per_atom.data() + offset * 2;
  const int N_cells = num_bins[0] * num_bins[1] * num_bins[2];

  // number of cells is allowed to be larger than the number of atoms
  if (N_cells > cell_count.size()) {
    cell_count.resize(N_cells);
    cell_count_sum.resize(N_cells);
  }

  set_to_zero<<<(cell_count.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count.size(), cell_count.data());
  GPU_CHECK_KERNEL

  set_to_zero<<<(cell_count_sum.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count_sum.size(), cell_count_sum.data());
  GPU_CHECK_KERNEL

  set_to_zero<<<(cell_contents.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_contents.size(), cell_contents.data());
  GPU_CHECK_KERNEL

  find_cell_counts<<<grid_size, block_size, 0, stream>>>(
    box, N, cell_count.data(), x, y, z, num_bins[0], num_bins[1], num_bins[2], rc_inv);
  GPU_CHECK_KERNEL

  scan.run(cell_count.data(), cell_count_sum.data(), N_cells, stream);

  set_to_zero<<<(cell_count.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count.size(), cell_count.data());
  GPU_CHECK_KERNEL

  find_cell_contents<<<grid_size, block_size, 0, stream>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}

void find_neighbor(
  const int N1,
  const int N2,
  double rc,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  const int N = NN.size();
  const int block_size = 256;
  const int grid_size = (N2 - N1 - 1) / block_size + 1;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents);

  gpu_find_neighbor_ON1<<<grid_size, block_size>>>(
    box,
    N,
    N1,
    N2,
    type.data(),
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc);
  GPU_CHECK_KERNEL

  const int MN = NL.size() / NN.size();
  gpu_sort_neighbor_list<<<N, std::min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

// For ILP, the neighbor could not contain atoms in the same layer
static __global__ void gpu_find_neighbor_ON1_ilp(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  int* big_ilp_NN,
  int* big_ilp_NL,
  const int* group_label,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square,
  const double big_ilp_cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  int count = 0;
  int ilp_count = 0;
  if (n1 < N2) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            // neighbors in different layers
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;

              bool different_layer = group_label[n1] != group_label[n2];
              if (different_layer && d2 < cutoff_square) {
                NL[count++ * N + n1] = n2;
              } else if (!different_layer && d2 < big_ilp_cutoff_square) {
                big_ilp_NL[ilp_count++ * N + n1] = n2;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
    big_ilp_NN[n1] = ilp_count;
  }
}

void find_neighbor_ilp(
  const int N1,
  const int N2,
  double rc,
  double big_ilp_cutoff_square,
  Box& box,
  const int* group_label,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  GPU_Vector<int>& big_ilp_NN,
  GPU_Vector<int>& big_ilp_NL)
{
  const int N = NN.size();
  const int block_size = 256;
  const int grid_size = (N2 - N1 - 1) / block_size + 1;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents);

  gpu_find_neighbor_ON1_ilp<<<grid_size, block_size>>>(
    box,
    N,
    N1,
    N2,
    type.data(),
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    big_ilp_NN.data(),
    big_ilp_NL.data(),
    group_label,
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc,
    big_ilp_cutoff_square);
  GPU_CHECK_KERNEL

  const int MN = NL.size() / NN.size();
  gpu_sort_neighbor_list<<<N, std::min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL

  const int big_ilp_MN = big_ilp_NL.size() / big_ilp_NN.size();
  gpu_sort_neighbor_list<<<N, std::min(1024, big_ilp_MN), big_ilp_MN * sizeof(int)>>>(
    N, big_ilp_NN.data(), big_ilp_NL.data());
  GPU_CHECK_KERNEL
}

static __global__ void gpu_find_neighbor_ON1_SW(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const int* group_label,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  int count = 0;
  if (n1 < N2) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (d2 < cutoff_square && group_label[n1] == group_label[n2]) {
                NL[static_cast<size_t>(N) * count++ + n1] = n2;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
  }
}

void find_neighbor_SW(
  const int N1,
  const int N2,
  double rc,
  Box& box,
  const int* group_label,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  const int N = NN.size();
  const int block_size = 256;
  const int grid_size = (N2 - N1 - 1) / block_size + 1;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents);

  gpu_find_neighbor_ON1_SW<<<grid_size, block_size>>>(
    box,
    N,
    N1,
    N2,
    type.data(),
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    group_label,
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc);
  GPU_CHECK_KERNEL

  const int MN = NL.size() / NN.size();
  gpu_sort_neighbor_list<<<N, std::min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

namespace
{

__global__ void gpu_check_atom_distance(
  const Box box,
  int N,
  double d2,
  const double* x_old,
  const double* y_old,
  const double* z_old,
  const double* x_new,
  const double* y_new,
  const double* z_new,
  int* g_sum)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int n = bid * blockDim.x + tid;
  __shared__ int s_sum[128];
  s_sum[tid] = 0;
  if (n < N) {
    float dx = x_new[n] - x_old[n];
    float dy = y_new[n] - y_old[n];
    float dz = z_new[n] - z_old[n];
    apply_mic(box, dx, dy, dz);
    if ((dx * dx + dy * dy + dz * dz) > d2) {
      s_sum[tid] = 1;
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_sum[tid] += s_sum[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(g_sum, s_sum[0]);
  }
}

__device__ int static_s2[1];

__global__ void gpu_update_xyz0(
  int N, const double* x, const double* y, const double* z, double* x0, double* y0, double* z0)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    x0[n] = x[n];
    y0[n] = y[n];
    z0[n] = z[n];
  }
}

__global__ void gpu_find_local_neighbor_from_global(
  const int N,
  const Box box,
  const float rc_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN_local,
  int* g_NL_local)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];

  int count_local = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[static_cast<size_t>(N) * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;

    if (d12_square >= rc_square) {
      continue;
    }
    g_NL_local[static_cast<size_t>(N) * count_local++ + n1] = n2;
  }

  g_NN_local[n1] = count_local;
}

struct MotionCheck {
  double affine[9];
  double tolerance_squared;
};

template <bool CheckSpecies>
__global__ void check_neighbor_motion(
  Box box,
  int atoms,
  const double* positions,
  const double* reference,
  MotionCheck check,
  int* rebuild,
  const int* species,
  const int* reference_species)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < atoms) {
    if (CheckSpecies) {
      if (species[atom] != reference_species[atom]) {
        atomicExch(rebuild, 1);
        return;
      }
    }
    const double x = reference[atom];
    const double y = reference[atom + atoms];
    const double z = reference[atom + 2 * atoms];
    const auto a = check.affine;
    double dx = positions[atom] - (a[0] * x + a[1] * y + a[2] * z);
    double dy = positions[atom + atoms] - (a[3] * x + a[4] * y + a[5] * z);
    double dz = positions[atom + 2 * atoms] - (a[6] * x + a[7] * y + a[8] * z);
    apply_mic(box, dx, dy, dz);
    if (dx * dx + dy * dy + dz * dz > check.tolerance_squared) {
      atomicExch(rebuild, 1);
    }
  }
}

double neighbor_motion_limit(const Box& current, const Box& old, MotionCheck& check)
{
  double distortion_squared = 0.0;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      double value = 0.0;
      for (int k = 0; k < 3; ++k) {
        value += current.cpu_h[row * 3 + k] * old.cpu_h[9 + k * 3 + col];
      }
      check.affine[row * 3 + col] = value;
      const double delta = value - (row == col ? 1.0 : 0.0);
      distortion_squared += delta * delta;
    }
  }
  // The Frobenius norm bounds the contraction of any periodic image vector.
  return sqrt(distortion_squared);
}

struct CellList {
  int nx, ny, nz;
  const int* count;
  const int* offset;
  const int* atoms;
};

__global__ void make_compact_neighbors(
  Box box,
  int atoms,
  const double* positions,
  CellList cells,
  double cutoff,
  double near2,
  int* near_counts,
  size_t* counts,
  const size_t* offsets,
  int* neighbors,
  int* overlap)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= atoms) {
    return;
  }
  const double x = positions[i];
  const double y = positions[i + atoms];
  const double z = positions[i + 2 * atoms];
  int cx, cy, cz, cell;
  find_cell_id(box, x, y, z, 1.0 / cutoff, cells.nx, cells.ny, cells.nz, cx, cy, cz, cell);
  const int sx = min(3, cells.nx);
  const int sy = min(3, cells.ny);
  const int sz = min(3, cells.nz);
  const int bx = -sx / 2;
  const int ex = bx + sx;
  const int by = -sy / 2;
  const int ey = by + sy;
  const int bz = -sz / 2;
  const int ez = bz + sz;
  size_t count = 0;
  int near_index = 0;
  int far_index = neighbors ? near_counts[i] : 0;
  for (int iz = bz; iz < ez; ++iz) {
    const int bin_z = (cz + iz + cells.nz) % cells.nz;
    for (int iy = by; iy < ey; ++iy) {
      const int bin_y = (cy + iy + cells.ny) % cells.ny;
      for (int ix = bx; ix < ex; ++ix) {
        const int bin_x = (cx + ix + cells.nx) % cells.nx;
        const int c = (bin_z * cells.ny + bin_y) * cells.nx + bin_x;
        const int end = cells.offset[c] + cells.count[c];
        for (int k = cells.offset[c]; k < end; ++k) {
          const int j = cells.atoms[k];
          if (i == j) {
            continue;
          }
          double dx = positions[j] - x;
          double dy = positions[j + atoms] - y;
          double dz = positions[j + 2 * atoms] - z;
          apply_mic(box, dx, dy, dz);
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < cutoff * cutoff) {
            const bool close = r2 < near2;
            if (neighbors) {
              neighbors[offsets[i] + (close ? near_index++ : far_index++)] = j;
            } else {
              near_index += close;
              if (overlap && r2 == 0.0) {
                atomicMax(overlap, 1);
              }
            }
            ++count;
          }
        }
      }
    }
  }
  if (counts) {
    counts[i] = count;
    near_counts[i] = near_index;
  }
}

} // namespace

int Neighbor::check_atom_distance(Box& box, const double* x, const double* y, const double* z)
{
  const int N = NN.size();
  double d2 = skin * skin * 0.25;
  int* gpu_s2;
  CHECK(gpuGetSymbolAddress((void**)&gpu_s2, static_s2));
  int cpu_s2[1] = {0};
  CHECK(gpuMemcpy(gpu_s2, cpu_s2, sizeof(int), gpuMemcpyHostToDevice));
  gpu_check_atom_distance<<<(N - 1) / 128 + 1, 128>>>(
    box, N, d2, x0.data(), y0.data(), z0.data(), x, y, z, gpu_s2);
  GPU_CHECK_KERNEL
  CHECK(gpuMemcpy(cpu_s2, gpu_s2, sizeof(int), gpuMemcpyDeviceToHost));
  return cpu_s2[0];
}

void Neighbor::find_neighbor_global(
  const double rc,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom)
{
  const int N = type.size();
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;

  bool is_first_time = false;

  if (x0.size() == 0) {
    is_first_time = true;
    x0.resize(N);
    y0.resize(N);
    z0.resize(N);
  }

  if (is_first_time || check_atom_distance(box, x, y, z)) {
    find_neighbor(
      0,
      N,
      rc + skin,
      box,
      type,
      position_per_atom,
      cell_scan_,
      cell_count,
      cell_count_sum,
      cell_contents,
      NN,
      NL);

    gpu_update_xyz0<<<(N - 1) / 128 + 1, 128>>>(N, x, y, z, x0.data(), y0.data(), z0.data());
    GPU_CHECK_KERNEL
  }
}

void Neighbor::find_local_neighbor_from_global(
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local)
{
  const int N = position_per_atom.size() / 3;
  gpu_find_local_neighbor_from_global<<<(N - 1) / 128 + 1, 128>>>(
    N,
    box,
    rc * rc,
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    NN.data(),
    NL.data(),
    NN_local.data(),
    NL_local.data());
  GPU_CHECK_KERNEL
}

void Neighbor::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  const double rc_plus_skin = rc + skin;
  const int MN = num_neighbors * rc_plus_skin * rc_plus_skin * rc_plus_skin / (rc * rc * rc);
  NN.resize(num_atoms);
  NL.resize(static_cast<size_t>(num_atoms) * MN);
  cell_count.resize(num_atoms);
  cell_count_sum.resize(num_atoms);
  cell_contents.resize(num_atoms);
}

double Neighbor::get_skin() const { return skin; }

int Neighbor::get_capacity() const
{
  if (NN.size() == 0) {
    return 0;
  }
  return static_cast<int>(NL.size() / NN.size());
}

NeighborManager::NeighborManager()
{
  requirement.rc = 0.0;
  requirement.skin = 0.0;
  requirement.num_atoms = 0;
  requirement.capacity = 0;
  initialized = false;
}

void NeighborManager::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  neighbor.initialize(rc, num_atoms, num_neighbors);
  requirement.rc = rc;
  requirement.skin = neighbor.get_skin();
  requirement.num_atoms = num_atoms;
  requirement.capacity = neighbor.get_capacity();
  initialized = true;
}

void NeighborManager::update(
  Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& position_per_atom)
{
  neighbor.find_neighbor_global(requirement.rc, box, type, position_per_atom);
}

bool NeighborListReference::needs_rebuild(
  const Box& box,
  const GPU_Vector<double>& position,
  double skin,
  double deformation_range,
  const GPU_Vector<int>* species)
{
  if (
    !ready || position.size() != reference_position.size() ||
    (species && species->size() != reference_species.size()) || box.pbc_x != reference_box.pbc_x ||
    box.pbc_y != reference_box.pbc_y || box.pbc_z != reference_box.pbc_z) {
    return true;
  }

  MotionCheck check{};
  const double deformation = neighbor_motion_limit(box, reference_box, check);
  // Reserve part of the skin for box deformation before allowing atomic motion.
  const double displacement = 0.5 * (skin - deformation_range * deformation);
  if (!(displacement > 0.0)) {
    return true;
  }
  check.tolerance_squared = displacement * displacement;
  rebuild.fill(0);
  const int atoms = position.size() / 3;
  constexpr int block_size = 128;
  const int blocks = (atoms - 1) / block_size + 1;
  if (species) {
    check_neighbor_motion<true><<<blocks, block_size>>>(
      box,
      atoms,
      position.data(),
      reference_position.data(),
      check,
      rebuild.data(),
      species->data(),
      reference_species.data());
  } else {
    check_neighbor_motion<false><<<blocks, block_size>>>(
      box,
      atoms,
      position.data(),
      reference_position.data(),
      check,
      rebuild.data(),
      nullptr,
      nullptr);
  }
  GPU_CHECK_KERNEL
  int result = 0;
  rebuild.copy_to_host(&result);
  return result != 0;
}

void NeighborListReference::resize(size_t position_size, size_t species_size)
{
  if (reference_position.size() != position_size) {
    reference_position.resize(position_size);
    ready = false;
  }
  if (reference_species.size() != species_size) {
    reference_species.resize(species_size);
    ready = false;
  }
  if (rebuild.size() == 0) {
    rebuild.resize(1);
  }
}

void NeighborListReference::save(
  const Box& box, const GPU_Vector<double>& position, const GPU_Vector<int>* species)
{
  resize(position.size(), species ? species->size() : 0);
  CHECK(gpuMemcpy(
    reference_position.data(),
    position.data(),
    position.size() * sizeof(double),
    gpuMemcpyDeviceToDevice));
  if (species) {
    CHECK(gpuMemcpy(
      reference_species.data(),
      species->data(),
      species->size() * sizeof(int),
      gpuMemcpyDeviceToDevice));
  }
  reference_box = box;
  ready = true;
}

void NeighborManager::initialize_compact(double cutoff, double skin, double near_cutoff)
{
  compact_radius = cutoff;
  compact_skin = skin;
  compact_near_squared = near_cutoff * near_cutoff;
  compact_reference.invalidate();
}

bool NeighborManager::update_compact(Box& box, const GPU_Vector<double>& position, int* overlap)
{
  const int atoms = position.size() / 3;
  if (atoms == 0) {
    return false;
  }
  const double list_radius = compact_radius + compact_skin;
  int bins[3];
  // Computing the bin counts also updates the current thickness of the box.
  box.get_num_bins(list_radius, bins);
  if (
    (box.pbc_x && box.thickness_x <= 2.0 * compact_radius) ||
    (box.pbc_y && box.thickness_y <= 2.0 * compact_radius) ||
    (box.pbc_z && box.thickness_z <= 2.0 * compact_radius)) {
    PRINT_INPUT_ERROR(
      "Compact neighbor lists require periodic box thickness greater than twice the cutoff.");
  }
  if (!compact_reference.needs_rebuild(box, position, compact_skin, list_radius)) {
    return false;
  }
  auto& list = compact_list;
  if (list.near_counts.size() != static_cast<size_t>(atoms)) {
    list.near_counts.resize(atoms);
    list.offsets.resize(atoms + 1);
    compact_counts.resize(atoms + 1);
    compact_cell_atoms.resize(atoms);
  }
  for (int& count : bins) {
    count = std::max(1, count);
  }
  find_cell_list(
    list_radius,
    bins,
    box,
    position,
    compact_cell_scan,
    compact_cell_count,
    compact_cell_offset,
    compact_cell_atoms);
  const CellList cells{
    bins[0],
    bins[1],
    bins[2],
    compact_cell_count.data(),
    compact_cell_offset.data(),
    compact_cell_atoms.data()};
  CHECK(gpuMemset(compact_counts.data() + atoms, 0, sizeof(size_t)));
  constexpr int block_size = 128;
  const int blocks = (atoms - 1) / block_size + 1;
  make_compact_neighbors<<<blocks, block_size>>>(
    box,
    atoms,
    position.data(),
    cells,
    list_radius,
    compact_near_squared,
    list.near_counts.data(),
    compact_counts.data(),
    nullptr,
    nullptr,
    overlap);
  GPU_CHECK_KERNEL
  // Accumulate in size_t so the total can be checked before converting to bond indices.
  thrust::exclusive_scan(
    thrust::device, compact_counts.data(), compact_counts.data() + atoms + 1, list.offsets.data());
  list.offsets.copy_to_host(&list.entries, 1, atoms);
  if (list.entries > static_cast<size_t>(std::numeric_limits<int>::max())) {
    PRINT_INPUT_ERROR("Compact neighbor list exceeds the supported bond index range.");
  }
  if (list.entries > list.atoms.size()) {
    list.atoms.resize(list.entries + list.entries / 8);
  }
  if (list.entries) {
    make_compact_neighbors<<<blocks, block_size>>>(
      box,
      atoms,
      position.data(),
      cells,
      list_radius,
      compact_near_squared,
      list.near_counts.data(),
      nullptr,
      list.offsets.data(),
      list.atoms.data(),
      nullptr);
    GPU_CHECK_KERNEL
  }
  compact_reference.save(box, position);
  return true;
}

const GPU_Vector<int>& NeighborManager::get_candidate_NN() const { return neighbor.NN; }

const GPU_Vector<int>& NeighborManager::get_candidate_NL() const { return neighbor.NL; }

void NeighborManager::set_candidate_capacity(const int capacity)
{
  neighbor.NL.resize(static_cast<size_t>(requirement.num_atoms) * capacity);
  requirement.capacity = capacity;
}

void NeighborManager::find_local_neighbor(
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local)
{
  check_cutoff(rc);
  neighbor.find_local_neighbor_from_global(rc, box, position_per_atom, NN_local, NL_local);
}

double NeighborManager::get_supported_cutoff() const { return requirement.rc; }

void NeighborManager::check_cutoff(const double requested_cutoff) const
{
  if (!initialized) {
    PRINT_INPUT_ERROR("Neighbor manager has not been initialized.");
  }
  if (requested_cutoff > requirement.rc) {
    PRINT_INPUT_ERROR("Requested neighbor cutoff exceeds the supported candidate cutoff.");
  }
}
