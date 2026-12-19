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

#include "cell_list.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_scan.cuh"

static __device__ void find_partition_cell_id(
  const int partition_direction,
  const int first_bin,
  const Box& box,
  const double x,
  const double y,
  const double z,
  const double rc_inv,
  const int nx,
  const int ny,
  const int nz,
  int& cell_id,
  int* status = nullptr)
{
  int cell_id_x, cell_id_y, cell_id_z;
  find_partition_cell_id(
    partition_direction,
    first_bin,
    box,
    x,
    y,
    z,
    rc_inv,
    nx,
    ny,
    nz,
    cell_id_x,
    cell_id_y,
    cell_id_z,
    cell_id,
    status);
}

static __global__ void find_cell_counts(
  const int partition_direction,
  const int first_bin,
  const Box box,
  const int N,
  int* cell_count,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  int* status,
  int* images)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_partition_cell_id(
      partition_direction,
      first_bin,
      box,
      x[n1],
      y[n1],
      z[n1],
      rc_inv,
      nx,
      ny,
      nz,
      cell_id,
      status);
    atomicAdd(&cell_count[cell_id], 1);
    if (images) {
      const auto* h = box.cpu_h + 9 + partition_direction * 3;
      const double f = h[0] * x[n1] + h[1] * y[n1] + h[2] * z[n1];
      if (f < 0.0 || f >= 1.0) {
        const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
        const int bins[] = {nx, ny, nz};
        const double image =
          floor(f * thickness[partition_direction] * rc_inv / bins[partition_direction]);
        if (image < 0)
          atomicMin(images, static_cast<int>(fmax(image, -static_cast<double>(INT_MAX))));
        else
          atomicMax(images + 1, static_cast<int>(fmin(image, static_cast<double>(INT_MAX))));
      }
    }
  }
}

static __global__ void find_cell_contents(
  const int partition_direction,
  const int first_bin,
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
    find_partition_cell_id(
      partition_direction, first_bin, box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

static void __global__ set_to_zero(int size, int* data)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < size) {
    data[n] = 0;
  }
}

void PartitionCellList::reserve(size_t atom_capacity, size_t cell_capacity)
{
  if (cell_capacity > count.size()) {
    count.resize(cell_capacity);
  }
  if (cell_capacity > prefix.size()) {
    prefix.resize(cell_capacity);
  }
  if (atom_capacity > contents.size()) {
    contents.resize(atom_capacity);
  }
}

void PartitionCellList::build(
  gpuStream_t stream,
  GPU_Exclusive_Scan& scan,
  int direction,
  int first_bin,
  int num_cells,
  double cell_size,
  const int* num_bins,
  const Box& box,
  int num_atoms,
  const GPU_Vector<double>& position,
  int* status,
  int* images)
{
  if (
    num_cells <= 0 || num_atoms < 0 || position.size() % 3 != 0 ||
    position.size() / 3 < static_cast<size_t>(num_atoms)) {
    PRINT_INPUT_ERROR("Invalid cell count or position array for partitioning.");
  }
  reserve(num_atoms, num_cells);
  const int cell_blocks = (num_cells - 1) / 64 + 1;
  set_to_zero<<<cell_blocks, 64, 0, stream>>>(num_cells, count.data());
  GPU_CHECK_KERNEL

  if (num_atoms == 0) {
    set_to_zero<<<cell_blocks, 64, 0, stream>>>(num_cells, prefix.data());
    GPU_CHECK_KERNEL
    return;
  }

  const size_t stride = position.size() / 3;
  const double* x = position.data();
  const double* y = x + stride;
  const double* z = y + stride;
  const double rc_inv = 1.0 / cell_size;
  const int block_size = 256;
  const int grid_size = (num_atoms - 1) / block_size + 1;

  find_cell_counts<<<grid_size, block_size, 0, stream>>>(
    direction,
    first_bin,
    box,
    num_atoms,
    count.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv,
    status,
    images);
  GPU_CHECK_KERNEL

  scan.run(count.data(), prefix.data(), num_cells, stream);

  set_to_zero<<<cell_blocks, 64, 0, stream>>>(num_cells, count.data());
  GPU_CHECK_KERNEL

  find_cell_contents<<<grid_size, block_size, 0, stream>>>(
    direction,
    first_bin,
    box,
    num_atoms,
    count.data(),
    prefix.data(),
    contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}
