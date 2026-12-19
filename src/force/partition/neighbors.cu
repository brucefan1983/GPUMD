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

#include "force/neighbor.cuh"
#include "neighbors.cuh"
#include "partition.cuh"
#include <algorithm>

static __global__ void find_candidates(
  int centers,
  int direction,
  int first_bin,
  double inverse_cell_size,
  int nx,
  int ny,
  int nz,
  const Box box,
  float cutoff_squared,
  const int* __restrict__ counts,
  const int* __restrict__ prefix,
  const int* __restrict__ contents,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  size_t stride,
  int capacity,
  int* NN,
  int* NL,
  int* required)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= centers)
    return;

  const double x1 = x[i], y1 = y[i], z1 = z[i];
  int ix, iy, iz, cell;
  find_partition_cell_id(
    direction, first_bin, box, x1, y1, z1, inverse_cell_size, nx, ny, nz, ix, iy, iz, cell);
  int x_begin, x_end, y_begin, y_end, z_begin, z_end;
  get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);
  get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
  get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);

  int count = 0;
  for (int dz = z_begin; dz < z_end; ++dz) {
    const int bz = get_neighbor_cell_index(iz, dz, nz);
    for (int dy = y_begin; dy < y_end; ++dy) {
      const int by = get_neighbor_cell_index(iy, dy, ny);
      for (int dx = x_begin; dx < x_end; ++dx) {
        const int bx = get_neighbor_cell_index(ix, dx, nx);
        const int neighbor = partition_cell_index(direction, nx, ny, nz, bx, by, bz);
        const int begin = prefix[neighbor];
        const int end = begin + counts[neighbor];
        for (int k = begin; k < end; ++k) {
          const int j = contents[k];
          if (j == i)
            continue;
          float x12 = x[j] - x1;
          float y12 = y[j] - y1;
          float z12 = z[j] - z1;
          apply_mic(box, x12, y12, z12);
          if (x12 * x12 + y12 * y12 + z12 * z12 < cutoff_squared) {
            if (count < capacity) {
              NL[count * stride + i] = j;
            }
            ++count;
          }
        }
      }
    }
  }
  NN[i] = count;
  if (count > capacity)
    atomicMax(required, count);
}

void PartitionNeighbors::build_single(
  int num_atoms,
  double radius,
  Box& box,
  const GPU_Vector<double>& position,
  GPU_Exclusive_Scan& scan,
  PartitionCellList& cells)
{
  if (stride() != static_cast<size_t>(num_atoms)) {
    NN.resize(num_atoms);
    NL.resize(num_atoms);
  }
  if (required_.size() == 0)
    required_.resize(1);
  find_neighbor(
    num_atoms,
    radius,
    box,
    position,
    scan,
    cells.count,
    cells.prefix,
    cells.contents,
    NN,
    NL,
    required_.data(),
    true);
}

void PartitionNeighbors::build(
  gpuStream_t stream,
  const SlabGrid& grid,
  const PartitionLayout& layout,
  const PartitionCellList& cells,
  const Box& box,
  const GPU_Vector<double>& position,
  float cutoff_squared,
  int* required)
{
  const int centers = layout.num_centers();
  if (centers == 0)
    return;
  const size_t local_stride = position.size() / 3;
  if (required) {
    if (static_cast<size_t>(centers) > stride())
      NN.resize(Partition::grow_capacity(stride(), centers, local_stride));
    if (required_.size() == 0)
      required_.resize(1);
  }
  required_.fill_async(0, stream);
  const int* bins = grid.num_bins();
  const int capacity = check_neighbor_capacity(NL.size() / stride(), get_neighbor_sort_limit());
  find_candidates<<<(centers - 1) / 128 + 1, 128, 0, stream>>>(
    centers,
    grid.direction(),
    layout.first_bin,
    1.0 / grid.cell_size(),
    bins[0],
    bins[1],
    bins[2],
    box,
    cutoff_squared,
    cells.count.data(),
    cells.prefix.data(),
    cells.contents.data(),
    position.data(),
    position.data() + local_stride,
    position.data() + 2 * local_stride,
    stride(),
    capacity,
    NN.data(),
    NL.data(),
    required_.data());
  GPU_CHECK_KERNEL

  if (required) {
    required_.copy_to_host_async(required, stream);
  } else {
    int overflow;
    required_.copy_to_host_async(&overflow, stream);
    CHECK(gpuStreamSynchronize(stream));
    if (overflow)
      report_neighbor_error("The number of neighbors exceeds the list capacity.");
  }
}

void PartitionNeighbors::finish(
  gpuStream_t stream,
  const SlabGrid& grid,
  const PartitionLayout& layout,
  const PartitionCellList& cells,
  const Box& box,
  const GPU_Vector<double>& position,
  float cutoff_squared,
  int required)
{
  const int centers = layout.num_centers();
  const int limit = get_neighbor_sort_limit();
  int capacity = check_neighbor_capacity(NL.size() / stride(), limit);
  if (required > capacity) {
    capacity = grow_neighbor_capacity(required, limit);
    NL.resize(stride() * capacity);
    build(stream, grid, layout, cells, box, position, cutoff_squared, nullptr);
  }
  if (capacity > 0) {
    gpu_sort_neighbor_list<<<centers, std::min(1024, capacity), capacity * sizeof(int), stream>>>(
      stride(), NN.data(), NL.data());
    GPU_CHECK_KERNEL
  }
}
