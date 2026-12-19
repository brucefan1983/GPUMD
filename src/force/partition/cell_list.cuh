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
#include "force/neighbor.cuh"
#include "layout.cuh"
#include "utilities/gpu_vector.cuh"

class GPU_Exclusive_Scan;

struct PartitionCellList {
  GPU_Vector<int> count;
  GPU_Vector<int> prefix;
  GPU_Vector<int> contents;

  void reserve(size_t atom_capacity, size_t cell_capacity = 0);

  void build(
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
    int* status = nullptr,
    int* images = nullptr);
};

inline __device__ int
partition_cell_index(int direction, int nx, int ny, int nz, int x, int y, int z)
{
  if (direction == 0)
    return (x * nz + z) * ny + y;
  if (direction == 1)
    return (y * nz + z) * nx + x;
  return (z * ny + y) * nx + x;
}

inline __device__ void find_partition_cell_id(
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
  int& cell_id_x,
  int& cell_id_y,
  int& cell_id_z,
  int& cell_id,
  int* status = nullptr)
{
  find_cell_id(box, x, y, z, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id, status);
  if (partition_direction == 0) {
    cell_id_x = PartitionLayout::local_bin(cell_id_x, first_bin, nx);
    cell_id = partition_cell_index(0, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z);
  } else if (partition_direction == 1) {
    cell_id_y = PartitionLayout::local_bin(cell_id_y, first_bin, ny);
    cell_id = partition_cell_index(1, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z);
  } else {
    cell_id_z = PartitionLayout::local_bin(cell_id_z, first_bin, nz);
    cell_id = partition_cell_index(2, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z);
  }
}
