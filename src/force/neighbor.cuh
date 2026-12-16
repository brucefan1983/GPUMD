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
#include "model/group.cuh"
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"

inline int get_neighbor_sort_limit()
{
  int device;
  gpuDeviceProp properties;
  CHECK(gpuGetDevice(&device));
  CHECK(gpuGetDeviceProperties(&properties, device));
  return properties.sharedMemPerBlock / sizeof(int);
}

inline int check_neighbor_capacity(size_t capacity, int limit)
{
  if (capacity > static_cast<size_t>(limit)) {
    PRINT_INPUT_ERROR("Neighbor sorting exceeds the shared memory limit.");
  }
  return static_cast<int>(capacity);
}

inline int grow_neighbor_capacity(int required, int limit)
{
  check_neighbor_capacity(required, limit);
  return std::min(limit, required + required / 10);
}

void find_cell_list(
  const int N,
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents);

void find_neighbor(
  const int N,
  double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  int* required_capacity = nullptr,
  bool include_cutoff = false);

void find_neighbor_ilp(
  const int N,
  double rc,
  double big_ilp_cutoff_square,
  Box& box,
  const int* group_label,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  GPU_Vector<int>& big_ilp_NN,
  GPU_Vector<int>& big_ilp_NL);

void find_neighbor_SW(
  const int N,
  double rc,
  Box& box,
  const int* group_label,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL);

static __device__ void
get_neighbor_cell_offset_range(const int pbc, const int num_bins, int& begin, int& end)
{
  if (pbc) {
    const int count = num_bins < 5 ? num_bins : 5;
    begin = -(count / 2);
    end = begin + count;
  } else {
    begin = 0;
    end = 1;
  }
}

static __device__ int get_cell_index(double coordinate, int bins)
{
  if (bins == 1) {
    return 0;
  }
  double index = floor(coordinate);
  if (!(index >= -bins && index < 2.0 * bins)) {
    if (!isfinite(index)) {
      gpuTrap();
    }
    index = fmod(index, static_cast<double>(bins));
  }
  if (index >= bins) {
    index -= bins;
  }
  const int cell = static_cast<int>(index);
  return cell < 0 ? cell + bins : cell;
}

static __device__ int get_neighbor_cell_index(int cell, int offset, int bins)
{
  if (offset > 0 && cell >= bins - offset) {
    return cell - (bins - offset);
  }
  const int index = cell + offset;
  return index < 0 ? index + bins : index;
}

static __device__ void find_cell_id(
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
  int& cell_id)
{
  const double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
  const double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
  const double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
  cell_id_x = get_cell_index(sx * box.thickness_x * rc_inv, nx);
  cell_id_y = get_cell_index(sy * box.thickness_y * rc_inv, ny);
  cell_id_z = get_cell_index(sz * box.thickness_z * rc_inv, nz);
  cell_id = cell_id_x + nx * cell_id_y + nx * ny * cell_id_z;
}

// The rank-based sort requires unique atom indices in each neighbor list.
static __global__ void gpu_sort_neighbor_list(const int N, const int* NN, int* NL)
{
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int neighbor_number = NN[bid];
  extern __shared__ int atom_index_copy[];

  for (int i = tid; i < neighbor_number; i += blockDim.x) {
    atom_index_copy[i] = NL[static_cast<size_t>(N) * i + bid];
  }
  __syncthreads();

  for (int i = tid; i < neighbor_number; i += blockDim.x) {
    int atom_index = atom_index_copy[i];
    int count = 0;
    for (int j = 0; j < neighbor_number; ++j) {
      if (atom_index > atom_index_copy[j]) {
        count++;
      }
    }
    NL[static_cast<size_t>(N) * count + bid] = atom_index;
  }
}

class Neighbor
{
public:
  GPU_Vector<int> NN, NL; // global neighbor list
  void initialize(const double rc, const int num_atoms, const int num_neighbors);
  void invalidate() { valid_ = false; }
  double get_skin() const;
  void find_neighbor_global(
    const int N,
    const double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    int* required_capacity = nullptr);
  void find_local_neighbor_from_global(
    const int N,
    const double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& NN_local,
    GPU_Vector<int>& NL_local);

private:
  double skin_ = 1.0; // skin distance
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_;      // for cell list
  GPU_Vector<int> cell_count_sum_;  // for cell list
  GPU_Vector<int> cell_contents_;   // for cell list
  GPU_Vector<double> x0_, y0_, z0_; // for checking atom distance
  Box box_at_build_{};
  double cutoff_at_build_ = 0.0;
  bool valid_ = false;
  int check_atom_distance(
    const int N,
    const double rc,
    const Box& box,
    const double* x,
    const double* y,
    const double* z);
};

class NeighborManager
{
public:
  void initialize(const double rc, const int num_atoms, const int num_neighbors);
  void initialize_auto(const double rc, const int num_atoms);
  void update(const int N, Box& box, const GPU_Vector<double>& position_per_atom);
  void invalidate() { neighbor_.invalidate(); }
  const GPU_Vector<int>& get_candidate_NN() const;
  const GPU_Vector<int>& get_candidate_NL() const;
  void find_local_neighbor(
    const int N,
    const double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& NN_local,
    GPU_Vector<int>& NL_local);
  void check_cutoff(const double requested_cutoff) const;

private:
  Neighbor neighbor_;
  GPU_Vector<int> required_capacity_;
  double rc_ = 0.0;
  bool initialized_ = false;
};
