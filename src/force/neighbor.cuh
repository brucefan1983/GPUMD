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
#include "force/force_domain.cuh"
#include "model/group.cuh"
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"
#include <climits>
#include <cmath>
#include <limits>

constexpr double NEIGHBOR_SKIN = 1.0;
constexpr int MAX_SHORT_SYSTEM_ATOMS = 256;

inline double get_buffered_cell_size(double radius)
{
  return 0.5 * std::nextafter(static_cast<float>(radius), std::numeric_limits<float>::infinity());
}

inline float get_buffered_cutoff_square(double radius)
{
  return std::nextafter(
    static_cast<float>(radius * radius), std::numeric_limits<float>::infinity());
}

struct BoxDeformation {
  double matrix[9];

  double displacement_limit(const Box& box, const Box& reference, double radius, double skin)
  {
    double distortion_squared = 0.0;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        double value = 0.0;
        for (int k = 0; k < 3; ++k) {
          value += (box.cpu_h[row * 3 + k] - reference.cpu_h[row * 3 + k]) *
                   reference.cpu_h[9 + k * 3 + col];
        }
        matrix[row * 3 + col] = value;
        distortion_squared += value * value;
      }
    }
    return 0.5 * (skin - radius * std::sqrt(distortion_squared));
  }

  __device__ void subtract(double x, double y, double z, double& dx, double& dy, double& dz) const
  {
    dx -= matrix[0] * x + matrix[1] * y + matrix[2] * z;
    dy -= matrix[3] * x + matrix[4] * y + matrix[5] * z;
    dz -= matrix[6] * x + matrix[7] * y + matrix[8] * z;
  }
};

int get_neighbor_sort_limit(int device = -1);
int grow_neighbor_capacity(int required, int limit);
void report_neighbor_error(const char* message);

static __device__ inline int
find_reverse_neighbor(int i, int j, int n, const int* ids, const int* counts, const int* list)
{
  const int target = ids ? ids[i] : i;
  int lo = 0, hi = counts[j] - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    const int other = list[j + static_cast<size_t>(mid) * n];
    if (other == i)
      return mid;
    if ((ids ? ids[other] : other) < target)
      lo = mid + 1;
    else
      hi = mid - 1;
  }
  return -1;
}

struct Neighbor_Error {
  enum Kind { Radial = 1, Angular, Position, Missing };
  int kind, atom, count, capacity;

  __device__ void record(Kind type, int n, int actual, int limit)
  {
    if (atomicCAS(&kind, 0, static_cast<int>(type)) == 0) {
      atom = n;
      count = actual;
      capacity = limit;
    }
  }

  __device__ void check_counts(int n, int radial, int angular, int max_radial, int max_angular)
  {
    if (radial > max_radial) {
      record(Radial, n, radial, max_radial);
    } else if (angular > max_angular) {
      record(Angular, n, angular, max_angular);
    }
  }

  void check() const
  {
    if (!kind) {
      return;
    }
    char message[200];
    if (kind == Missing) {
      snprintf(message, sizeof(message), "Missing reverse angular neighbor for atom %d.", atom);
    } else if (kind == Position) {
      snprintf(message, sizeof(message), "Non-finite position for atom %d.", atom);
    } else {
      snprintf(
        message,
        sizeof(message),
        "NEP %s neighbor count for atom %d is %d, exceeding the model limit of %d.",
        kind == Radial ? "radial" : "angular",
        atom,
        count,
        capacity);
    }
    report_neighbor_error(message);
  }
};

void find_cell_list(
  const int N,
  const size_t position_stride,
  const double rc,
  const int* num_bins,
  const Box& box,
  const double* x,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  int* status,
  gpuStream_t stream,
  int atoms_per_system = 0);

void find_cell_list(
  const int N,
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  int* status = nullptr,
  gpuStream_t stream = nullptr);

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
  bool include_cutoff = false,
  gpuStream_t stream = nullptr,
  bool allow_resize = true);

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

static __device__ int get_cell_index(double coordinate, int bins, int* status = nullptr)
{
  if (!isfinite(coordinate)) {
    if (status) {
      atomicExch(status, INT_MAX);
    }
    return 0;
  }
  if (bins == 1) {
    return 0;
  }
  double index = floor(coordinate);
  if (!(index >= -bins && index < 2.0 * bins)) {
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
  int& cell_id,
  int* status = nullptr)
{
  const double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
  const double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
  const double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
  cell_id_x = get_cell_index(sx * box.thickness_x * rc_inv, nx, status);
  cell_id_y = get_cell_index(sy * box.thickness_y * rc_inv, ny, status);
  cell_id_z = get_cell_index(sz * box.thickness_z * rc_inv, nz, status);
  cell_id = cell_id_x + nx * cell_id_y + nx * ny * cell_id_z;
}

// The rank-based sort requires unique atom indices in each neighbor list.
template <bool by_id = false>
static __global__ void
gpu_sort_neighbor_list(const int N, const int* NN, int* NL, const int* global_id = nullptr)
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
    const int atom_index = atom_index_copy[i];
    const int key = by_id ? global_id[atom_index] : atom_index;
    int count = 0;
    for (int j = 0; j < neighbor_number; ++j) {
      if (key > (by_id ? global_id[atom_index_copy[j]] : atom_index_copy[j])) {
        count++;
      }
    }
    NL[static_cast<size_t>(N) * count + bid] = atom_index;
  }
}

struct NeighborBuild {
  int* status = nullptr;
  bool retry = false;
  int rows = 0;
  int capacity = 0;
  int sort_limit = 0;
  gpuStream_t stream = nullptr;
  const int* global_id = nullptr;
};

class Neighbor
{
public:
  GPU_Vector<int> NN, NL; // global neighbor list
  void initialize(const double rc, const int num_atoms, const int num_neighbors);
  void invalidate() { valid_ = false; }
  void build(
    int num_local,
    int num_centers,
    double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    int* required_capacity,
    gpuStream_t stream,
    const int* global_id,
    NeighborBuild* pending = nullptr);
  void find_neighbor_global(
    const int N,
    const double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    int* required_capacity = nullptr,
    gpuStream_t stream = nullptr,
    int atoms_per_system = 0,
    Neighbor_Error* pending_error = nullptr);
  void find_local_neighbor_from_global(
    const int N,
    const double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& NN_local,
    GPU_Vector<int>& NL_local,
    gpuStream_t stream = nullptr);

private:
  GPU_Vector<int> changed_;
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_, cell_count_sum_, cell_contents_;
  GPU_Vector<double> position_at_build_;
  Box box_at_build_{};
  double cutoff_at_build_ = 0.0;
  bool valid_ = false;
  bool explicit_build_ = false;
  int num_local_ = 0;
  int num_centers_ = 0;
  int batch_atoms_ = 0;
  int check_atom_distance(
    const int N,
    const double rc,
    const Box& box,
    const double* x,
    const double* y,
    const double* z,
    gpuStream_t stream);
};

class NeighborManager
{
public:
  void initialize(const double rc, const int num_atoms, const int num_neighbors);
  void initialize_auto(const double rc, const int num_atoms);
  void build(
    int num_local,
    int num_centers,
    double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    gpuStream_t stream = nullptr,
    const int* global_id = nullptr,
    NeighborBuild* pending = nullptr);
  bool finish_build(NeighborBuild& pending);
  void update(
    const int N,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    gpuStream_t stream = nullptr,
    int atoms_per_system = 0,
    Neighbor_Error* pending_error = nullptr);
  void invalidate() { neighbor_.invalidate(); }
  const GPU_Vector<int>& get_candidate_NN() const;
  const GPU_Vector<int>& get_candidate_NL() const;
  size_t get_candidate_stride() const { return neighbor_.NN.size(); }
  void check_cutoff(const double requested_cutoff) const;

private:
  Neighbor neighbor_;
  GPU_Vector<int> required_capacity_;
  double rc_ = 0.0;
  bool initialized_ = false;
};

inline Candidate_List candidate_list(const NeighborManager& neighbors, int num_rows)
{
  const auto stride = neighbors.get_candidate_stride();
  const auto& list = neighbors.get_candidate_NL();
  return {
    num_rows,
    stride,
    neighbors.get_candidate_NN().data(),
    list.data(),
    stride ? list.size() / stride : 0};
}

void find_local_neighbor(
  const Force_Domain& domain,
  const Candidate_List& candidates,
  double rc,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL);
