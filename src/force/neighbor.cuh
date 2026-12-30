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
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

constexpr double NEIGHBOR_SKIN = 1.0;
constexpr int MAX_PAIR_NEIGHBORS = 2048;
constexpr int MAX_EAM_NEIGHBORS = 512;
constexpr int MAX_THREE_BODY_NEIGHBORS = 64;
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

inline double neighbor_roundoff(const Box& box)
{
  const double eps = std::numeric_limits<float>::epsilon();
  if (box.is_orthogonal)
    return eps * (box.cpu_h[0] + box.cpu_h[4] + box.cpu_h[8]);
  double length = 0.0, amplification = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double edge = box.get_cell_vector_length(d);
    const double* row = box.cpu_h + 9 + 3 * d;
    length += edge;
    amplification += edge * (std::abs(row[0]) + std::abs(row[1]) + std::abs(row[2]));
  }
  return 4.0 * eps * length * amplification;
}

inline double neighbor_displacement_limit(double limit, const Box& box, const Box& reference)
{
  return limit - neighbor_roundoff(box) - neighbor_roundoff(reference);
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

void report_neighbor_error(const char* message);

static __device__ inline int
find_reverse_neighbor(int i, int j, int n, const int* counts, const int* list)
{
  if (static_cast<unsigned int>(j) >= static_cast<unsigned int>(n))
    return -1;
  int lo = 0, hi = counts[j] - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    const int other = list[j + static_cast<size_t>(mid) * n];
    if (other == i)
      return mid;
    if (other < i)
      lo = mid + 1;
    else
      hi = mid - 1;
  }
  return -1;
}

struct Neighbor_Error {
  enum Kind {
    Radial = 1,
    Angular,
    Position,
    Missing,
    QEq,
    Bonds,
    HBonds,
    MissingBond,
    TrialRadial,
    TrialAngular,
    Pair,
    Eam,
    ThreeBody,
    Mesh,
    Tersoff
  };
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

  void check() const;
};

Neighbor_Error* neighbor_error_buffer();
void check_neighbor_errors();

inline Neighbor_Error* neighbor_error_buffer(const Force_Domain& domain)
{
  return domain.pending_error ? domain.pending_error : neighbor_error_buffer();
}

inline size_t local_neighbor_slots(int rows, const Candidate_List& candidates, int limit)
{
  const size_t width = std::min(candidates.max_neighbors, static_cast<size_t>(limit));
  if (rows < 0 || !width || size_t(rows) > std::numeric_limits<size_t>::max() / width)
    report_neighbor_error("Invalid local neighbor storage size.");
  return size_t(rows) * width;
}

static __device__ inline int checked_neighbor_count(
  int atom, int count, int limit, Neighbor_Error::Kind kind, Neighbor_Error* error)
{
  if (count <= limit)
    return count;
  error->record(kind, atom, count, limit);
  return 0;
}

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
    const int atom_index = atom_index_copy[i];
    int count = 0;
    for (int j = 0; j < neighbor_number; ++j) {
      if (atom_index > atom_index_copy[j]) {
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
};

class Neighbor_Change
{
public:
  struct Flag {
    int* device;
    int* mapped;

    __device__ void set() const
    {
      if (atomicExch(device, 1) == 0)
        *mapped = 1;
    }
  };

  GPU_Vector<int> device;
  void reset_host();
  int value() const { return host_[0]; }
  Flag flag() { return {device.data(), mapped_}; }

private:
  GPU_Pinned_Vector<int> host_;
  int* mapped_ = nullptr;
};

class Neighbor
{
public:
  GPU_Vector<int> NN, NL;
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
  Neighbor_Change changed_;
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
    NeighborBuild* pending = nullptr);
  bool finish_build(NeighborBuild& pending);
  void update(
    const int N,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    gpuStream_t stream = nullptr,
    int atoms_per_system = 0,
    Neighbor_Error* pending_error = nullptr,
    double minimum_cutoff = 0.0);
  void invalidate() { neighbor_.invalidate(); }
  const GPU_Vector<int>& get_candidate_NN() const;
  const GPU_Vector<int>& get_candidate_NL() const;
  size_t get_candidate_stride() const { return neighbor_.NN.size(); }
  double cutoff() const { return rc_; }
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
  GPU_Vector<int>& NL,
  int limit = INT_MAX);
