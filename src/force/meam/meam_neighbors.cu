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
Major contributors:
  Xiaojian Sun: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "meam_neighbors.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <vector>

namespace
{

constexpr int block_size = 128;

struct MotionCheck {
  double affine[9];
  double tolerance_squared;
};

template <bool CheckSpecies>
__global__ void check_reference_motion(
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

double box_deformation(const Box& current, const Box& old, MotionCheck& check)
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

void check_periodic_box(Box& box, double screening_radius, double shared_skin)
{
  const double volume = box.get_volume();
  box.thickness_x = volume / box.get_area(0);
  box.thickness_y = volume / box.get_area(1);
  box.thickness_z = volume / box.get_area(2);
  const double minimum = 2.5 * (screening_radius + shared_skin);
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
  for (int axis = 0; axis < 3; ++axis) {
    if (periodic[axis] && (!(thickness[axis] > minimum) || !std::isfinite(thickness[axis]))) {
      char message[256];
      snprintf(
        message,
        sizeof(message),
        "MEAM periodic %c thickness %.9g angstrom must exceed %.9g angstrom "
        "(2.5 times the sum of the screening radius and shared skin).",
        "xyz"[axis],
        thickness[axis],
        minimum);
      PRINT_INPUT_ERROR(message);
    }
  }
}

__global__ void count_atoms_per_cell(
  Box box,
  int number_of_atoms,
  const double* position,
  int nx,
  int ny,
  int nz,
  double inverse_cell_width,
  int* cell_counts)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_atoms) {
    int cx, cy, cz, cell_id;
    find_cell_id(
      box,
      position[i],
      position[i + number_of_atoms],
      position[i + 2 * number_of_atoms],
      inverse_cell_width,
      nx,
      ny,
      nz,
      cx,
      cy,
      cz,
      cell_id);
    atomicAdd(&cell_counts[cell_id], 1);
  }
}

__global__ void bound_candidate_capacity(
  Box box, int nx, int ny, int nz, const int* cell_counts, int* max_candidates)
{
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= nx * ny * nz || cell_counts[cell] == 0) {
    return;
  }
  const int cx = cell % nx;
  const int cy = (cell / nx) % ny;
  const int cz = cell / (nx * ny);
  int x_begin, x_end, y_begin, y_end, z_begin, z_end;
  get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);
  get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
  get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
  int count = 0;
  for (int iz = z_begin; iz < z_end; ++iz) {
    const int z = (cz + iz + nz) % nz;
    for (int iy = y_begin; iy < y_end; ++iy) {
      const int y = (cy + iy + ny) % ny;
      for (int ix = x_begin; ix < x_end; ++ix) {
        const int x = (cx + ix + nx) % nx;
        count += cell_counts[(z * ny + y) * nx + x];
      }
    }
  }
  atomicMax(max_candidates, count - 1); // Exclude the atom itself.
}

__global__ void count_candidate_capacity(
  Box box,
  int number_of_atoms,
  const double* position,
  int nx,
  int ny,
  int nz,
  double inverse_cell_width,
  float cutoff_squared,
  const int* cell_counts,
  const int* cell_offsets,
  const int* cell_atoms,
  int sort_limit,
  int* max_candidates)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= number_of_atoms) {
    return;
  }
  const double* x = position;
  const double* y = position + number_of_atoms;
  const double* z = position + 2 * number_of_atoms;
  const double xi = x[i];
  const double yi = y[i];
  const double zi = z[i];
  int cx, cy, cz, cell_id;
  find_cell_id(box, xi, yi, zi, inverse_cell_width, nx, ny, nz, cx, cy, cz, cell_id);
  int x_begin, x_end, y_begin, y_end, z_begin, z_end;
  get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);
  get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
  get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
  int count = 0;
  for (int iz = z_begin; iz < z_end; ++iz) {
    const int cell_z = (cz + iz + nz) % nz;
    for (int iy = y_begin; iy < y_end; ++iy) {
      const int cell_y = (cy + iy + ny) % ny;
      for (int ix = x_begin; ix < x_end; ++ix) {
        const int cell_x = (cx + ix + nx) % nx;
        const int cell = (cell_z * ny + cell_y) * nx + cell_x;
        const int end = cell_offsets[cell] + cell_counts[cell];
        for (int entry = cell_offsets[cell]; entry < end; ++entry) {
          const int j = cell_atoms[entry];
          if (j == i) {
            continue;
          }
          // Match the shared search's single-precision distance test.
          float dx = x[j] - xi;
          float dy = y[j] - yi;
          float dz = z[j] - zi;
          apply_mic(box, dx, dy, dz);
          const float r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < cutoff_squared && ++count > sort_limit) {
            atomicMax(max_candidates, count);
            return;
          }
        }
      }
    }
  }
  atomicMax(max_candidates, count);
}

__global__ void reverse_neighbors(
  int atoms, const size_t* offset, const int* neighbors, size_t* reverse, int* error)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < atoms) {
    for (size_t e = offset[i]; e < offset[i + 1]; ++e) {
      const int j = neighbors[e];
      size_t r = offset[j];
      while (r < offset[j + 1] && neighbors[r] != i) {
        ++r;
      }
      if (r == offset[j + 1]) {
        atomicMax(error, 2);
      } else {
        reverse[e] = r;
      }
    }
  }
}

__global__ void pack_candidate_neighbors(
  Box box,
  int number_of_atoms,
  const double* positions,
  const int* candidate_counts,
  const int* candidate_atoms,
  double cutoff_squared,
  double near_squared,
  int* near_counts,
  size_t* counts,
  const size_t* offsets,
  int* atoms,
  int* overlap)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= number_of_atoms) {
    return;
  }
  int near_index = 0;
  int far_index = atoms ? near_counts[i] : 0;
  size_t count = 0;
  for (int k = 0; k < candidate_counts[i]; ++k) {
    const int j = candidate_atoms[static_cast<size_t>(k) * number_of_atoms + i];
    double dx = positions[j] - positions[i];
    double dy = positions[j + number_of_atoms] - positions[i + number_of_atoms];
    double dz = positions[j + 2 * number_of_atoms] - positions[i + 2 * number_of_atoms];
    apply_mic(box, dx, dy, dz);
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < cutoff_squared) {
      const bool close = r2 < near_squared;
      if (atoms) {
        atoms[offsets[i] + (close ? near_index++ : far_index++)] = j;
      } else {
        near_index += close;
        if (r2 == 0.0) {
          atomicMax(overlap, 1);
        }
      }
      ++count;
    }
  }
  if (counts) {
    counts[i] = count;
    near_counts[i] = near_index;
  }
}

// Bound the open-axis projection of every pair the shared float MIC can accept.
std::array<double, 3>
open_bin_widths(const Box& box, const std::array<double, 3>& extent, double radius)
{
  constexpr double roundoff = 32.0 * std::numeric_limits<float>::epsilon();
  const double padded_radius = radius * (1.0 + roundoff) + roundoff;
  std::array<double, 3> widths;
  if (box.is_orthogonal) {
    for (int axis = 0; axis < 3; ++axis) {
      widths[axis] = 2.0 * (padded_radius + roundoff * (extent[axis] + 1.0));
    }
    return widths;
  }

  // Use the float inverse and forward matrices that apply_mic() actually uses.
  // Periodic fractional components are wrapped; the open components are unchanged.
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  double projection_span[3]{};
  double fractional_limit[3];
  for (int axis = 0; axis < 3; ++axis) {
    for (int col = 0; col < 3; ++col) {
      projection_span[axis] += fabs(box.float_h[9 + 3 * axis + col]) * extent[col];
    }
    fractional_limit[axis] =
      periodic[axis] ? 1.0 : projection_span[axis] * (1.0 + roundoff) + roundoff;
  }

  double forward_error[3];
  for (int row = 0; row < 3; ++row) {
    double magnitude = 1.0;
    for (int col = 0; col < 3; ++col) {
      magnitude += fabs(box.float_h[3 * row + col]) * fractional_limit[col];
    }
    forward_error[row] = roundoff * magnitude;
  }

  for (int axis = 0; axis < 3; ++axis) {
    const float* inverse = box.float_h + 9 + 3 * axis;
    double error = roundoff * (projection_span[axis] + 1.0);
    double inverse_norm_squared = 0.0;
    for (int col = 0; col < 3; ++col) {
      const double component = inverse[col];
      inverse_norm_squared += component * component;
      error += fabs(component) * forward_error[col];
      // The two float matrices are not exact inverses. Bound their residual.
      double residual = -(axis == col ? 1.0 : 0.0);
      for (int row = 0; row < 3; ++row) {
        residual += static_cast<double>(inverse[row]) * box.float_h[3 * row + col];
      }
      error += fabs(residual) * fractional_limit[col];
    }
    // Twice the projected reach keeps floor() decisions away from the stencil limit.
    widths[axis] = 2.0 * (sqrt(inverse_norm_squared) * padded_radius + error);
  }
  return widths;
}

int sparse_capacity_bound(
  const size_t n,
  const Box& box,
  const GPU_Vector<double>& position,
  double radius,
  int coarse_capacity)
{
  // This fallback only counts cell occupancies. NeighborManager still finds the candidates.
  std::vector<double> xyz(position.size());
  CHECK(gpuMemcpy(
    xyz.data(), position.data(), position.size() * sizeof(double), gpuMemcpyDeviceToHost));

  std::array<double, 3> origin, extent;
  for (int axis = 0; axis < 3; ++axis) {
    const auto begin = xyz.begin() + axis * n;
    const auto limits = std::minmax_element(begin, begin + n);
    origin[axis] = *limits.first;
    extent[axis] = *limits.second - *limits.first;
  }
  const auto widths = open_bin_widths(box, extent, radius);
  const int open[] = {!box.pbc_x, !box.pbc_y, !box.pbc_z};

  std::map<std::array<int, 3>, int> occupancy;
  for (size_t i = 0; i < n; ++i) {
    const double dx = xyz[i] - origin[0];
    const double dy = xyz[i + n] - origin[1];
    const double dz = xyz[i + 2 * n] - origin[2];
    const double cartesian[] = {dx, dy, dz};
    std::array<int, 3> cell{};
    for (int axis = 0; axis < 3; ++axis) {
      if (open[axis]) {
        const float* inverse = box.float_h + 9 + 3 * axis;
        const double projection =
          box.is_orthogonal ? cartesian[axis] : inverse[0] * dx + inverse[1] * dy + inverse[2] * dz;
        const double index = floor(projection / widths[axis]);
        if (
          !(widths[axis] > 0.0) || !std::isfinite(widths[axis]) ||
          !(fabs(index) < std::numeric_limits<int>::max() - 1)) {
          return coarse_capacity;
        }
        cell[axis] = static_cast<int>(index);
      }
    }
    ++occupancy[cell];
  }

  int capacity = 1;
  for (const auto& entry : occupancy) {
    const auto& cell = entry.first;
    int count = 0;
    for (int z = -open[2]; z <= open[2]; ++z) {
      for (int y = -open[1]; y <= open[1]; ++y) {
        for (int x = -open[0]; x <= open[0]; ++x) {
          const auto found = occupancy.find({cell[0] + x, cell[1] + y, cell[2] + z});
          if (found != occupancy.end()) {
            count += found->second;
          }
        }
      }
    }
    capacity = std::max(capacity, count - 1);
  }
  return std::min(capacity, coarse_capacity);
}

} // namespace

constexpr double MeamNeighborList::compact_skin;

bool MeamNeighborReference::expired(
  const int atoms,
  const Box& box,
  const GPU_Vector<double>& position,
  double skin,
  double deformation_range,
  const GPU_Vector<int>* species)
{
  if (
    !ready_ || position.size() != reference_position_.size() ||
    (species && species->size() != reference_species_.size()) ||
    box.pbc_x != reference_box_.pbc_x || box.pbc_y != reference_box_.pbc_y ||
    box.pbc_z != reference_box_.pbc_z) {
    return true;
  }

  MotionCheck check{};
  const double deformation = box_deformation(box, reference_box_, check);
  // Reserve part of the skin for box deformation before allowing atomic motion.
  const double displacement = 0.5 * (skin - deformation_range * deformation);
  if (!(displacement > 0.0)) {
    return true;
  }
  check.tolerance_squared = displacement * displacement;
  rebuild_.fill(0);
  const int blocks = (atoms - 1) / block_size + 1;
  if (species) {
    check_reference_motion<true><<<blocks, block_size>>>(
      box,
      atoms,
      position.data(),
      reference_position_.data(),
      check,
      rebuild_.data(),
      species->data(),
      reference_species_.data());
  } else {
    check_reference_motion<false><<<blocks, block_size>>>(
      box,
      atoms,
      position.data(),
      reference_position_.data(),
      check,
      rebuild_.data(),
      nullptr,
      nullptr);
  }
  GPU_CHECK_KERNEL
  int result = 0;
  rebuild_.copy_to_host(&result);
  return result != 0;
}

void MeamNeighborReference::resize(size_t positions, size_t species)
{
  if (reference_position_.size() != positions) {
    reference_position_.resize(positions);
    ready_ = false;
  }
  if (reference_species_.size() != species) {
    reference_species_.resize(species);
    ready_ = false;
  }
  if (rebuild_.size() == 0) {
    rebuild_.resize(1);
  }
}

void MeamNeighborReference::save(
  const Box& box, const GPU_Vector<double>& position, const GPU_Vector<int>* species)
{
  resize(position.size(), species ? species->size() : 0);
  CHECK(gpuMemcpy(
    reference_position_.data(),
    position.data(),
    position.size() * sizeof(double),
    gpuMemcpyDeviceToDevice));
  if (species) {
    CHECK(gpuMemcpy(
      reference_species_.data(),
      species->data(),
      species->size() * sizeof(int),
      gpuMemcpyDeviceToDevice));
  }
  reference_box_ = box;
  ready_ = true;
}

int MeamNeighborList::get_candidate_capacity(
  const int n, Box& box, const GPU_Vector<double>& position, double shared_radius)
{
  // The shared search writes before returning its counts. Reserve space for every
  // atom in its cell stencil, including candidates the distance test may discard.
  double cell_width;
  float exclusive_cutoff_square;
  get_buffered_neighbor_bounds(shared_radius, cell_width, exclusive_cutoff_square);
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
  int bins[3];
  int cells = 1;
  for (int axis = 0; axis < 3; ++axis) {
    const double count = periodic[axis] ? floor(thickness[axis] / cell_width) : 1.0;
    if (count > std::numeric_limits<int>::max() / cells) {
      PRINT_INPUT_ERROR("MEAM shared neighbor cell grid exceeds the supported size.");
    }
    bins[axis] = static_cast<int>(count);
    cells *= bins[axis];
  }
  const int blocks = (n - 1) / block_size + 1;
  if (static_cast<size_t>(cells) > cell_counts_.size()) {
    cell_counts_.resize(cells);
  }
  CHECK(gpuMemset(cell_counts_.data(), 0, sizeof(int) * cells));
  count_atoms_per_cell<<<blocks, block_size>>>(
    box, n, position.data(), bins[0], bins[1], bins[2], 1.0 / cell_width, cell_counts_.data());
  GPU_CHECK_KERNEL
  max_candidates_.fill(1);
  bound_candidate_capacity<<<(cells - 1) / block_size + 1, block_size>>>(
    box, bins[0], bins[1], bins[2], cell_counts_.data(), max_candidates_.data());
  GPU_CHECK_KERNEL
  int capacity = 0;
  max_candidates_.copy_to_host(&capacity);
  int device;
  gpuDeviceProp properties;
  CHECK(gpuGetDevice(&device));
  CHECK(gpuGetDeviceProperties(&properties, device));
  const int sort_limit = properties.sharedMemPerBlock / sizeof(int);
  if (capacity > sort_limit && !(box.pbc_x && box.pbc_y && box.pbc_z)) {
    capacity = sparse_capacity_bound(n, box, position, shared_radius, capacity);
  }
  if (capacity > sort_limit) {
    // The shared builder grows its offset buffer only when its count buffer grows.
    if (static_cast<size_t>(cells) > cell_offsets_.size()) {
      cell_offsets_.resize(cells);
    }
    if (static_cast<size_t>(n) > cell_atoms_.size()) {
      cell_atoms_.resize(n);
    }
    find_cell_list(
      n, cell_width, bins, box, position, cell_scan_, cell_counts_, cell_offsets_, cell_atoms_);
    max_candidates_.fill(1);
    count_candidate_capacity<<<blocks, block_size>>>(
      box,
      n,
      position.data(),
      bins[0],
      bins[1],
      bins[2],
      1.0 / cell_width,
      exclusive_cutoff_square,
      cell_counts_.data(),
      cell_offsets_.data(),
      cell_atoms_.data(),
      sort_limit,
      max_candidates_.data());
    GPU_CHECK_KERNEL
    max_candidates_.copy_to_host(&capacity);
    if (capacity > sort_limit) {
      char message[160];
      snprintf(
        message,
        sizeof(message),
        "MEAM shared neighbor search found at least %d candidates for one atom. "
        "This GPU can sort at most %d per atom.",
        capacity,
        sort_limit);
      PRINT_INPUT_ERROR(message);
    }
  }
  return capacity;
}

bool MeamNeighborList::update(
  const int n,
  Box& box,
  const GPU_Vector<double>& position,
  double screening_radius,
  double near_radius)
{
  static const double shared_skin = Neighbor{}.get_skin();
  check_periodic_box(box, screening_radius, shared_skin);
  const double radius = screening_radius + compact_skin;
  if (!reference_.expired(n, box, position, compact_skin, radius)) {
    return false;
  }

  if (near_counts_.size() != static_cast<size_t>(n)) {
    near_counts_.resize(n);
    counts_.resize(n + 1);
    offsets_.resize(n + 1);
  }
  if (max_candidates_.size() == 0) {
    max_candidates_.resize(1);
    error_.resize(1);
  }
  error_.fill(0);
  const int capacity = get_candidate_capacity(n, box, position, screening_radius + shared_skin);
  // A fresh manager searches the current box. The MEAM reference controls only
  // reuse of the compact copy and accounts for both motion and box deformation.
  // Reserve candidate slots using the checked capacity before the first search.
  NeighborManager manager;
  manager.initialize(screening_radius, n, 0);
  manager.set_candidate_capacity(capacity);
  manager.update(n, box, position);

  const int blocks = (n - 1) / block_size + 1;
  const double cutoff_squared = radius * radius;
  const double near_squared = near_radius * near_radius;
  const auto* nn = manager.get_candidate_NN().data();
  const auto* nl = manager.get_candidate_NL().data();
  CHECK(gpuMemset(counts_.data() + n, 0, sizeof(size_t)));
  pack_candidate_neighbors<<<blocks, block_size>>>(
    box,
    n,
    position.data(),
    nn,
    nl,
    cutoff_squared,
    near_squared,
    near_counts_.data(),
    counts_.data(),
    nullptr,
    nullptr,
    error_.data());
  GPU_CHECK_KERNEL
  // Keep the prefix sum wide until the total has been checked.
  thrust::exclusive_scan(thrust::device, counts_.data(), counts_.data() + n + 1, offsets_.data());
  offsets_.copy_to_host(&entries_, 1, n);
  if (entries_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
    PRINT_INPUT_ERROR("MEAM compact neighbor list exceeds the supported bond index range.");
  }
  if (entries_ > atoms_.size()) {
    const size_t capacity = entries_ + entries_ / 8;
    atoms_.resize(capacity);
    reverse_.resize(capacity);
  }
  if (entries_) {
    pack_candidate_neighbors<<<blocks, block_size>>>(
      box,
      n,
      position.data(),
      nn,
      nl,
      cutoff_squared,
      near_squared,
      near_counts_.data(),
      nullptr,
      offsets_.data(),
      atoms_.data(),
      nullptr);
    GPU_CHECK_KERNEL
    reverse_neighbors<<<blocks, block_size>>>(
      n, offsets_.data(), atoms_.data(), reverse_.data(), error_.data());
    GPU_CHECK_KERNEL
  }
  int neighbor_error = 0;
  error_.copy_to_host(&neighbor_error);
  if (neighbor_error == 2) {
    PRINT_INPUT_ERROR("MEAM neighbor list is missing a reverse bond.");
  }
  if (neighbor_error != 0) {
    PRINT_INPUT_ERROR("MEAM encountered overlapping atoms.");
  }
  reference_.save(box, position);
  return true;
}
