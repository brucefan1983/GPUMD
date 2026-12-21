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

#include "force/classical.cuh"
#include "meam_neighbors.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <cstdio>
#include <limits>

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
    const size_t stride = atoms;
    const double x = reference[atom];
    const double y = reference[atom + stride];
    const double z = reference[atom + 2 * stride];
    const auto a = check.affine;
    double dx = positions[atom] - (a[0] * x + a[1] * y + a[2] * z);
    double dy = positions[atom + stride] - (a[3] * x + a[4] * y + a[5] * z);
    double dz = positions[atom + 2 * stride] - (a[6] * x + a[7] * y + a[8] * z);
    apply_mic(box, dx, dy, dz);
    if (!(dx * dx + dy * dy + dz * dz < check.tolerance_squared)) {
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

void check_periodic_box(Box& box, double screening_radius)
{
  const double volume = box.get_volume();
  box.thickness_x = volume / box.get_area(0);
  box.thickness_y = volume / box.get_area(1);
  box.thickness_z = volume / box.get_area(2);
  const double minimum = 2.5 * (screening_radius + NEIGHBOR_SKIN);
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
  size_t candidate_stride,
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
  const size_t stride = number_of_atoms;
  for (int k = 0; k < candidate_counts[i]; ++k) {
    const int j = candidate_atoms[k * candidate_stride + i];
    double dx = positions[j] - positions[i];
    double dy = positions[j + stride] - positions[i + stride];
    double dz = positions[j + 2 * stride] - positions[i + 2 * stride];
    apply_mic(box, dx, dy, dz);
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= cutoff_squared) {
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

} // namespace

constexpr double MeamNeighborList::compact_skin;

bool MeamNeighborReference::expired(
  const int atoms,
  const Box& box,
  const GPU_Vector<double>& position,
  double skin,
  double deformation_range,
  gpuStream_t stream,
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
  rebuild_.fill_async(0, stream);
  const int blocks = (atoms - 1) / block_size + 1;
  if (species) {
    check_reference_motion<true><<<blocks, block_size, 0, stream>>>(
      box,
      atoms,
      position.data(),
      reference_position_.data(),
      check,
      rebuild_.data(),
      species->data(),
      reference_species_.data());
  } else {
    check_reference_motion<false><<<blocks, block_size, 0, stream>>>(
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
  rebuild_.copy_to_host_async(&result, stream);
  CHECK(gpuStreamSynchronize(stream));
  return result != 0;
}

void MeamNeighborReference::resize(size_t positions, size_t species)
{
  if (reference_position_.size() != positions) {
    reference_position_.resize_reuse(positions);
    ready_ = false;
  }
  if (reference_species_.size() != species) {
    reference_species_.resize_reuse(species);
    ready_ = false;
  }
  if (rebuild_.size() == 0) {
    rebuild_.resize(1);
  }
}

void MeamNeighborReference::save(
  const Box& box,
  const GPU_Vector<double>& position,
  gpuStream_t stream,
  const GPU_Vector<int>* species)
{
  resize(position.size(), species ? species->size() : 0);
  reference_position_.copy_from_device_async(position.data(), stream);
  if (species) {
    reference_species_.copy_from_device_async(species->data(), stream);
  }
  reference_box_ = box;
  ready_ = true;
}

bool MeamNeighborList::update(
  const Classical_Domain& domain, double screening_radius, double near_radius)
{
  const int n = domain.stride;
  auto& box = domain.box;
  const auto& position = domain.position;
  const auto stream = domain.stream;
  check_periodic_box(box, screening_radius);
  const double radius = screening_radius + compact_skin;
  if (!domain.rebuilt && !reference_.expired(n, box, position, compact_skin, radius, stream)) {
    return false;
  }

  NeighborManager local;
  auto& manager = domain.global_id ? domain.neighbors : local;
  if (!domain.global_id) {
    manager.initialize_auto(screening_radius, n);
    manager.update(n, box, position, stream);
  }
  const auto& nn = manager.get_candidate_NN();
  build_compact(
    n,
    box,
    position.data(),
    nn.data(),
    manager.get_candidate_NL().data(),
    manager.get_candidate_stride(),
    radius,
    near_radius,
    stream);
  reference_.save(box, position, stream);
  return true;
}

void MeamNeighborList::build_compact(
  int n,
  const Box& box,
  const double* position,
  const int* nn,
  const int* nl,
  size_t candidate_stride,
  double radius,
  double near_radius,
  gpuStream_t stream)
{
  if (near_counts_.size() != static_cast<size_t>(n)) {
    near_counts_.resize_reuse(n);
    counts_.resize_reuse(static_cast<size_t>(n) + 1);
    offsets_.resize_reuse(static_cast<size_t>(n) + 1);
  }
  if (error_.size() == 0) {
    error_.resize(1);
  }
  error_.fill_async(0, stream);
  const int blocks = (n - 1) / block_size + 1;
  const double cutoff_squared = radius * radius;
  const double near_squared = near_radius * near_radius;
  CHECK(gpuMemsetAsync(counts_.data() + n, 0, sizeof(size_t), stream));
  pack_candidate_neighbors<<<blocks, block_size, 0, stream>>>(
    box,
    n,
    position,
    nn,
    nl,
    candidate_stride,
    cutoff_squared,
    near_squared,
    near_counts_.data(),
    counts_.data(),
    nullptr,
    nullptr,
    error_.data());
  GPU_CHECK_KERNEL
  // Keep the prefix sum wide until the total has been checked.
  scan_.run(counts_.data(), offsets_.data(), n + 1, stream);
  CHECK(
    gpuMemcpyAsync(&entries_, offsets_.data() + n, sizeof(size_t), gpuMemcpyDeviceToHost, stream));
  CHECK(gpuStreamSynchronize(stream));
  if (entries_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
    PRINT_INPUT_ERROR("MEAM compact neighbor list exceeds the supported bond index range.");
  }
  if (entries_ > atoms_.size()) {
    const size_t capacity = entries_ + entries_ / 8;
    atoms_.resize(capacity);
    reverse_.resize(capacity);
  }
  if (entries_) {
    pack_candidate_neighbors<<<blocks, block_size, 0, stream>>>(
      box,
      n,
      position,
      nn,
      nl,
      candidate_stride,
      cutoff_squared,
      near_squared,
      near_counts_.data(),
      nullptr,
      offsets_.data(),
      atoms_.data(),
      nullptr);
    GPU_CHECK_KERNEL
    reverse_neighbors<<<blocks, block_size, 0, stream>>>(
      n, offsets_.data(), atoms_.data(), reverse_.data(), error_.data());
    GPU_CHECK_KERNEL
  }
  int neighbor_error = 0;
  error_.copy_to_host_async(&neighbor_error, stream);
  CHECK(gpuStreamSynchronize(stream));
  if (neighbor_error == 2) {
    PRINT_INPUT_ERROR("MEAM neighbor list is missing a reverse bond.");
  }
  if (neighbor_error != 0) {
    PRINT_INPUT_ERROR("MEAM encountered overlapping atoms.");
  }
}
