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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "multigpu.cuh"

#ifdef USE_MULTIGPU

#include "model/box.cuh"
#include "model/read_xyz.cuh"
#include <algorithm>
#include <climits>
#include <cmath>

MultiGPU::~MultiGPU()
{
  for (int p = 0; p < number_of_partitions_; ++p) {
    partitions_[p].stream.synchronize();
  }
}

static int find_partition_direction(const Box& box)
{
  const double area_x = box.get_area(0);
  const double area_y = box.get_area(1);
  const double area_z = box.get_area(2);
  if (area_y <= area_x && area_y <= area_z) {
    return 1;
  }
  return area_x <= area_z ? 0 : 2;
}

static int find_partition(
  const double* h,
  const double* r,
  const size_t N,
  const int periodic,
  const int number_of_partitions)
{
  double s = h[0] * r[0] + h[1] * r[N] + h[2] * r[2 * N];
  if (!std::isfinite(s)) {
    PRINT_INPUT_ERROR("Invalid fractional coordinate in multi-GPU initialization.");
  }
  if (periodic) {
    s -= floor(s);
  } else {
    s = std::max(0.0, std::min(s, 1.0));
  }
  return std::min(static_cast<int>(s * number_of_partitions), number_of_partitions - 1);
}

void MultiGPU::partition_atoms(const Box& box, const Atom& atom)
{
  const size_t N = atom.number_of_atoms;
  const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const int periodic = pbc[partition_direction_];
  const double* h = box.cpu_h + 9 + 3 * partition_direction_;
  const double* r = atom.cpu_position_per_atom.data();
  size_t count[max_partitions] = {};

  for (size_t n = 0; n < N; ++n) {
    const int p = find_partition(h, r + n, N, periodic, number_of_partitions_);
    ++count[p];
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    partitions_[p].cpu_global_id.reserve(count[p]);
  }
  for (size_t n = 0; n < N; ++n) {
    const int p = find_partition(h, r + n, N, periodic, number_of_partitions_);
    partitions_[p].cpu_global_id.push_back(static_cast<int>(n));
  }
}

static void
initialize_partition(MultiGPU::Partition& part, const Atom& atom, const std::vector<Group>& group)
{
  const size_t N = atom.number_of_atoms;
  const int n = static_cast<int>(part.cpu_global_id.size());
  if (n > INT_MAX / 9) {
    PRINT_INPUT_ERROR("Too many atoms in one GPU partition.");
  }
  Atom& local = part.atom;
  local.number_of_atoms = n;
  local.type_symbols = atom.type_symbols;
  local.cpu_type.resize(n);
  local.cpu_mass.resize(n);
  local.cpu_charge.resize(n);
  local.cpu_position_per_atom.resize(3 * n);
  local.cpu_velocity_per_atom.resize(3 * n);
  for (int i = 0; i < n; ++i) {
    const int id = part.cpu_global_id[i];
    local.cpu_type[i] = atom.cpu_type[id];
    local.cpu_mass[i] = atom.cpu_mass[id];
    local.cpu_charge[i] = atom.cpu_charge[id];
    for (int d = 0; d < 3; ++d) {
      local.cpu_position_per_atom[i + d * n] = atom.cpu_position_per_atom[id + d * N];
      local.cpu_velocity_per_atom[i + d * n] = atom.cpu_velocity_per_atom[id + d * N];
    }
  }
  local.update_type_size();

  part.group.resize(group.size());
  for (size_t m = 0; m < group.size(); ++m) {
    Group& g = part.group[m];
    g.number = group[m].number;
    g.cpu_label.resize(n);
    for (int i = 0; i < n; ++i) {
      g.cpu_label[i] = group[m].cpu_label[part.cpu_global_id[i]];
    }
    g.update();
  }

  gpu_detail::Device_Guard guard(part.device_id);
  part.stream.create(part.device_id);
  allocate_memory_gpu(part.group, local, part.thermo);
  part.global_id.resize(n);
  part.global_id.copy_from_host(part.cpu_global_id.data());
  CHECK(gpuStreamSynchronize(nullptr));

  std::vector<int>().swap(local.cpu_type);
  std::vector<double>().swap(local.cpu_mass);
  std::vector<float>().swap(local.cpu_charge);
  std::vector<double>().swap(local.cpu_position_per_atom);
  std::vector<double>().swap(local.cpu_velocity_per_atom);
}

void MultiGPU::initialize(
  const Box& box,
  const Atom& atom,
  const std::vector<Group>& group,
  int number_of_partitions,
  int partition_direction)
{
  if (number_of_partitions_ != 0) {
    PRINT_INPUT_ERROR("MultiGPU is already initialized.");
  }
  if (number_of_partitions < 1 || number_of_partitions > max_partitions) {
    PRINT_INPUT_ERROR("The number of GPU partitions must be between 1 and 8.");
  }
  if (partition_direction < -1 || partition_direction > 2) {
    PRINT_INPUT_ERROR("Invalid GPU partition direction.");
  }
  if (atom.has_spin || atom.number_of_beads != 0) {
    PRINT_INPUT_ERROR("MultiGPU does not support spins or beads.");
  }

  int number_of_devices;
  CHECK(gpuGetDeviceCount(&number_of_devices));
  for (int p = 0; p < number_of_partitions; ++p) {
#ifdef ZHEYONG
    partitions_[p].device_id = 0;
#else
    partitions_[p].device_id = p;
#endif
    if (partitions_[p].device_id >= number_of_devices) {
      PRINT_INPUT_ERROR("Not enough visible GPUs for the requested partitions.");
    }
  }

  number_of_partitions_ = number_of_partitions;
  partition_direction_ =
    partition_direction < 0 ? find_partition_direction(box) : partition_direction;
  partition_atoms(box, atom);
  for (int p = 0; p < number_of_partitions_; ++p) {
    initialize_partition(partitions_[p], atom, group);
  }
}

#endif
