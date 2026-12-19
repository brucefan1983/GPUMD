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

MultiGPU::~MultiGPU() { synchronize(); }

void MultiGPU::synchronize()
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

static __host__ __device__ int get_bin(double s, int periodic, int bins)
{
  if (periodic) {
    s -= floor(s);
  } else if (s <= 0.0) {
    return 0;
  }
  return s >= 1.0 ? bins - 1 : static_cast<int>(s * bins);
}

static __host__ __device__ int get_owner(int bin, int bins, int partitions)
{
  return static_cast<int>(((static_cast<long long>(bin) + 1) * partitions - 1) / bins);
}

static int find_partition(
  const double* h,
  const double* r,
  const size_t N,
  const int periodic,
  const int bins,
  const int number_of_partitions)
{
  const double s = h[0] * r[0] + h[1] * r[N] + h[2] * r[2 * N];
  if (!std::isfinite(s)) {
    PRINT_INPUT_ERROR("Invalid fractional coordinate in multi-GPU initialization.");
  }
  return get_owner(get_bin(s, periodic, bins), bins, number_of_partitions);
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
    const int p = find_partition(h, r + n, N, periodic, number_of_bins_, number_of_partitions_);
    ++count[p];
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    partitions_[p].cpu_global_id.reserve(count[p]);
  }
  for (size_t n = 0; n < N; ++n) {
    const int p = find_partition(h, r + n, N, periodic, number_of_bins_, number_of_partitions_);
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
  local.position_image.resize(3 * n, 0);
  part.global_id.resize(n);
  part.global_id.copy_from_host(part.cpu_global_id.data());
  CHECK(gpuStreamSynchronize(nullptr));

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
  int partition_direction,
  double rc)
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
  rc_ = rc;
  const double radius = rc_ + NEIGHBOR_SKIN;
  if (!(rc_ > 0.0) || !std::isfinite(radius) || box.is_small_box(radius)) {
    PRINT_INPUT_ERROR("MultiGPU requires a large box for NEP.");
  }
  const double thickness = box.get_volume() / box.get_area(partition_direction_);
  const double bins = floor(thickness / (0.5 * radius));
  if (!std::isfinite(bins) || bins < 0 || bins > INT_MAX) {
    PRINT_INPUT_ERROR("Invalid number of cells in multi-GPU partition.");
  }
  if (bins < 8 * number_of_partitions_) {
    PRINT_INPUT_ERROR("Each GPU partition must have at least 8 cells.");
  }
  number_of_bins_ = static_cast<int>(bins);
  partition_atoms(box, atom);
  for (int p = 0; p < number_of_partitions_; ++p) {
    initialize_partition(partitions_[p], atom, group);
    const int device = partitions_[p].device_id;
    for (int q = 0; q < number_of_partitions_; ++q) {
      const int other = partitions_[q].device_id;
      if (device != other) {
        int access = 0;
        CHECK(gpuDeviceCanAccessPeer(&access, device, other));
        peer_access_[p][q] = access != 0;
      }
    }
  }
}

void MultiGPU::transfer(int from, int to, const void* src, void* dst, size_t bytes)
{
  const auto& source = partitions_[from];
  const auto& target = partitions_[to];
  gpu_detail::Device_Guard guard(target.device_id);
  const auto stream = target.stream.get();
  if (source.device_id == target.device_id) {
    CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToDevice, stream));
  } else if (peer_access_[to][from]) {
    CHECK(gpuMemcpyPeerAsync(dst, target.device_id, src, source.device_id, bytes, stream));
  } else {
    if (staging_.size() < bytes) {
      staging_.resize(bytes);
    }
    {
      gpu_detail::Device_Guard source_guard(source.device_id);
      CHECK(gpuMemcpy(staging_.data(), src, bytes, gpuMemcpyDeviceToHost));
    }
    CHECK(gpuMemcpyAsync(dst, staging_.data(), bytes, gpuMemcpyHostToDevice, stream));
    target.stream.synchronize();
  }
}

template <typename T>
static void ensure_capacity(GPU_Vector<T>& buffer, size_t n)
{
  if (buffer.size() < n) {
    buffer.resize(std::max(n, buffer.size() + buffer.size() / 8));
  }
}

static __global__ void classify_atoms(
  int n,
  const double* position,
  Box box,
  int direction,
  int periodic,
  int bins,
  int partitions,
  int p,
  bool ghosts,
  int* bucket,
  int* count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const double* h = box.cpu_h + 9 + 3 * direction;
    const double s = h[0] * position[i] + h[1] * position[n + i] + h[2] * position[2 * n + i];
    if (!isfinite(s)) {
      gpuTrap();
    }
    const int bin = get_bin(s, periodic, bins);
    int k = -1;
    if (ghosts) {
      const int left = bin - static_cast<long long>(p) * bins / partitions;
      const int right = static_cast<long long>(p + 1) * bins / partitions - 1 - bin;
      if (left < 4 && (periodic || p > 0)) {
        k = left < 2 ? 0 : 2;
      } else if (right < 4 && (periodic || p + 1 < partitions)) {
        k = right < 2 ? 1 : 3;
      }
    } else {
      const int owner = get_owner(bin, bins, partitions);
      if (owner != p) {
        k = owner;
      }
    }
    bucket[i] = k;
    if (k >= 0) {
      atomicAdd(count + k, 1);
    }
  }
}

static __global__ void mark_atoms(int n, int k, const int* bucket, int* flags)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    flags[i] = bucket[i] == k;
  }
}

static __global__ void collect_indices(int n, const int* flags, const int* offset, int* order)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && flags[i]) {
    order[offset[i]] = i;
  }
}

static void select_atoms(MultiGPU::Exchange& data, int n, int k, int start, gpuStream_t stream)
{
  const int blocks = (n - 1) / 128 + 1;
  mark_atoms<<<blocks, 128, 0, stream>>>(n, k, data.bucket.data(), data.index.data());
  GPU_CHECK_KERNEL
  data.scan.run(data.index.data(), data.offset.data(), n, stream);
  collect_indices<<<blocks, 128, 0, stream>>>(
    n, data.index.data(), data.offset.data(), data.order.data() + start);
  GPU_CHECK_KERNEL
}

void MultiGPU::classify(const Box& box, bool ghosts)
{
  const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const int buckets = ghosts ? 4 : number_of_partitions_;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    const int n = part.atom.number_of_atoms;
    std::fill(data.starts, data.starts + buckets + 1, 0);
    if (!n) {
      continue;
    }
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    ensure_capacity(data.count, max_partitions);
    ensure_capacity(data.bucket, n);
    CHECK(gpuMemsetAsync(data.count.data(), 0, buckets * sizeof(int), stream));
    classify_atoms<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
      n,
      part.atom.position_per_atom.data(),
      box,
      partition_direction_,
      pbc[partition_direction_],
      number_of_bins_,
      number_of_partitions_,
      p,
      ghosts,
      data.bucket.data(),
      data.count.data());
    GPU_CHECK_KERNEL
    data.count.copy_to_host_async(data.starts + 1, buckets, stream);
  }
  synchronize();
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& data = exchanges_[p];
    for (int k = 0; k < buckets; ++k) {
      data.starts[k + 1] += data.starts[k];
    }
  }
}

static void
prepare_indices(MultiGPU::Exchange& data, int n, int buckets, bool keep_local, gpuStream_t stream)
{
  ensure_capacity(data.index, n);
  ensure_capacity(data.offset, n);
  ensure_capacity(data.order, n);
  for (int k = 0; k < buckets; ++k) {
    if (data.size(k) != 0) {
      select_atoms(data, n, k, data.starts[k], stream);
    }
  }
  if (keep_local && n > data.starts[buckets]) {
    select_atoms(data, n, -1, data.starts[buckets], stream);
  }
}

static __global__ void pack_atoms(
  int n,
  const int* order,
  const int* id,
  const int* type,
  const double* mass,
  const float* charge,
  const double* position,
  const double* velocity,
  const int* image,
  MultiGPU::MigratingAtom* send)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int j = order[i];
    auto& a = send[i];
    a.id = id[j];
    a.type = type[j];
    a.mass = mass[j];
    a.charge = charge[j];
    for (int d = 0; d < 3; ++d) {
      a.position[d] = position[j + d * n];
      a.velocity[d] = velocity[j + d * n];
      a.image[d] = image[j + d * n];
    }
  }
}

static __global__ void unpack_atoms(
  int n,
  int kept,
  const MultiGPU::MigratingAtom* local,
  const MultiGPU::MigratingAtom* incoming,
  int* id,
  int* type,
  double* mass,
  float* charge,
  double* position,
  double* velocity,
  int* image)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const auto& a = i < kept ? local[i] : incoming[i - kept];
    id[i] = a.id;
    type[i] = a.type;
    mass[i] = a.mass;
    charge[i] = a.charge;
    for (int d = 0; d < 3; ++d) {
      position[i + d * n] = a.position[d];
      velocity[i + d * n] = a.velocity[d];
      image[i + d * n] = a.image[d];
    }
  }
}

static void resize_owned(MultiGPU::Partition& part, int n)
{
  auto& atom = part.atom;
  if (atom.number_of_atoms != n) {
    atom.number_of_atoms = n;
    part.global_id.resize(n);
    atom.type.resize(n);
    atom.mass.resize(n);
    atom.charge.resize(n);
    atom.position_per_atom.resize(3 * n);
    atom.velocity_per_atom.resize(3 * n);
    atom.position_image.resize(3 * n);
    atom.potential_per_atom.resize(n);
    atom.force_per_atom.resize(3 * n);
    atom.virial_per_atom.resize(9 * n);
  }
}

static void append_metadata(
  const MultiGPU::Partition& part,
  int i,
  std::vector<int>& ids,
  std::vector<int>& types,
  std::vector<std::vector<int>>& labels)
{
  ids.push_back(part.cpu_global_id[i]);
  types.push_back(part.atom.cpu_type[i]);
  for (size_t m = 0; m < labels.size(); ++m) {
    labels[m].push_back(part.group[m].cpu_label[i]);
  }
}

void MultiGPU::update_metadata(const bool* changed)
{
  std::vector<int> ids[max_partitions], types[max_partitions];
  std::vector<std::vector<int>> labels[max_partitions];
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!changed[p]) {
      continue;
    }
    const auto& part = partitions_[p];
    const int n = part.atom.number_of_atoms;
    ids[p].reserve(n);
    types[p].reserve(n);
    labels[p].resize(part.group.size());
    std::vector<char> left(n, 0);
    for (int i : exchanges_[p].moved) {
      left[i] = 1;
    }
    for (int i = 0; i < n; ++i) {
      if (!left[i]) {
        append_metadata(part, i, ids[p], types[p], labels[p]);
      }
    }
    for (int q = 0; q < number_of_partitions_; ++q) {
      const auto& src = exchanges_[q];
      for (int j = src.starts[p]; j < src.starts[p + 1]; ++j) {
        append_metadata(partitions_[q], src.moved[j], ids[p], types[p], labels[p]);
      }
    }
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!changed[p]) {
      continue;
    }
    auto& part = partitions_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    part.cpu_global_id.swap(ids[p]);
    part.atom.cpu_type.swap(types[p]);
    part.atom.update_type_size();
    for (size_t m = 0; m < part.group.size(); ++m) {
      auto& g = part.group[m];
      g.cpu_label.swap(labels[p][m]);
      g.update();
      g.label.resize(g.cpu_label.size());
      g.contents.resize(g.cpu_contents.size());
      g.label.copy_from_host_async(g.cpu_label.data(), part.stream.get());
      g.size.copy_from_host_async(g.cpu_size.data(), part.stream.get());
      g.size_sum.copy_from_host_async(g.cpu_size_sum.data(), part.stream.get());
      g.contents.copy_from_host_async(g.cpu_contents.data(), part.stream.get());
    }
  }
}

void MultiGPU::migrate(Box& box)
{
  const int count = number_of_partitions_;
  if (count == 1) {
    return;
  }
  classify(box, false);
  bool changed[max_partitions] = {};
  int received[max_partitions] = {};
  bool any = false;
  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    const auto& atom = part.atom;
    const int n = atom.number_of_atoms;
    const int outgoing = data.starts[count];
    data.moved.resize(outgoing);
    for (int q = 0; q < count; ++q) {
      received[p] += exchanges_[q].size(p);
    }
    if (outgoing == 0 && received[p] == 0) {
      continue;
    }
    if (n - outgoing + received[p] > INT_MAX / 9) {
      PRINT_INPUT_ERROR("Too many atoms in one GPU partition.");
    }
    changed[p] = true;
    any = true;
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    ensure_capacity(data.receive, received[p]);
    if (n) {
      ensure_capacity(data.send, n);
      prepare_indices(data, n, count, true, stream);
      pack_atoms<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        data.order.data(),
        part.global_id.data(),
        atom.type.data(),
        atom.mass.data(),
        atom.charge.data(),
        atom.position_per_atom.data(),
        atom.velocity_per_atom.data(),
        atom.position_image.data(),
        data.send.data());
      GPU_CHECK_KERNEL
      data.order.copy_to_host_async(data.moved.data(), outgoing, stream);
    }
  }
  if (!any) {
    return;
  }
  synchronize();
  update_metadata(changed);
  for (int p = 0; p < count; ++p) {
    if (!changed[p]) {
      continue;
    }
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    int offset = 0;
    for (int q = 0; q < count; ++q) {
      auto& src = exchanges_[q];
      const int size = src.size(p);
      if (size) {
        transfer(
          q,
          p,
          src.send.data() + src.starts[p],
          data.receive.data() + offset,
          sizeof(MigratingAtom) * size);
        offset += size;
      }
    }
    const int outgoing = data.starts[count];
    const int kept = part.atom.number_of_atoms - outgoing;
    const int n = kept + received[p];
    resize_owned(part, n);
    if (n) {
      auto& atom = part.atom;
      unpack_atoms<<<(n - 1) / 128 + 1, 128, 0, part.stream.get()>>>(
        n,
        kept,
        kept ? data.send.data() + outgoing : nullptr,
        data.receive.data(),
        part.global_id.data(),
        atom.type.data(),
        atom.mass.data(),
        atom.charge.data(),
        atom.position_per_atom.data(),
        atom.velocity_per_atom.data(),
        atom.position_image.data());
      GPU_CHECK_KERNEL
    }
  }
}

static __global__ void pack_ghosts(
  int size,
  int n,
  const int* order,
  const int* type,
  const double* position,
  MultiGPU::Ghost* ghosts)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    const int j = order[i];
    ghosts[i].type = type[j];
    for (int d = 0; d < 3; ++d) {
      ghosts[i].position[d] = position[j + d * n];
    }
  }
}

static __global__ void assemble_atoms(
  int owned,
  int local,
  int stride,
  const int* type,
  const double* position,
  const MultiGPU::Ghost* ghosts,
  int* local_type,
  double* local_position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < local) {
    local_type[i] = i < owned ? type[i] : ghosts[i - owned].type;
    for (int d = 0; d < 3; ++d) {
      local_position[i + d * stride] =
        i < owned ? position[i + d * owned] : ghosts[i - owned].position[d];
    }
  }
}

void MultiGPU::update_ghosts(Box& box)
{
  const int count = number_of_partitions_;
  if (count > 1) {
    classify(box, true);
    for (int p = 0; p < count; ++p) {
      auto& part = partitions_[p];
      auto& data = exchanges_[p];
      const int outgoing = data.starts[4];
      if (!outgoing) {
        continue;
      }
      gpu_detail::Device_Guard guard(part.device_id);
      const auto stream = part.stream.get();
      const int n = part.atom.number_of_atoms;
      prepare_indices(data, n, 4, false, stream);
      ensure_capacity(data.send_ghost, outgoing);
      pack_ghosts<<<(outgoing - 1) / 128 + 1, 128, 0, stream>>>(
        outgoing,
        n,
        data.order.data(),
        part.atom.type.data(),
        part.atom.position_per_atom.data(),
        data.send_ghost.data());
      GPU_CHECK_KERNEL
    }
    synchronize();
  }

  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    const int n = part.atom.number_of_atoms;
    part.num_local = part.num_centers = n;
    gpu_detail::Device_Guard guard(part.device_id);
    if (count > 1) {
      const int adjacent[] = {(p + 1) % count, (p + count - 1) % count};
      for (int k = 0; k < 4; ++k) {
        const int size = exchanges_[adjacent[k % 2]].size(k);
        part.num_local += size;
        if (k < 2) {
          part.num_centers += size;
        }
      }
      ensure_capacity(data.receive_ghost, part.num_local - n);
      int offset = 0;
      for (int k = 0; k < 4; ++k) {
        const int q = adjacent[k % 2];
        auto& src = exchanges_[q];
        if (src.size(k)) {
          transfer(
            q,
            p,
            src.send_ghost.data() + src.starts[k],
            data.receive_ghost.data() + offset,
            sizeof(Ghost) * src.size(k));
          offset += src.size(k);
        }
      }
    }
    if (part.num_local == 0) {
      continue;
    }
    if (part.local_type.size() < static_cast<size_t>(part.num_local)) {
      const size_t old = part.local_type.size();
      const size_t capacity = std::min(
        static_cast<size_t>(INT_MAX / 3),
        std::max(static_cast<size_t>(part.num_local), old + old / 8));
      part.local_type.resize(capacity);
      part.local_position.resize(3 * capacity);
    }
    const auto stream = part.stream.get();
    assemble_atoms<<<(part.num_local - 1) / 128 + 1, 128, 0, stream>>>(
      n,
      part.num_local,
      static_cast<int>(part.local_type.size()),
      part.atom.type.data(),
      part.atom.position_per_atom.data(),
      data.receive_ghost.data(),
      part.local_type.data(),
      part.local_position.data());
    GPU_CHECK_KERNEL
    part.neighbor_manager.build(
      part.num_local, part.num_centers, rc_, box, part.local_position, stream);
  }
}

#endif
