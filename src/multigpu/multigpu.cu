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

#include "model/box.cuh"
#include "model/read_xyz.cuh"
#include "structure_sample.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>

MultiGPU::~MultiGPU() { synchronize(); }

void MultiGPU::synchronize()
{
  int previous = -1;
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (partitions_[p].stream.valid() && device_id(p) != previous) {
      previous = device_id(p);
      gpu_detail::Device_Guard guard(device_id(p));
      CHECK(gpuDeviceSynchronize());
    }
  }
}

static int find_partition_direction(const Box& box)
{
  const double infinity = std::numeric_limits<double>::infinity();
  const double area_x = box.pbc_x ? box.get_area(0) : infinity;
  const double area_y = box.pbc_y ? box.get_area(1) : infinity;
  const double area_z = box.pbc_z ? box.get_area(2) : infinity;
  if (area_y <= area_x && area_y <= area_z) {
    return 1;
  }
  return area_x <= area_z ? 0 : 2;
}

static __host__ __device__ int get_bin(double s, int bins)
{
  s -= floor(s);
  return s >= 1.0 ? bins - 1 : static_cast<int>(s * bins);
}

static __host__ __device__ int get_owner(int bin, int bins, int partitions)
{
  return static_cast<int>(((static_cast<long long>(bin) + 1) * partitions - 1) / bins);
}

static int find_partition(
  const double* h, const double* r, const size_t N, const int bins, const int number_of_partitions)
{
  const double s = h[0] * r[0] + h[1] * r[N] + h[2] * r[2 * N];
  if (!std::isfinite(s)) {
    PRINT_INPUT_ERROR("Invalid fractional coordinate in multi-GPU initialization.");
  }
  return get_owner(get_bin(s, bins), bins, number_of_partitions);
}

void MultiGPU::partition_atoms(const Box& box, const Atom& atom)
{
  const size_t N = atom.number_of_atoms;
  const double* h = box.cpu_h + 9 + 3 * partition_direction_;
  const double* r = atom.cpu_position_per_atom.data();
  size_t count[max_partitions] = {};

  for (size_t n = 0; n < N; ++n) {
    const int p = find_partition(h, r + n, N, number_of_bins_, number_of_partitions_);
    ++count[p];
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    partitions_[p].cpu_global_id.reserve(count[p]);
  }
  for (size_t n = 0; n < N; ++n) {
    const int p = find_partition(h, r + n, N, number_of_bins_, number_of_partitions_);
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
  local.has_spin = atom.has_spin;
  local.spin_velocity_initialized = atom.spin_velocity_initialized;
  if (local.has_spin) {
    local.cpu_spin_per_atom.resize(3 * n);
    local.cpu_spin_velocity_per_atom.resize(3 * n);
  }
  for (int i = 0; i < n; ++i) {
    const int id = part.cpu_global_id[i];
    local.cpu_type[i] = atom.cpu_type[id];
    local.cpu_mass[i] = atom.cpu_mass[id];
    local.cpu_charge[i] = atom.cpu_charge[id];
    for (int d = 0; d < 3; ++d) {
      local.cpu_position_per_atom[i + d * n] = atom.cpu_position_per_atom[id + d * N];
      local.cpu_velocity_per_atom[i + d * n] = atom.cpu_velocity_per_atom[id + d * N];
      if (local.has_spin) {
        local.cpu_spin_per_atom[i + d * n] = atom.cpu_spin_per_atom[id + d * N];
        local.cpu_spin_velocity_per_atom[i + d * n] = atom.cpu_spin_velocity_per_atom[id + d * N];
      }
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
  part.communication.create(part.device_id);
  part.ghost_ready.create(part.device_id);
  allocate_memory_gpu(part.group, local, part.thermo);
  local.position_image.resize(3 * n, 0);
  part.global_id.resize(n);
  part.global_id.copy_from_host(part.cpu_global_id.data());
  CHECK(gpuStreamSynchronize(nullptr));

  std::vector<double>().swap(local.cpu_mass);
  std::vector<float>().swap(local.cpu_charge);
  std::vector<double>().swap(local.cpu_position_per_atom);
  std::vector<double>().swap(local.cpu_velocity_per_atom);
  std::vector<double>().swap(local.cpu_spin_per_atom);
  std::vector<double>().swap(local.cpu_spin_velocity_per_atom);
}

int MultiGPU::requested_partitions()
{
#ifdef ZHEYONG
  int count = 3;
  const char* value = std::getenv("GPUMD_ZHEYONG_PARTITIONS");
  if (value != nullptr && !is_valid_int(value, &count))
    PRINT_INPUT_ERROR("GPUMD_ZHEYONG_PARTITIONS should be an integer.");
  if (count < 1 || count > max_partitions)
    PRINT_INPUT_ERROR("The number of GPU partitions must be between 1 and 8.");
#else
  int count;
  CHECK(gpuGetDeviceCount(&count));
#endif
  return count;
}

void MultiGPU::configure(
  int partitions, Atom& atom, std::vector<Group>& group, GPU_Vector<double>& thermo)
{
  atom_ = &atom;
  group_ = &group;
  thermo_ = &thermo;
  if (partitions < 1 || partitions > max_partitions)
    PRINT_INPUT_ERROR("The number of GPU partitions must be between 1 and 8.");
  number_of_partitions_ = partitions;
  for (int p = 0; p < number_of_partitions_; ++p) {
#ifdef ZHEYONG
    partitions_[p].device_id = 0;
#else
    partitions_[p].device_id = p;
#endif
  }
  if (distributed()) {
    host_counts_.resize(max_partitions * partitions);
    neighbor_status_.resize(partitions);
    host_thermo_.resize(8 * partitions);
    thermo.resize(12, 0.0);
    CHECK(gpuStreamSynchronize(nullptr));
  } else {
    allocate_memory_gpu(group, atom, thermo);
  }
}

void MultiGPU::set_direction(const std::string& direction)
{
  const int d = direction == "x" ? 0 : direction == "y" ? 1 : direction == "z" ? 2 : -1;
  if (d < 0)
    PRINT_INPUT_ERROR("partition direction for multi-GPU runs can only be x or y or z.");
  if (partition_direction_ >= 0 && partition_direction_ != d)
    PRINT_INPUT_ERROR("All potentials must use the same partition direction.");
  partition_direction_ = d;
}

void MultiGPU::check_box(const Box& box)
{
  if (!distributed())
    return;
  const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  if (partition_direction_ < 0 || !pbc[partition_direction_])
    PRINT_INPUT_ERROR("The multi-GPU partition direction must be periodic.");
  const double radius = rc_ + NEIGHBOR_SKIN;
  if (!(rc_ > 0.0) || !std::isfinite(radius) || box.is_small_box(radius)) {
    PRINT_INPUT_ERROR("MultiGPU requires a large box.");
  }
  const double thickness = box.get_volume() / box.get_area(partition_direction_);
  const double bins = floor(thickness / (0.5 * radius));
  if (!std::isfinite(bins) || bins < 0 || bins > INT_MAX) {
    PRINT_INPUT_ERROR("Invalid number of cells in multi-GPU partition.");
  }
  if (bins < 8 * number_of_partitions_) {
    PRINT_INPUT_ERROR("Each GPU partition must have at least 8 cells. Reduce the number of visible "
                      "GPUs or increase the box size.");
  }
  number_of_bins_ = static_cast<int>(bins);
}

static bool enable_peer_access(int device, int other)
{
  int access = 0;
  CHECK(gpuDeviceCanAccessPeer(&access, device, other));
  if (!access)
    return false;
  const auto status = gpuDeviceEnablePeerAccess(other, 0);
  if (status == gpuSuccess)
    return true;
  if (
    status != gpuErrorPeerAccessAlreadyEnabled && !gpu_peer_access_unavailable(status) &&
    status != gpuErrorMemoryAllocation)
    CHECK(status);
  const auto pending = gpuGetLastError();
  if (pending != status)
    CHECK(pending);
  return status == gpuErrorPeerAccessAlreadyEnabled;
}

void MultiGPU::initialize(const Box& box, double rc)
{
  if (!distributed() || initialized())
    return;
  if (atom_->number_of_beads != 0)
    PRINT_INPUT_ERROR("MultiGPU does not support beads.");
  if (partition_direction_ < 0)
    partition_direction_ = find_partition_direction(box);
  rc_ = rc;
  check_box(box);
  const auto& atom = *atom_;
  const auto& group = *group_;
  printf("GPU partitions along %c = %d.\n", "xyz"[partition_direction_], number_of_partitions_);
  partition_atoms(box, atom);
  for (int p = 0; p < number_of_partitions_; ++p) {
    initialize_partition(partitions_[p], atom, group);
    const int device = partitions_[p].device_id;
    gpu_detail::Device_Guard guard(device);
    for (int q = 0; q < number_of_partitions_; ++q) {
      const int other = partitions_[q].device_id;
      if (device != other) {
        peer_access_[p][q] = enable_peer_access(device, other);
        printf("GPU-%d %s access GPU-%d.\n", device, peer_access_[p][q] ? "can" : "cannot", other);
      }
    }
  }
}

static constexpr size_t staging_limit = 32 * 1024 * 1024;

void MultiGPU::transfer(int from, int to, const void* src, void* dst, size_t bytes)
{
  transfer(from, to, src, dst, bytes, partitions_[to].stream);
}

void MultiGPU::transfer(
  int from, int to, const void* src, void* dst, size_t bytes, const GPU_Stream& receive)
{
  const auto& source = partitions_[from];
  const auto& target = partitions_[to];
  gpu_detail::Device_Guard guard(target.device_id);
  const auto stream = receive.get();
  if (source.device_id == target.device_id) {
    CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToDevice, stream));
  } else if (peer_access_[to][from]) {
    CHECK(gpuMemcpyPeerAsync(dst, target.device_id, src, source.device_id, bytes, stream));
  } else {
    const size_t capacity = std::min(bytes, staging_limit);
    if (staging_.size() < capacity)
      staging_.resize(capacity);
    const auto* input = static_cast<const unsigned char*>(src);
    auto* output = static_cast<unsigned char*>(dst);
    for (size_t offset = 0; offset < bytes;) {
      const size_t size = std::min(capacity, bytes - offset);
      {
        gpu_detail::Device_Guard source_guard(source.device_id);
        CHECK(gpuMemcpy(staging_.data(), input + offset, size, gpuMemcpyDeviceToHost));
      }
      CHECK(gpuMemcpyAsync(output + offset, staging_.data(), size, gpuMemcpyHostToDevice, stream));
      receive.synchronize();
      offset += size;
    }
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
    const int bin = get_bin(s, bins);
    int k = -1;
    if (ghosts) {
      const int left = bin - static_cast<long long>(p) * bins / partitions;
      const int right = static_cast<long long>(p + 1) * bins / partitions - 1 - bin;
      if (left < 4) {
        k = left < 2 ? 0 : 2;
      } else if (right < 4) {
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
      number_of_bins_,
      number_of_partitions_,
      p,
      ghosts,
      data.bucket.data(),
      data.count.data());
    GPU_CHECK_KERNEL
    data.count.copy_to_host_async(host_counts_.data() + p * max_partitions, buckets, stream);
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    part.stream.synchronize();
    if (!part.atom.number_of_atoms)
      continue;
    auto& data = exchanges_[p];
    for (int k = 0; k < buckets; ++k) {
      data.starts[k + 1] = data.starts[k] + host_counts_[p * max_partitions + k];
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
  const double* spin,
  const double* spin_velocity,
  double* send_spin,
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
      if (spin) {
        send_spin[6 * i + d] = spin[j + d * n];
        send_spin[6 * i + d + 3] = spin_velocity[j + d * n];
      }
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
  int* image,
  const double* local_spin,
  const double* incoming_spin,
  double* spin,
  double* spin_velocity)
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
      if (spin) {
        const double* state = i < kept ? local_spin + 6 * i : incoming_spin + 6 * (i - kept);
        spin[i + d * n] = state[d];
        spin_velocity[i + d * n] = state[d + 3];
      }
    }
  }
}

static void resize_owned(MultiGPU::Partition& part, int n)
{
  auto& atom = part.atom;
  if (atom.number_of_atoms != n) {
    atom.number_of_atoms = n;
    part.global_id.resize_reuse(n);
    atom.type.resize_reuse(n);
    atom.mass.resize_reuse(n);
    atom.charge.resize_reuse(n);
    atom.position_per_atom.resize_reuse(3 * n);
    atom.velocity_per_atom.resize_reuse(3 * n);
    atom.position_image.resize_reuse(3 * n);
    atom.potential_per_atom.resize_reuse(n);
    atom.force_per_atom.resize_reuse(3 * n);
    atom.virial_per_atom.resize_reuse(9 * n);
    if (atom.has_spin) {
      atom.spin_per_atom.resize_reuse(3 * n);
      atom.spin_velocity_per_atom.resize_reuse(3 * n);
      atom.mforce_per_atom.resize_reuse(3 * n);
    }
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
      g.label.resize_reuse(g.cpu_label.size());
      g.contents.resize_reuse(g.cpu_contents.size());
      g.label.copy_from_host_async(g.cpu_label.data(), part.stream.get());
      g.size.copy_from_host_async(g.cpu_size.data(), part.stream.get());
      g.size_sum.copy_from_host_async(g.cpu_size_sum.data(), part.stream.get());
      g.contents.copy_from_host_async(g.cpu_contents.data(), part.stream.get());
    }
  }
}

std::shared_ptr<MultiGPU::Atom_Layout> MultiGPU::atom_layout(int label, int method)
{
  for (const auto& layout : layouts_)
    if (layout->label == label && layout->method == method)
      return layout;
  auto layout = std::make_shared<Atom_Layout>();
  layout->generation = atom_generation_;
  layout->label = label;
  layout->method = method;
  layout->ids.resize(number_of_partitions_);
  for (int p = 0; p < number_of_partitions_; ++p) {
    const auto& part = partitions_[p];
    auto& ids = layout->ids[p];
    if (label < 0) {
      ids = part.cpu_global_id;
    } else {
      const auto& g = part.group[method];
      ids.resize(g.cpu_size[label]);
      for (int i = 0; i < g.cpu_size[label]; ++i)
        ids[i] = part.cpu_global_id[g.cpu_contents[g.cpu_size_sum[label] + i]];
    }
  }
  layouts_.push_back(layout);
  return layout;
}

const MultiGPU::State_Route* MultiGPU::state_routes(const Atom_Layout& old, const Atom_Layout& next)
{
  if (old.label < 0 && old.generation + 1 == next.generation)
    return migration_;
  if (
    remap_valid_ && remap_generation_ == old.generation && remap_label_ == old.label &&
    remap_method_ == old.method)
    return remap_;

  const int count = number_of_partitions_;
  std::vector<int> owner(number_of_atoms(), -1), index(number_of_atoms());
  std::vector<int> send[max_partitions], receive[max_partitions];
  for (int p = 0; p < count; ++p) {
    auto& route = remap_[p];
    route.active = old.ids[p] != next.ids[p];
    if (!route.active)
      continue;
    send[p].reserve(old.ids[p].size());
    receive[p].resize(next.ids[p].size());
    for (size_t i = 0; i < old.ids[p].size(); ++i) {
      const int id = old.ids[p][i];
      owner[id] = p;
      index[id] = i;
    }
  }
  for (int p = 0; p < count; ++p) {
    if (remap_[p].active) {
      int offsets[max_partitions] = {};
      for (int id : next.ids[p]) {
        if (owner[id] < 0)
          PRINT_INPUT_ERROR("Per-atom state lost an atom during migration.");
        ++offsets[owner[id]];
      }
      int start = 0;
      for (int q = 0; q < count; ++q) {
        const int size = offsets[q];
        offsets[q] = start;
        start += size;
      }
      for (size_t i = 0; i < next.ids[p].size(); ++i) {
        const int id = next.ids[p][i];
        const int q = owner[id];
        send[q].push_back(index[id]);
        receive[p][i] = offsets[q]++;
      }
    }
    for (int q = 0; q < count; ++q)
      remap_[q].starts[p + 1] = send[q].size();
  }
  for (int p = 0; p < count; ++p) {
    auto& route = remap_[p];
    if (!route.active)
      continue;
    if (send[p].size() != old.ids[p].size())
      PRINT_INPUT_ERROR("Inconsistent state transfer size.");
    gpu_detail::Device_Guard guard(device_id(p));
    route.pack.resize_reuse(send[p].size());
    route.unpack.resize_reuse(receive[p].size());
    route.pack.copy_from_host_async(send[p].data(), stream(p));
    route.unpack.copy_from_host_async(receive[p].data(), stream(p));
    partitions_[p].stream.synchronize();
  }
  remap_generation_ = old.generation;
  remap_label_ = old.label;
  remap_method_ = old.method;
  remap_valid_ = true;
  return remap_;
}

template <bool pack, typename T>
static __global__ void
reorder_state(size_t n, size_t width, size_t planes, const int* order, const T* source, T* dest)
{
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n * width)
    return;
  const size_t atom = i / width;
  const size_t component = i % width;
  const size_t other = order ? order[atom] : atom;
  const size_t local = (pack ? other : atom);
  const size_t field = planes == 1 ? local * width + component : component * n + local;
  const size_t packet = (pack ? atom : other) * width + component;
  dest[pack ? packet : field] = source[pack ? field : packet];
}

template <bool pack>
static void reorder_state(
  size_t n,
  size_t bytes,
  size_t planes,
  const int* order,
  const void* src,
  void* dst,
  gpuStream_t stream)
{
  const size_t unit = bytes / planes;
  if (unit % 8 == 0) {
    const size_t width = bytes / 8;
    reorder_state<pack><<<(n * width + 255) / 256, 256, 0, stream>>>(
      n,
      width,
      planes,
      order,
      static_cast<const unsigned long long*>(src),
      static_cast<unsigned long long*>(dst));
  } else if (unit % 4 == 0) {
    const size_t width = bytes / 4;
    reorder_state<pack><<<(n * width + 255) / 256, 256, 0, stream>>>(
      n,
      width,
      planes,
      order,
      static_cast<const unsigned int*>(src),
      static_cast<unsigned int*>(dst));
  } else {
    reorder_state<pack><<<(n * bytes + 255) / 256, 256, 0, stream>>>(
      n,
      bytes,
      planes,
      order,
      static_cast<const unsigned char*>(src),
      static_cast<unsigned char*>(dst));
  }
  GPU_CHECK_KERNEL
}

void MultiGPU::pack_state(
  int p,
  const State_Route& route,
  size_t n,
  size_t next,
  size_t bytes,
  size_t planes,
  const void* field)
{
  gpu_detail::Device_Guard guard(device_id(p));
  auto& send = state_send_[p];
  send.resize_reuse(n * bytes);
  state_receive_[p].resize_reuse(next * bytes);
  if (n)
    reorder_state<true>(n, bytes, planes, route.pack.data(), field, send.data(), stream(p));
}

void MultiGPU::transfer_state(const State_Route* route, size_t bytes)
{
  const int count = number_of_partitions_;
  for (int p = 0; p < count; ++p)
    if (route[p].active)
      partitions_[p].stream.synchronize();
  for (int p = 0; p < count; ++p) {
    if (!route[p].active)
      continue;
    auto& dst = state_receive_[p];
    const size_t sent = route[p].starts[count] * bytes;
    size_t offset = state_send_[p].size() - sent;
    if (offset)
      transfer(p, p, state_send_[p].data() + sent, dst.data(), offset);
    for (int q = 0; q < count; ++q) {
      const auto& src = route[q];
      const size_t size = (src.starts[p + 1] - src.starts[p]) * bytes;
      if (src.active && size) {
        transfer(q, p, state_send_[q].data() + src.starts[p] * bytes, dst.data() + offset, size);
        offset += size;
      }
    }
    if (offset != dst.size())
      PRINT_INPUT_ERROR("Invalid migration of per-atom state.");
  }
  for (int p = 0; p < count; ++p)
    if (route[p].active)
      partitions_[p].stream.synchronize();
}

void MultiGPU::unpack_state(
  int p, const State_Route& route, size_t n, size_t bytes, size_t planes, void* field)
{
  if (n)
    reorder_state<false>(
      n, bytes, planes, route.unpack.data(), state_receive_[p].data(), field, stream(p));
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
    if (atom.has_spin) {
      ensure_capacity(data.send_values, 6 * n);
      ensure_capacity(data.receive_values, 6 * received[p]);
    }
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
        atom.spin_per_atom.data(),
        atom.spin_velocity_per_atom.data(),
        data.send_values.data(),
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
  bool keep_order = false;
  for (const auto& layout : layouts_)
    if (layout->label < 0 && layout.use_count() > 1)
      keep_order = true;
  if (keep_order) {
    for (int p = 0; p < count; ++p) {
      auto& route = migration_[p];
      route.active = changed[p];
      if (!changed[p])
        continue;
      auto& data = exchanges_[p];
      std::copy_n(data.starts, count + 1, route.starts);
      std::swap(route.pack, data.order);
    }
  }
  ++atom_generation_;
  layouts_.clear();
  remap_valid_ = false;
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
        if (part.atom.has_spin)
          transfer(
            q,
            p,
            src.send_values.data() + 6 * src.starts[p],
            data.receive_values.data() + 6 * offset,
            6 * sizeof(double) * size);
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
        atom.position_image.data(),
        atom.has_spin && kept ? data.send_values.data() + 6 * outgoing : nullptr,
        data.receive_values.data(),
        atom.spin_per_atom.data(),
        atom.spin_velocity_per_atom.data());
      GPU_CHECK_KERNEL
    }
  }
}

struct GhostLayout {
  size_t values;
  size_t metadata;
};

static __device__ void pack_ghost_values(
  int n, int i, size_t slot, const double* position, const double* spin, double* values)
{
  const size_t offset = slot * (spin ? 6 : 3);
  for (int d = 0; d < 3; ++d) {
    values[offset + d] = position[i + d * n];
    if (spin)
      values[offset + d + 3] = spin[i + d * n];
  }
}

static __global__ void pack_ghosts(
  int size,
  int n,
  const int* order,
  const int* id,
  const int* type,
  const double* position,
  const double* spin,
  GhostLayout layout,
  int* send_index,
  double* values,
  int* metadata)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    const int j = order[i];
    send_index[j] = i;
    metadata[layout.metadata * i] = type[j];
    if (layout.metadata == 2)
      metadata[layout.metadata * i + 1] = id[j];
    pack_ghost_values(n, j, i, position, spin, values);
  }
}

static __global__ void assemble_atoms(
  int first,
  int end,
  int owned,
  int local,
  const int* id,
  const int* type,
  const double* position,
  const double* spin,
  GhostLayout layout,
  const double* values,
  const int* metadata,
  double* local_spin,
  int* local_id,
  int* local_type,
  double* local_position)
{
  const int i = first + blockIdx.x * blockDim.x + threadIdx.x;
  if (i < end) {
    const int j = i - owned;
    if (local_id)
      local_id[i] = i < owned ? id[i] : metadata[layout.metadata * j + 1];
    if (layout.metadata)
      local_type[i] = i < owned ? type[i] : metadata[layout.metadata * j];
    for (int d = 0; d < 3; ++d) {
      local_position[i + d * local] =
        i < owned ? position[i + d * owned] : values[layout.values * j + d];
      if (local_spin)
        local_spin[i + d * local] =
          i < owned ? spin[i + d * owned] : values[layout.values * j + d + 3];
    }
  }
}

static void assemble(
  MultiGPU::Partition& part,
  MultiGPU::Exchange& data,
  GhostLayout layout,
  int first,
  int end,
  gpuStream_t stream)
{
  if (first == end)
    return;
  assemble_atoms<<<(end - first - 1) / 128 + 1, 128, 0, stream>>>(
    first,
    end,
    part.atom.number_of_atoms,
    part.num_local,
    part.global_id.data(),
    part.atom.type.data(),
    part.atom.position_per_atom.data(),
    part.atom.spin_per_atom.data(),
    layout,
    data.receive_values.data(),
    data.receive_metadata.data(),
    part.local_spin.data(),
    layout.metadata == 2 ? part.local_id.data() : nullptr,
    part.local_type.data(),
    part.local_position.data());
  GPU_CHECK_KERNEL
}

bool MultiGPU::needs_staging(int from, int to) const
{
  return device_id(from) != device_id(to) && !peer_access_[to][from];
}

void MultiGPU::stage_ghosts(size_t width)
{
  const int count = number_of_partitions_;
  for (int p = 0; p < count; ++p) {
    auto& data = exchanges_[p];
    const size_t size = width * data.starts[4];
    if (!size || size > staging_limit / sizeof(double))
      continue;
    const bool left = needs_staging(p, (p + count - 1) % count);
    const bool right = needs_staging(p, (p + 1) % count);
    if (!left && !right)
      continue;
    auto& part = partitions_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    if (!data.staged.size())
      data.host_ready.create(part.device_id);
    if (data.staged.size() < size)
      data.staged.resize(std::min(size + size / 8, staging_limit / sizeof(double)));
    const auto stream = part.communication.get();
    if (left && right) {
      data.send_values.copy_to_host_async(data.staged.data(), size, stream);
    } else {
      for (int k = left ? 0 : 1; k < 4; k += 2) {
        const size_t offset = width * data.starts[k];
        if (data.size(k))
          CHECK(gpuMemcpyAsync(
            data.staged.data() + offset,
            data.send_values.data() + offset,
            sizeof(double) * width * data.size(k),
            gpuMemcpyDeviceToHost,
            stream));
      }
    }
    data.host_ready.record(stream);
  }
}

static void resize_local(MultiGPU::Partition& part, bool need_ids)
{
  const size_t n = part.num_local;
  if (n > INT_MAX / 3)
    PRINT_INPUT_ERROR("Too many local and ghost atoms.");
  if (part.local_type.size() != n) {
    part.local_type.resize_reuse(n);
    part.local_position.resize_reuse(3 * n);
    if (part.atom.has_spin)
      part.local_spin.resize_reuse(3 * n);
  }
  const size_t ids = need_ids ? n : 0;
  if (part.local_id.size() != ids)
    part.local_id.resize_reuse(ids);
}

static __global__ void check_displacement_and_pack(
  int n,
  Box box,
  BoxDeformation deformation,
  bool deformed,
  double limit_squared,
  const double* __restrict__ position,
  const double* reference,
  const int* send_index,
  const double* spin,
  double* values,
  int* changed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t j = i + static_cast<size_t>(n);
  const size_t k = j + n;
  double dx = position[i] - reference[i];
  double dy = position[j] - reference[j];
  double dz = position[k] - reference[k];
  if (send_index && send_index[i] >= 0)
    pack_ghost_values(n, i, send_index[i], position, spin, values);
  if (deformed)
    deformation.subtract(reference[i], reference[j], reference[k], dx, dy, dz);
  apply_mic(box, dx, dy, dz);
  if (!(dx * dx + dy * dy + dz * dz < limit_squared))
    atomicExch(changed, 1);
}

bool MultiGPU::needs_rebuild(const Box& box, double cutoff)
{
  if (
    !partitions_valid_ || cutoff != cutoff_at_build_ || box.pbc_x != box_at_build_.pbc_x ||
    box.pbc_y != box_at_build_.pbc_y || box.pbc_z != box_at_build_.pbc_z)
    return true;
  const bool deformed = !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
  BoxDeformation deformation{};
  double limit =
    deformed
      ? deformation.displacement_limit(box, box_at_build_, rc_ + NEIGHBOR_SKIN, NEIGHBOR_SKIN)
      : 0.5 * NEIGHBOR_SKIN;
  for (int d = 0; d < 3; ++d)
    limit -= std::numeric_limits<float>::epsilon() *
             (box.get_cell_vector_length(d) + box_at_build_.get_cell_vector_length(d));
  if (!(limit > 0.0))
    return true;

  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    const int n = part.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    check_displacement_and_pack<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
      n,
      box,
      deformation,
      deformed,
      limit * limit,
      part.atom.position_per_atom.data(),
      data.reference.data(),
      data.starts[4] ? data.bucket.data() : nullptr,
      part.atom.spin_per_atom.data(),
      data.send_values.data(),
      data.changed.data());
    GPU_CHECK_KERNEL
    data.changed.copy_to_host_async(changed_.data() + p, stream);
  }
  bool rebuild = false;
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!partitions_[p].atom.number_of_atoms)
      continue;
    partitions_[p].stream.synchronize();
    if (changed_[p])
      rebuild = true;
  }
  return rebuild;
}

bool MultiGPU::update_partitions(Box& box, double cutoff, bool need_ids, bool all_local_rows)
{
  const bool reuse = cutoff > 0.0;
  const int count = number_of_partitions_;
  const bool rebuild = !reuse || needs_rebuild(box, cutoff);
  const GhostLayout layout{atom_->has_spin ? 6u : 3u, rebuild ? (need_ids ? 2u : 1u) : 0u};
  if (rebuild) {
    migrate(box);
    if (count > 1)
      classify(box, true);
    partitions_valid_ = reuse;
    cutoff_at_build_ = cutoff;
    box_at_build_ = box;
    if (reuse && !changed_.size())
      changed_.resize(count);
  }
  if (rebuild && count > 1) {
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
      ensure_capacity(data.send_metadata, layout.metadata * outgoing);
      ensure_capacity(data.send_values, layout.values * outgoing);
      pack_ghosts<<<(outgoing - 1) / 128 + 1, 128, 0, stream>>>(
        outgoing,
        n,
        data.order.data(),
        part.global_id.data(),
        part.atom.type.data(),
        part.atom.position_per_atom.data(),
        part.atom.spin_per_atom.data(),
        layout,
        data.bucket.data(),
        data.send_values.data(),
        data.send_metadata.data());
      GPU_CHECK_KERNEL
    }
    synchronize();
  }

  if (!rebuild)
    stage_ghosts(layout.values);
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
      ensure_capacity(data.receive_values, layout.values * (part.num_local - n));
      if (rebuild)
        ensure_capacity(data.receive_metadata, layout.metadata * (part.num_local - n));
      int offset = 0;
      for (int k = 0; k < (count == 2 ? 1 : 4); ++k) {
        const int q = adjacent[k % 2];
        auto& src = exchanges_[q];
        const int size = count == 2 ? src.starts[4] : src.size(k);
        if (!size)
          continue;
        const size_t start = layout.values * src.starts[k];
        const size_t bytes = sizeof(double) * layout.values * size;
        auto* dst = data.receive_values.data() + layout.values * offset;
        if (
          !rebuild && needs_staging(q, p) &&
          layout.values * src.starts[4] <= staging_limit / sizeof(double)) {
          if (k < 2 || !src.size(k - 2))
            part.communication.wait(src.host_ready);
          CHECK(gpuMemcpyAsync(
            dst,
            src.staged.data() + start,
            bytes,
            gpuMemcpyHostToDevice,
            part.communication.get()));
        } else {
          transfer(
            q,
            p,
            src.send_values.data() + start,
            dst,
            bytes,
            rebuild ? part.stream : part.communication);
        }
        if (rebuild)
          transfer(
            q,
            p,
            src.send_metadata.data() + layout.metadata * src.starts[k],
            data.receive_metadata.data() + layout.metadata * offset,
            sizeof(int) * layout.metadata * size);
        offset += size;
      }
    }
    resize_local(part, need_ids);
    if (part.num_local == 0) {
      continue;
    }
    const auto stream = part.stream.get();
    if (!rebuild && part.num_local > n) {
      assemble(part, data, layout, n, part.num_local, part.communication.get());
      part.ghost_ready.record(part.communication);
    }
    assemble(part, data, layout, 0, rebuild ? part.num_local : n, stream);
    if (rebuild && reuse && n) {
      data.reference.resize_reuse(part.atom.position_per_atom.size());
      data.reference.copy_from_device_async(part.atom.position_per_atom.data(), stream);
      if (!data.changed.size())
        data.changed.resize(1);
      data.changed.fill_async(0, stream);
    }
  }
  if (rebuild && reuse)
    build_neighbors(box, cutoff, need_ids, all_local_rows);
  return rebuild;
}

void MultiGPU::build_neighbors(Box& box, double cutoff, bool need_ids, bool all_local_rows)
{
  NeighborBuild pending[max_partitions];
  for (int pass = 0; pass < 2; ++pass) {
    for (int p = 0; p < number_of_partitions_; ++p) {
      auto& part = partitions_[p];
      if (!part.num_local || (pass && !pending[p].retry))
        continue;
      gpu_detail::Device_Guard guard(part.device_id);
      const int rows = all_local_rows ? part.num_local : part.num_centers;
      const int* local_id = need_ids ? part.local_id.data() : nullptr;
      pending[p].status = neighbor_status_.data() + p;
      part.neighbor_manager.build(
        part.num_local,
        rows,
        cutoff,
        box,
        part.local_position,
        part.stream.get(),
        local_id,
        &pending[p]);
    }
    bool retry = false;
    for (int p = 0; p < number_of_partitions_; ++p) {
      if (!pending[p].rows)
        continue;
      auto& part = partitions_[p];
      gpu_detail::Device_Guard guard(part.device_id);
      if (part.neighbor_manager.finish_build(pending[p]))
        pending[p].rows = 0;
      else
        retry = true;
    }
    if (!retry)
      break;
  }
}

void MultiGPU::prepare_auxiliary(Box& box, double cutoff, double radius, bool exchange_fields)
{
  const int count = number_of_partitions_;
  partitions_valid_ = false;
  radius = std::max(radius, cutoff);
  const double thickness = box.get_volume() / box.get_area(partition_direction_);
  if (!(cutoff > 0.0) || !std::isfinite(radius) || box.is_small_box(radius + NEIGHBOR_SKIN))
    PRINT_INPUT_ERROR("MultiGPU requires a large box for the auxiliary potential.");
  if (thickness < 4.0 * count * (radius + NEIGHBOR_SKIN))
    PRINT_INPUT_ERROR("Each GPU partition must have at least 8 cells for the auxiliary potential.");

  std::vector<int> send[max_partitions][2];
  Structure_Sample sample(*this, box, radius + NEIGHBOR_SKIN);
  const size_t n = number_of_atoms();
  for (int p = 0; p < count; ++p) {
    auto& part = partition(p);
    part.num_local = part.num_centers = part.atom.number_of_atoms;
    if (!part.num_local) {
      resize_local(part, false);
      continue;
    }
    std::vector<int> ids = part.cpu_global_id;
    std::vector<int> outer;
    const double center = 0.5 * (sample.lower[p] + sample.upper[p]);
    const double half = 0.5 * (sample.upper[p] - sample.lower[p]);
    const int adjacent[] = {(p + 1) % count, (p + count - 1) % count};
    const int sources = exchange_fields ? std::min(count - 1, 2) : count;
    for (int k = 0; k < sources; ++k) {
      const int q = exchange_fields ? adjacent[k] : k;
      if (q == p)
        continue;
      const int separation = std::abs(q - p);
      if (separation != 1 && separation != count - 1)
        continue;
      const auto& source = partition(q);
      for (int i = 0; i < source.atom.number_of_atoms; ++i) {
        const int id = source.cpu_global_id[i];
        double d = sample.fraction[id] - center;
        d -= std::nearbyint(d);
        const double distance = std::abs(d) - half;
        if (distance <= sample.radius) {
          ids.push_back(id);
          if (exchange_fields)
            send[q][k].push_back(i);
        } else if (distance <= 2 * sample.radius)
          outer.push_back(id);
      }
    }
    part.num_centers = ids.size();
    ids.insert(ids.end(), outer.begin(), outer.end());
    part.num_local = ids.size();
    gpu_detail::Device_Guard guard(part.device_id);
    resize_local(part, false);
    std::vector<int> types(ids.size());
    std::vector<double> position(3 * ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      types[i] = atom_->cpu_type[ids[i]];
      for (int d = 0; d < 3; ++d)
        position[i + d * ids.size()] = sample.position[ids[i] + d * n];
    }
    part.local_type.copy_from_host(types.data());
    part.local_position.copy_from_host(position.data());
    part.neighbor_manager.build(part.num_local, part.num_centers, cutoff, box, part.local_position);
  }
  if (exchange_fields) {
    for (int p = 0; p < count; ++p) {
      gpu_detail::Device_Guard guard(device_id(p));
      auto& data = exchanges_[p];
      data.starts[0] = 0;
      data.starts[1] = send[p][0].size();
      data.starts[2] = data.starts[1] + send[p][1].size();
      ensure_capacity(data.order, data.starts[2]);
      for (int k = 0; k < 2; ++k)
        data.order.copy_from_host(send[p][k].data(), data.size(k), data.starts[k]);
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }
  synchronize();
}

static __global__ void pack_inner(int n, const int* order, const float* field, float* packed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    packed[i] = field[order[i]];
}

void MultiGPU::exchange_inner(float* const* field)
{
  const int count = number_of_partitions_;
  for (int p = 0; p < count; ++p) {
    auto& data = exchanges_[p];
    const int n = data.starts[2];
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(device_id(p));
    ensure_capacity(data.send_field, n);
    pack_inner<<<(n - 1) / 128 + 1, 128, 0, stream(p)>>>(
      n, data.order.data(), field[p], data.send_field.data());
    GPU_CHECK_KERNEL
  }
  synchronize();
  for (int p = 0; p < count; ++p) {
    int offset = local_atom(p).number_of_atoms;
    if (!offset)
      continue;
    const int adjacent[] = {(p + 1) % count, (p + count - 1) % count};
    for (int k = 0; k < 2; ++k) {
      const int q = adjacent[k];
      auto& src = exchanges_[q];
      const int n = src.size(k);
      if (n) {
        transfer(q, p, src.send_field.data() + src.starts[k], field[p] + offset, sizeof(float) * n);
        offset += n;
      }
    }
  }
  synchronize();
}

void MultiGPU::reduce_sum(const GPU_Vector<double>* partial, double* totals, size_t width)
{
  const size_t size = number_of_partitions_ * width;
  if (partial_sums_.size() < size)
    partial_sums_.resize(size);
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!local_atom(p).number_of_atoms)
      continue;
    if (partial[p].size() < width)
      PRINT_INPUT_ERROR("Insufficient workspace for partition reduction.");
    gpu_detail::Device_Guard guard(device_id(p));
    CHECK(gpuMemcpyAsync(
      partial_sums_.data() + width * p,
      partial[p].data(),
      width * sizeof(double),
      gpuMemcpyDeviceToHost,
      stream(p)));
  }
  std::fill_n(totals, width, 0.0);
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!local_atom(p).number_of_atoms)
      continue;
    partitions_[p].stream.synchronize();
    for (size_t i = 0; i < width; ++i)
      totals[i] += partial_sums_[width * p + i];
  }
}

void MultiGPU::find_thermo(
  int effective_atoms, double volume, GPU_Vector<double>& thermo, const GPU_Vector<double>* virial)
{
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& atom = local_atom(p);
    if (!atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(device_id(p), distributed());
    part.thermo_calculator.compute(
      effective_atoms,
      volume,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      virial ? virial[p] : atom.virial_per_atom,
      local_thermo(p),
      stream(p));
    if (distributed())
      part.thermo.copy_to_host_async(host_thermo_.data() + 8 * p, 8, stream(p));
  }
  if (!distributed())
    return;
  double total[8] = {};
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    if (!part.atom.number_of_atoms)
      continue;
    part.stream.synchronize();
    for (int i = 0; i < 8; ++i)
      total[i] += host_thermo_[8 * p + i];
  }
  gpu_detail::Device_Guard guard(0);
  thermo.copy_from_host(total, 8);
  CHECK(gpuStreamSynchronize(nullptr));
}

void MultiGPU::prepare_images()
{
  if (!distributed() || !atom_->unwrapped_requested || unwrapped_enabled_)
    return;
  synchronize();
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& atom = local_atom(p);
    gpu_detail::Device_Guard guard(device_id(p));
    if (atom.number_of_atoms) {
      atom.position_image.fill(0);
      atom.unwrapped_position.resize_reuse(atom.position_per_atom.size());
      atom.unwrapped_position.copy_from_device(atom.position_per_atom.data());
    }
  }
  synchronize();
  unwrapped_enabled_ = true;
}

void MultiGPU::update_unwrapped_position(const Box& box)
{
  if (!distributed()) {
    atom_->update_unwrapped_position(box);
    return;
  }
  if (!atom_->unwrapped_requested)
    return;
  synchronize();
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& atom = local_atom(p);
    gpu_detail::Device_Guard guard(device_id(p));
    const size_t size = atom.position_per_atom.size();
    if (atom.unwrapped_position.size() != size)
      atom.unwrapped_position.resize_reuse(size);
    if (size)
      atom.update_unwrapped_position(box);
  }
  synchronize();
}
