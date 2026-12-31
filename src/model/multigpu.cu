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

#include "force/long_range/pppm_kernels.cuh"
#include "force/single_potential.cuh"
#include "model/box.cuh"
#include "model/multigpu.cuh"
#include "model/read_xyz.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#ifndef USE_HIP
#include <cufft.h>
#endif

#ifdef USE_HIP
static constexpr bool use_transfer_events = false;
#else
static constexpr bool use_transfer_events = true;
#endif

struct MultiGPU::Staging_Buffer {
  GPU_Pinned_Vector<unsigned char> host;
  GPU_Event staged[max_partitions];
  GPU_Event copied[max_partitions];
  int receiver = -1;
};

int MultiGPU::global_id(int p, int i) const { return partitions_[p].cpu_global_id[i]; }

int MultiGPU::device_id(int p) const { return partitions_[p].device_id; }

gpuStream_t MultiGPU::stream(int p) const { return partitions_[p].stream.get(); }

Atom& MultiGPU::local_atom(int p) { return partitions_[p].atom; }

MultiGPU::Partition& MultiGPU::partition(int p) { return partitions_[p]; }

void MultiGPU::receive(int from, int to, const void* src, void* dst, size_t bytes)
{
  transfer_to_current(from, to, src, dst, bytes, partitions_[to].stream);
}

Local_Atoms::Local_Atoms(MultiGPU::Partition& part, int p)
  : guard_(part.device_id),
    atom(part.atom),
    stream(part.stream.get()),
    global_id(part.global_id.data()),
    index(p),
    groups_(&part.group)
{
}

Force_Domain MultiGPU::Partition::force_domain(const Box& box)
{
  return make_force_domain(
    atom.number_of_atoms,
    num_centers,
    num_local,
    box,
    local_type,
    local_position,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom,
    stream.get(),
    neighbor_error.size() ? neighbor_error.data() : mapped_error);
}

void MultiGPU::Partition::check_neighbor_error(int p) const
{
  for (const auto* error : {host_neighbor_error.data(), mapped_neighbor_error.data()}) {
    if (error && error->kind) {
      gpu_detail::Device_Guard guard(device_id);
      fprintf(stderr, "Partition %d, local index.\n", p);
      error->check();
    }
  }
}

void MultiGPU::Partition::synchronize_stream(int p) const
{
  stream.synchronize();
  check_neighbor_error(p);
}

void MultiGPU::State::bind(MultiGPU* multi)
{
  if (multi_ == multi)
    return;
  if (multi)
    multi->states_.push_back(this);
  if (multi_) {
    auto& states = multi_->states_;
    states.erase(std::remove(states.begin(), states.end(), this), states.end());
  }
  multi_ = multi;
}

MultiGPU::MultiGPU() = default;

MultiGPU::~MultiGPU()
{
  synchronize();
  while (!states_.empty())
    states_.back()->bind(nullptr);
  if (atom_ && atom_->partitions == this)
    atom_->partitions = nullptr;
}

void MultiGPU::synchronize()
{
  if (!distributed()) {
    check_gpu_errors();
    return;
  }
  int previous = -1;
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (partitions_[p].stream.valid() && device_id(p) != previous) {
      previous = device_id(p);
      gpu_detail::Device_Guard guard(device_id(p));
      CHECK(gpuDeviceSynchronize());
    }
  }
  check_gpu_errors();
  for (int p = 0; p < number_of_partitions_; ++p)
    partitions_[p].check_neighbor_error(p);
}

void MultiGPU::order_partition_streams(const State_Route* routes)
{
  const bool multiple_devices = device_id(0) != device_id(number_of_partitions_ - 1);
  if (multiple_devices && (routes || !use_transfer_events)) {
    if (!routes) {
      synchronize();
      return;
    }
    for (int p = 0; p < number_of_partitions_; ++p)
      if (routes[p].active)
        partitions_[p].synchronize_stream(p);
    return;
  }
  if (!partitions_[0].transfer_ready.get()) {
    for (int p = 0; p < number_of_partitions_; ++p)
      partitions_[p].transfer_ready.create(device_id(p));
  }
  gpu_detail::Device_Guard guard(device_id(0));
  auto& first = partitions_[0].stream;
  for (int p = 1; p < number_of_partitions_; ++p) {
    partitions_[p].transfer_ready.record(partitions_[p].stream);
    first.wait_on_current_device(partitions_[p].transfer_ready);
  }
  partitions_[0].transfer_ready.record_on_current_device(first.get());
  for (int p = 1; p < number_of_partitions_; ++p)
    partitions_[p].stream.wait(partitions_[0].transfer_ready);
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

static int initial_bin(const double* h, const double* r, const size_t N, const int bins)
{
  const double s = h[0] * r[0] + h[1] * r[N] + h[2] * r[2 * N];
  if (!std::isfinite(s)) {
    PRINT_INPUT_ERROR("Invalid fractional coordinate in multi-GPU initialization.");
  }
  return get_bin(s, bins);
}

void MultiGPU::partition_atoms(const Box& box, const Atom& atom)
{
  const size_t N = atom.number_of_atoms;
  const double* h = box.cpu_h + 9 + 3 * partition_direction_;
  const double* r = atom.cpu_position_per_atom.data();
  size_t count[max_partitions] = {};

  for (size_t n = 0; n < N; ++n) {
    const int p =
      get_owner(initial_bin(h, r + n, N, number_of_bins_), number_of_bins_, number_of_partitions_);
    ++count[p];
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    partitions_[p].cpu_global_id.reserve(count[p]);
  }
  for (size_t n = 0; n < N; ++n) {
    const int p =
      get_owner(initial_bin(h, r + n, N, number_of_bins_), number_of_bins_, number_of_partitions_);
    partitions_[p].cpu_global_id.push_back(static_cast<int>(n));
  }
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

int MultiGPU::partition_device(int p)
{
#ifdef ZHEYONG
  (void)p;
  return 0;
#else
  return p;
#endif
}

void MultiGPU::configure(
  int partitions, Atom& atom, std::vector<Group>& group, GPU_Vector<double>& thermo)
{
  atom_ = &atom;
  group_ = &group;
  if (partitions < 1 || partitions > max_partitions)
    PRINT_INPUT_ERROR("The number of GPU partitions must be between 1 and 8.");
  number_of_partitions_ = partitions;
  atom.partitions = distributed() ? this : nullptr;
  if (distributed()) {
    partitions_ = std::make_unique<Partition[]>(partitions);
    for (int p = 0; p < partitions; ++p)
      partitions_[p].device_id = partition_device(p);
    host_counts_.resize(max_partitions * partitions);
    neighbor_status_.resize(partitions);
    partial_sums_.resize(8 * partitions);
    thermo.resize(12, 0.0);
    CHECK(gpuStreamSynchronize(nullptr));
  } else {
    allocate_memory_gpu(group, atom, thermo);
  }
}

static int find_partition_direction(const Box& box, const Atom& atom, int count, double radius)
{
  const char* axis = std::getenv("GPUMD_PARTITION_AXIS");
  if (axis) {
    for (int d = 0; d < 3; ++d)
      if (axis[0] == "xyz"[d] && !axis[1])
        return d;
    PRINT_INPUT_ERROR("GPUMD_PARTITION_AXIS must be x, y or z.");
  }
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  int best = -1;
  int peak = INT_MAX;
  for (int d : {1, 0, 2}) {
    if (!periodic[d])
      continue;
    const double cells = floor(box.get_volume() / box.get_area(d) / (0.5 * radius));
    if (!(cells >= 8 * count && cells <= INT_MAX))
      continue;
    int centers[MultiGPU::max_partitions] = {};
    const int bins = cells;
    const double* h = box.cpu_h + 9 + 3 * d;
    const auto& r = atom.cpu_position_per_atom;
    const size_t n = atom.number_of_atoms;
    for (size_t i = 0; i < n; ++i) {
      const int bin = initial_bin(h, r.data() + i, n, bins);
      int p = get_owner(bin, bins, count);
      ++centers[p];
      const auto range = MultiGPU::Partition::split_range(bins, p, count);
      if (bin - range.begin < 2)
        ++centers[(p + count - 1) % count];
      else if (range.begin + range.count - bin <= 2)
        ++centers[(p + 1) % count];
    }
    const int load = *std::max_element(centers, centers + count);
    if (best < 0 || load < peak || (load == peak && box.get_area(d) < box.get_area(best))) {
      best = d;
      peak = load;
    }
  }
  if (best < 0)
    PRINT_INPUT_ERROR("Each GPU partition must have at least 8 cells.");
  return best;
}

double MultiGPU::neighbor_cells(const Box& box, double cutoff)
{
  const double width = get_buffered_cell_size(cutoff + NEIGHBOR_SKIN);
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  double cells = 1;
  for (int d = 0; d < 3; ++d)
    if (periodic[d])
      cells *= std::max(1.0, std::floor(volume / box.get_area(d) / width));
  return cells;
}

void MultiGPU::check_box(const Box& box)
{
  if (!distributed())
    return;
  const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  if (partition_direction_ < 0 || !pbc[partition_direction_])
    PRINT_INPUT_ERROR("The multi-GPU partition direction must be periodic.");
  const double radius = rc_ + NEIGHBOR_SKIN;
  if (!(rc_ > 0.0) || !std::isfinite(radius) || box.is_small_box(radius))
    PRINT_INPUT_ERROR("MultiGPU requires a large box.");
  const double thickness = box.get_volume() / box.get_area(partition_direction_);
  const double bins = floor(thickness / (0.5 * radius));
  if (!std::isfinite(bins) || bins < 0 || bins > INT_MAX)
    PRINT_INPUT_ERROR("Invalid number of cells in multi-GPU partition.");
  if (bins < 8 * number_of_partitions_)
    PRINT_INPUT_ERROR("Each GPU partition must have at least 8 cells. Reduce the number of visible "
                      "GPUs or increase the box size.");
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
#ifdef USE_HIP
  const bool enabled = status == hipErrorPeerAccessAlreadyEnabled;
  const bool unavailable =
    status == hipErrorPeerAccessUnsupported || status == hipErrorNotSupported;
#else
  const bool enabled = status == cudaErrorPeerAccessAlreadyEnabled;
  const bool unavailable = status == cudaErrorPeerAccessUnsupported ||
                           status == cudaErrorNotSupported || status == cudaErrorTooManyPeers;
#endif
  if (!enabled && !unavailable && status != gpuErrorMemoryAllocation)
    CHECK(status);
  const auto pending = gpuGetLastError();
  if (pending != status)
    CHECK(pending);
  return enabled;
}

void MultiGPU::Partition::create_streams()
{
  stream.create(device_id);
  communication.create(device_id);
  ghost_ready.create(device_id);
  if (use_transfer_events) {
    send_ready.create(device_id);
    receive_done.create(device_id);
  }
}

void MultiGPU::initialize(const Box& box, double rc, bool check_neighbors)
{
  if (atom_->number_of_beads != 0)
    PRINT_INPUT_ERROR("MultiGPU does not support beads.");
  partition_direction_ =
    find_partition_direction(box, *atom_, number_of_partitions_, rc + NEIGHBOR_SKIN);
  rc_ = rc;
  check_box(box);
  const auto& atom = *atom_;
  const auto& group = *group_;
  printf("GPU partitions along %c = %d.\n", "xyz"[partition_direction_], number_of_partitions_);
  partition_atoms(box, atom);
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    part.initialize_atoms(atom, group, local_thermo_[p]);
    const int device = part.device_id;
    gpu_detail::Device_Guard guard(device);
    part.mapped_neighbor_error.resize(1, gpuHostAllocMapped);
    part.mapped_neighbor_error.fill({});
    CHECK(gpuHostGetDevicePointer(
      reinterpret_cast<void**>(&part.mapped_error), part.mapped_neighbor_error.data(), 0));
    if (check_neighbors) {
      part.neighbor_error.resize(1);
      part.neighbor_error.fill_async({}, part.stream.get());
      part.host_neighbor_error.resize(1);
      part.host_neighbor_error.fill({});
    }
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

void MultiGPU::transfer_to_current(
  int from, int to, const void* src, void* dst, size_t bytes, const GPU_Stream& receive)
{
  const auto& source = partitions_[from];
  const auto& target = partitions_[to];
  const auto stream = receive.get();
  if (source.device_id == target.device_id) {
    CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToDevice, stream));
  } else if (peer_access_[to][from]) {
    CHECK(gpuMemcpyPeerAsync(dst, target.device_id, src, source.device_id, bytes, stream));
  } else {
    if (!staging_)
      staging_ = std::make_unique<Staging_Buffer[]>(2);
    const auto* input = static_cast<const unsigned char*>(src);
    auto* output = static_cast<unsigned char*>(dst);
    for (size_t offset = 0; offset < bytes;) {
      const size_t size = std::min(staging_limit / 2, bytes - offset);
      auto& buffer = staging_[next_staging_];
      next_staging_ = 1 - next_staging_;
      const bool grow = buffer.host.size() < size;
      if (buffer.receiver >= 0 && (grow || !use_transfer_events))
        buffer.copied[buffer.receiver].synchronize();
      if (grow)
        buffer.host.resize(std::min(size + size / 8, staging_limit / 2));
      if (!buffer.copied[to].get())
        buffer.copied[to].create(target.device_id);
      {
        gpu_detail::Device_Guard source_guard(source.device_id);
        if (use_transfer_events) {
          if (!buffer.staged[from].get())
            buffer.staged[from].create(source.device_id);
          if (!grow && buffer.receiver >= 0)
            source.stream.wait_on_current_device(buffer.copied[buffer.receiver]);
          CHECK(gpuMemcpyAsync(
            buffer.host.data(), input + offset, size, gpuMemcpyDeviceToHost, source.stream.get()));
          buffer.staged[from].record_on_current_device(source.stream.get());
        } else {
          CHECK(gpuMemcpy(buffer.host.data(), input + offset, size, gpuMemcpyDeviceToHost));
        }
      }
      if (use_transfer_events)
        receive.wait_on_current_device(buffer.staged[from]);
      CHECK(
        gpuMemcpyAsync(output + offset, buffer.host.data(), size, gpuMemcpyHostToDevice, stream));
      buffer.copied[to].record_on_current_device(stream);
      buffer.receiver = to;
      offset += size;
    }
  }
}

template <typename T>
static void ensure_capacity(GPU_Vector<T>& buffer, size_t n)
{
  if (buffer.size() < n)
    MultiGPU::resize_field(buffer, n);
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
  int* count,
  Neighbor_Error* error)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const double* h = box.cpu_h + 9 + 3 * direction;
    const double s = h[0] * position[i] + h[1] * position[n + i] + h[2] * position[2 * n + i];
    if (!isfinite(s)) {
      error->record(Neighbor_Error::Position, i, 0, 0);
      return;
    }
    const int bin = get_bin(s, bins);
    int k = -1;
    if (ghosts) {
      const auto range = MultiGPU::Partition::split_range(bins, p, partitions);
      const int left = bin - range.begin;
      const int right = range.count - 1 - left;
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

void MultiGPU::Partition::Exchange::select_atoms(int n, int k, int start, gpuStream_t stream)
{
  const int blocks = (n - 1) / 128 + 1;
  mark_atoms<<<blocks, 128, 0, stream>>>(n, k, bucket.data(), index.data());
  GPU_CHECK_KERNEL
  scan.run(index.data(), offset.data(), n, stream);
  collect_indices<<<blocks, 128, 0, stream>>>(n, index.data(), offset.data(), order.data() + start);
  GPU_CHECK_KERNEL
}

void MultiGPU::classify(const Box& box, bool ghosts)
{
  const int buckets = ghosts ? 4 : number_of_partitions_;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& data = part.exchange;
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
      data.count.data(),
      part.mapped_error);
    GPU_CHECK_KERNEL
    data.count.copy_to_host_async(host_counts_.data() + p * max_partitions, buckets, stream);
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    part.synchronize_stream(p);
    if (!part.atom.number_of_atoms)
      continue;
    auto& data = part.exchange;
    for (int k = 0; k < buckets; ++k) {
      data.starts[k + 1] = data.starts[k] + host_counts_[p * max_partitions + k];
    }
  }
}

void MultiGPU::Partition::Exchange::prepare_indices(
  int n, int buckets, bool keep_local, gpuStream_t stream)
{
  ensure_capacity(index, n);
  ensure_capacity(offset, n);
  MultiGPU::resize_field(order, n);
  for (int k = 0; k < buckets; ++k) {
    if (size(k) != 0) {
      select_atoms(n, k, starts[k], stream);
    }
  }
  if (keep_local && n > starts[buckets]) {
    select_atoms(n, -1, starts[buckets], stream);
  }
}

using MigratingAtom = MultiGPU::Partition::Exchange::MigratingAtom;

namespace
{
template <typename I, typename F, typename D>
struct Owned_Fields {
  I* id;
  I* type;
  D* mass;
  F* charge;
  D* position;
  D* velocity;
  I* image;
  D* spin;
  D* spin_velocity;

  struct Ghosts {
    I* id;
    I* type;
    D* position;
    D* spin;
  };

  Ghosts ghosts() const { return {id, type, position, spin}; }

  explicit Owned_Fields(MultiGPU::Partition& part)
    : id(part.global_id.data()),
      type(part.atom.type.data()),
      mass(part.atom.mass.data()),
      charge(part.atom.charge.data()),
      position(part.atom.position_per_atom.data()),
      velocity(part.atom.velocity_per_atom.data()),
      image(part.atom.position_image.data()),
      spin(part.atom.spin_per_atom.data()),
      spin_velocity(part.atom.spin_velocity_per_atom.data())
  {
  }
};

using Owned_Input = Owned_Fields<const int, const float, const double>;
using Owned_Output = Owned_Fields<int, float, double>;
}

static __global__ void
pack_atoms(int n, Owned_Input src, const int* order, double* send_spin, MigratingAtom* send)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int j = order ? order[i] : i;
    auto& a = send[i];
    a.id = src.id[j];
    a.type = src.type[j];
    a.mass = src.mass[j];
    a.charge = src.charge[j];
    for (int d = 0; d < 3; ++d) {
      a.position[d] = src.position[j + d * n];
      a.velocity[d] = src.velocity[j + d * n];
      a.image[d] = src.image[j + d * n];
      if (src.spin) {
        send_spin[6 * i + d] = src.spin[j + d * n];
        send_spin[6 * i + d + 3] = src.spin_velocity[j + d * n];
      }
    }
  }
}

static __global__ void unpack_atoms(
  int n,
  int kept,
  Owned_Output dst,
  const MigratingAtom* local,
  const MigratingAtom* incoming,
  const double* local_spin,
  const double* incoming_spin)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const auto& a = i < kept ? local[i] : incoming[i - kept];
    dst.id[i] = a.id;
    dst.type[i] = a.type;
    dst.mass[i] = a.mass;
    dst.charge[i] = a.charge;
    for (int d = 0; d < 3; ++d) {
      dst.position[i + d * n] = a.position[d];
      dst.velocity[i + d * n] = a.velocity[d];
      dst.image[i + d * n] = a.image[d];
      if (dst.spin) {
        const double* state = i < kept ? local_spin + 6 * i : incoming_spin + 6 * (i - kept);
        dst.spin[i + d * n] = state[d];
        dst.spin_velocity[i + d * n] = state[d + 3];
      }
    }
  }
}

template <typename T, typename Block>
static void receive_block(
  MultiGPU& gpu,
  int from,
  int to,
  const Block& block,
  const GPU_Vector<T>& source,
  T* target,
  size_t width = 1,
  int target_begin = 0)
{
  if (block.size)
    gpu.receive(
      from,
      to,
      source.data() + width * block.start,
      target + width * (block.offset - target_begin),
      sizeof(T) * width * block.size);
}

void MultiGPU::migrate(Box& box)
{
  const int count = number_of_partitions_;
  classify(box, false);
  int total_moved = 0;
  for (int p = 0; p < count; ++p)
    total_moved += partitions_[p].exchange.starts[count];
  if (!total_moved)
    return;

  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& data = part.exchange;
    auto& route = migration_[p];
    const auto& atom = part.atom;
    const int n = atom.number_of_atoms;
    const int outgoing = data.starts[count];
    data.moved.resize(outgoing);
    route.kept = n - outgoing;
    route.count = route.kept;
    for (int q = 0; q < count; ++q) {
      const auto& src = partitions_[q].exchange;
      route.incoming[q] = {src.starts[p], route.count, src.size(p)};
      route.count += src.size(p);
    }
    const int received = route.count - route.kept;
    route.active = outgoing || received;
    if (!route.active)
      continue;
    if (route.count > INT_MAX / 9)
      PRINT_INPUT_ERROR("Too many atoms in one GPU partition.");
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    ensure_capacity(data.receive, received);
    if (atom.has_spin) {
      ensure_capacity(data.send_values, 6 * n);
      ensure_capacity(data.receive_values, 6 * received);
    }
    if (outgoing) {
      data.prepare_indices(n, count, true, stream);
      data.order.copy_to_host_async(data.moved.data(), outgoing, stream);
    } else {
      data.order.resize_reuse(0);
    }
    if (n) {
      ensure_capacity(data.send, n);
      pack_atoms<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n, Owned_Input(part), data.order.data(), data.send_values.data(), data.send.data());
      GPU_CHECK_KERNEL
    }
  }
  synchronize();
  update_metadata();
  ++atom_generation_;
  for (int p = 0; p < count; ++p) {
    const auto& route = migration_[p];
    if (!route.active)
      continue;
    auto& part = partitions_[p];
    auto& data = part.exchange;
    gpu_detail::Device_Guard guard(part.device_id);
    const int kept = route.kept;
    for (int q = 0; q < count; ++q) {
      const auto& block = route.incoming[q];
      const auto& src = partitions_[q].exchange;
      receive_block(*this, q, p, block, src.send, data.receive.data(), 1, kept);
      if (part.atom.has_spin)
        receive_block(*this, q, p, block, src.send_values, data.receive_values.data(), 6, kept);
    }
    const int outgoing = data.starts[count];
    const int n = route.count;
    part.resize_owned(n);
    if (n) {
      unpack_atoms<<<(n - 1) / 128 + 1, 128, 0, part.stream.get()>>>(
        n,
        kept,
        Owned_Output(part),
        kept ? data.send.data() + outgoing : nullptr,
        data.receive.data(),
        part.atom.has_spin && kept ? data.send_values.data() + 6 * outgoing : nullptr,
        data.receive_values.data());
      GPU_CHECK_KERNEL
    }
  }
  for (auto* state : states_)
    state->migrate();
}

static __device__ void pack_ghost_values(
  int n, int i, size_t slot, double3 r, const double* spin, double* values)
{
  const size_t offset = slot * (spin ? 6 : 3);
  values[offset] = r.x;
  values[offset + 1] = r.y;
  values[offset + 2] = r.z;
  if (spin) {
    for (int d = 0; d < 3; ++d)
      values[offset + d + 3] = spin[i + d * n];
  }
}

static __global__ void pack_ghosts(
  int size,
  int n,
  const int* order,
  Owned_Input::Ghosts src,
  int* send_index,
  double* values,
  int2* metadata)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    const int j = order[i];
    send_index[j] = i;
    metadata[i] = make_int2(src.type[j], src.id[j]);
    const double3 r = {src.position[j], src.position[j + n], src.position[j + 2 * n]};
    pack_ghost_values(n, j, i, r, src.spin, values);
  }
}

static __global__ void assemble_atoms(
  int first,
  int end,
  int owned,
  int local,
  Owned_Input::Ghosts src,
  const double* values,
  const int2* metadata,
  double* local_spin,
  int* local_id,
  int* local_type,
  double* local_position,
  double* potential,
  double* force,
  double* virial)
{
  const int i = first + blockIdx.x * blockDim.x + threadIdx.x;
  if (i < end) {
    const int j = i - owned;
    const size_t offset = i < owned ? 0 : size_t(j) * (local_spin ? 6 : 3);
    if (local_id) {
      local_id[i] = i < owned ? src.id[i] : metadata[j].y;
      local_type[i] = i < owned ? src.type[i] : metadata[j].x;
    }
    for (int d = 0; d < 3; ++d) {
      local_position[i + d * local] = i < owned ? src.position[i + d * owned] : values[offset + d];
      if (local_spin)
        local_spin[i + d * local] = i < owned ? src.spin[i + d * owned] : values[offset + d + 3];
    }
    // Only the partition stream assembles owned atoms, using the post-migration stride.
    if (i < owned)
      clear_atom_properties(i, owned, potential, force, virial);
  }
}

void MultiGPU::Partition::Exchange::assemble(
  Partition& part, bool rebuild, int first, int end, gpuStream_t stream)
{
  if (first == end)
    return;
  assemble_atoms<<<(end - first - 1) / 128 + 1, 128, 0, stream>>>(
    first,
    end,
    part.atom.number_of_atoms,
    part.num_local,
    Owned_Input(part).ghosts(),
    receive_values.data(),
    receive_metadata.data(),
    part.local_spin.data(),
    rebuild ? part.local_id.data() : nullptr,
    part.local_type.data(),
    part.local_position.data(),
    part.atom.potential_per_atom.data(),
    part.atom.force_per_atom.data(),
    part.atom.virial_per_atom.data());
  GPU_CHECK_KERNEL
}

void MultiGPU::prepare_ghosts(size_t width)
{
  const int count = number_of_partitions_;
  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& ghosts = part.exchange.ghosts;
    ghosts.clear();
    part.num_centers = part.num_local = part.atom.number_of_atoms;
    const int adjacent[] = {(p + 1) % count, (p + count - 1) % count};
    for (int k = 0; k < (count == 2 ? 1 : 4); ++k) {
      const int q = adjacent[k % 2];
      auto& src = partitions_[q].exchange;
      const int size = count == 2 ? src.starts[4] : src.size(k);
      const int inner = count == 2 ? src.starts[2] : (k < 2 ? size : 0);
      const bool staged = device_id(p) != device_id(q) && !peer_access_[p][q] &&
                          width * src.starts[4] <= staging_limit / sizeof(double);
      src.stage[k % 2] = staged;
      if (count == 2)
        src.stage[1] = staged;
      if (!size)
        continue;
      const int offset = part.num_local - part.atom.number_of_atoms;
      const bool first = k < 2 || !src.size(k - 2);
      ghosts.push_back({q, src.starts[k], offset, size, inner, staged, first});
      part.num_centers += inner;
      part.num_local += size;
    }
  }
}

void MultiGPU::stage_ghosts(size_t width)
{
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& data = partitions_[p].exchange;
    const size_t size = width * data.starts[4];
    const bool left = data.stage[0];
    const bool right = data.stage[1];
    if (!size || (!left && !right))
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
    data.host_ready.record_on_current_device(stream);
  }
}

static void resize_local(MultiGPU::Partition& part)
{
  const size_t n = part.num_local;
  if (n > INT_MAX / 3)
    PRINT_INPUT_ERROR("Too many local and ghost atoms.");
  if (part.local_type.size() != n) {
    MultiGPU::resize_field(part.local_type, n);
    MultiGPU::resize_field(part.local_id, n);
    MultiGPU::resize_field(part.local_position, 3 * n);
    if (part.atom.has_spin)
      MultiGPU::resize_field(part.local_spin, 3 * n);
  }
}

static __global__ void wrap_check_and_pack(
  int n,
  Box box,
  BoxDeformation deformation,
  bool deformed,
  double limit_squared,
  double* __restrict__ position,
  int* image,
  const double* __restrict__ reference,
  const int* send_index,
  const double* spin,
  double* values,
  Neighbor_Change::Flag changed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const double3 r = wrap_position(box, i, n, position, position, true, image);
  if (!reference)
    return;
  const size_t j = i + static_cast<size_t>(n);
  const size_t k = j + n;
  double dx = r.x - reference[i];
  double dy = r.y - reference[j];
  double dz = r.z - reference[k];
  if (send_index && send_index[i] >= 0)
    pack_ghost_values(n, i, send_index[i], r, spin, values);
  if (deformed)
    deformation.subtract(reference[i], reference[j], reference[k], dx, dy, dz);
  apply_mic(box, dx, dy, dz);
  if (!(dx * dx + dy * dy + dz * dz < limit_squared))
    changed.set();
}

bool MultiGPU::same_periodicity(const Box& box) const
{
  return box.pbc_x == box_at_build_.pbc_x && box.pbc_y == box_at_build_.pbc_y &&
         box.pbc_z == box_at_build_.pbc_z;
}

// Always wrap owned atoms. The packed values are used only if every partition can reuse its list.
bool MultiGPU::prepare_positions(const Box& box, bool update_image)
{
  BoxDeformation deformation{};
  bool deformed = false;
  double limit = 0.0;
  if (partitions_valid_ && same_periodicity(box)) {
    deformed = !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
    limit =
      deformed
        ? deformation.displacement_limit(box, box_at_build_, rc_ + NEIGHBOR_SKIN, NEIGHBOR_SKIN)
        : 0.5 * NEIGHBOR_SKIN;
    limit = neighbor_displacement_limit(limit, box, box_at_build_);
  }
  const bool check = limit > 0.0;

  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& data = part.exchange;
    const int n = part.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    wrap_check_and_pack<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
      n,
      box,
      deformation,
      deformed,
      limit * limit,
      part.atom.position_per_atom.data(),
      update_image ? part.atom.position_image.data() : nullptr,
      check ? data.reference.data() : nullptr,
      data.starts[4] ? data.bucket.data() : nullptr,
      part.atom.spin_per_atom.data(),
      data.send_values.data(),
      data.changed.flag());
    GPU_CHECK_KERNEL
  }
  if (!check)
    return true;
  bool rebuild = false;
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!partitions_[p].atom.number_of_atoms)
      continue;
    partitions_[p].synchronize_stream(p);
    rebuild |= partitions_[p].exchange.changed.value() != 0;
  }
  return rebuild;
}

void MultiGPU::wait_for_ghost_reads()
{
  // The thermostat waits for every nonempty receiver's stream before the next pack.
  // Empty partitions may still receive ghosts but are skipped by the reduction.
  if (integration_ == Integration::ScaleAfterThermo) {
    for (int p = 0; p < number_of_partitions_; ++p) {
      if (!partitions_[p].atom.number_of_atoms) {
        synchronize();
        break;
      }
    }
    return;
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    const auto& part = partitions_[p];
    for (const auto& block : part.exchange.ghosts) {
      if (!block.first)
        continue;
      if (!use_transfer_events && device_id(block.from) != part.device_id) {
        part.ghost_ready.synchronize();
        break;
      }
      partitions_[block.from].stream.wait(part.ghost_ready);
    }
  }
}

bool MultiGPU::update_partitions(Box& box, bool update_image)
{
  const int count = number_of_partitions_;
  const bool rebuild = prepare_positions(box, update_image);
  const size_t width = atom_->has_spin ? 6 : 3;
  if (rebuild) {
    migrate(box);
    classify(box, true);
    prepare_ghosts(width);
    for (int p = 0; p < count; ++p) {
      auto& part = partitions_[p];
      auto& data = part.exchange;
      const int outgoing = data.starts[4];
      if (!outgoing) {
        continue;
      }
      gpu_detail::Device_Guard guard(part.device_id);
      const auto stream = part.stream.get();
      const int n = part.atom.number_of_atoms;
      data.prepare_indices(n, 4, false, stream);
      ensure_capacity(data.send_metadata, outgoing);
      ensure_capacity(data.send_values, width * outgoing);
      pack_ghosts<<<(outgoing - 1) / 128 + 1, 128, 0, stream>>>(
        outgoing,
        n,
        data.order.data(),
        Owned_Input(part).ghosts(),
        data.bucket.data(),
        data.send_values.data(),
        data.send_metadata.data());
      GPU_CHECK_KERNEL
      if (use_transfer_events)
        part.send_ready.record_on_current_device(stream);
    }
    if (!use_transfer_events)
      synchronize();
  } else {
    stage_ghosts(width);
  }
  for (auto local : make_atom_range(this)) {
    const int p = local.index;
    auto& part = partitions_[p];
    auto& data = part.exchange;
    const int n = local.atom.number_of_atoms;
    if (rebuild) {
      resize_local(part);
      ensure_capacity(data.receive_values, width * (part.num_local - n));
      ensure_capacity(data.receive_metadata, part.num_local - n);
    }
    for (const auto& block : data.ghosts) {
      auto& src = partitions_[block.from].exchange;
      const size_t start = width * block.start;
      const size_t bytes = sizeof(double) * width * block.size;
      auto* dst = data.receive_values.data() + width * block.offset;
      if (use_transfer_events && rebuild && block.first)
        part.stream.wait_on_current_device(partitions_[block.from].send_ready);
      if (!rebuild && block.staged) {
        if (block.first) {
          if (use_transfer_events)
            part.communication.wait_on_current_device(src.host_ready);
          else
            src.host_ready.synchronize();
        }
        CHECK(gpuMemcpyAsync(
          dst, src.staged.data() + start, bytes, gpuMemcpyHostToDevice, part.communication.get()));
      } else {
        transfer_to_current(
          block.from,
          p,
          src.send_values.data() + start,
          dst,
          bytes,
          rebuild ? part.stream : part.communication);
      }
      if (rebuild)
        receive_block(*this, block.from, p, block, src.send_metadata, data.receive_metadata.data());
    }
    if (!part.num_local)
      continue;
    if (!rebuild && part.num_local > n) {
      data.assemble(part, rebuild, n, part.num_local, part.communication.get());
      part.ghost_ready.record_on_current_device(part.communication.get());
    }
    data.assemble(part, rebuild, 0, rebuild ? part.num_local : n, local.stream);
    if (rebuild && n) {
      MultiGPU::resize_field(data.reference, part.atom.position_per_atom.size());
      data.reference.copy_from_device_async(part.atom.position_per_atom.data(), local.stream);
      data.changed.reset_host();
      data.changed.device.fill_async(0, local.stream);
    }
  }
  if (rebuild) {
    build_neighbors(box);
    box_at_build_ = box;
    partitions_valid_ = true;
  }
  return rebuild;
}

void MultiGPU::build_neighbors(Box& box)
{
  NeighborBuild pending[max_partitions];
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    if (!part.num_local)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    const int rows = part.num_centers;
    pending[p].status = neighbor_status_.data() + p;
    part.neighbor_manager.build(
      part.num_local, rows, rc_, box, part.local_position, part.stream.get(), &pending[p]);
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& build = pending[p];
    if (!build.rows)
      continue;
    auto& part = partitions_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    if (!part.neighbor_manager.finish_build(build))
      part.neighbor_manager.build(
        part.num_local, build.rows, rc_, box, part.local_position, build.stream, &build);
  }
}

static void wait_for_source(MultiGPU& devices, int from, int to, unsigned* sources)
{
  if (!use_transfer_events || from == to || (sources[to] & (1u << from)))
    return;
  devices.partition(to).stream.wait_on_current_device(devices.partition(from).send_ready);
  sources[to] |= 1u << from;
}

static void record_receives(MultiGPU& devices, const unsigned* sources)
{
  for (int p = 0; p < devices.number_of_partitions(); ++p) {
    if (sources[p]) {
      auto& part = devices.partition(p);
      part.receive_done.record(part.stream);
    }
  }
}

static void wait_for_receivers(MultiGPU& devices, const unsigned* sources)
{
  if (!use_transfer_events) {
    devices.order_partition_streams();
    return;
  }
  const int count = devices.number_of_partitions();
  for (int p = 0; p < count; ++p)
    for (int q = 0; q < count; ++q)
      if (sources[q] & (1u << p))
        devices.partition(p).stream.wait(devices.partition(q).receive_done);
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
  if (pack) {
    const size_t local = order ? order[atom] : atom;
    dest[i] = source[planes == 1 ? local * width + component : component * n + local];
  } else {
    dest[component * n + atom] = source[i];
  }
}

template <bool pack, typename T>
static void launch_reorder(
  size_t n,
  size_t bytes,
  size_t planes,
  const int* order,
  const void* src,
  void* dst,
  gpuStream_t stream)
{
  const size_t width = bytes / sizeof(T);
  reorder_state<pack><<<(n * width + 255) / 256, 256, 0, stream>>>(
    n, width, planes, order, static_cast<const T*>(src), static_cast<T*>(dst));
  GPU_CHECK_KERNEL
}

static __global__ void pack_inner(int n, const int* order, const float* field, float* packed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    packed[i] = field[order[i]];
}

static __global__ void
add_inner_values(size_t size, size_t width, const int* order, const float* packed, float* field)
{
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size)
    field[order[i / width] * width + i % width] += packed[i];
}

template <bool add>
static void transfer_inner(MultiGPU& devices, float* const* field, size_t width)
{
  if (!devices.distributed())
    return;
  if (!width || !field)
    PRINT_INPUT_ERROR("Invalid inner ghost field.");
  const size_t limit =
    std::min(size_t(INT_MAX) * 256, std::numeric_limits<size_t>::max() / sizeof(float));
  const int count = devices.number_of_partitions();
  for (int p = 0; p < count; ++p) {
    auto& part = devices.partition(p);
    const int owned = part.atom.number_of_atoms;
    if (!owned)
      continue;
    if (!field[p] || part.num_centers < owned || width > limit / part.num_centers)
      PRINT_INPUT_ERROR("Invalid inner ghost field size.");
    auto& data = part.exchange;
    const int n = data.starts[2];
    const bool sending = add ? part.num_centers > owned : n > 0;
    if (!n && !sending)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    ensure_capacity(data.send_field, n * width);
    if (!add) {
      if (width == 1) {
        pack_inner<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
          n, data.order.data(), field[p], data.send_field.data());
        GPU_CHECK_KERNEL
      } else {
        launch_reorder<true, float>(
          n, width * sizeof(float), 1, data.order.data(), field[p], data.send_field.data(), stream);
      }
    }
    if (use_transfer_events && sending)
      part.send_ready.record_on_current_device(stream);
  }
  if (!use_transfer_events)
    devices.order_partition_streams();
  unsigned sources[MultiGPU::max_partitions] = {};
  for (int p = 0; p < count; ++p) {
    auto& part = devices.partition(p);
    const int owned = part.atom.number_of_atoms;
    if (!owned || part.num_centers == owned)
      continue;
    gpu_detail::Device_Guard guard(part.device_id, !add);
    for (const auto& block : part.exchange.ghosts) {
      if (!block.inner)
        break;
      auto& owner = devices.partition(block.from);
      gpu_detail::Device_Guard owner_guard(owner.device_id, add);
      const int from = add ? p : block.from;
      const int to = add ? block.from : p;
      wait_for_source(devices, from, to, sources);
      auto* packed = owner.exchange.send_field.data() + width * block.start;
      auto* ghost = field[p] + width * (owned + block.offset);
      const size_t size = width * block.inner;
      devices.receive(from, to, add ? ghost : packed, add ? packed : ghost, size * sizeof(float));
      if (add) {
        add_inner_values<<<(size + 255) / 256, 256, 0, owner.stream.get()>>>(
          size, width, owner.exchange.order.data() + block.start, packed, field[to]);
        GPU_CHECK_KERNEL
      }
    }
  }
  record_receives(devices, sources);
  wait_for_receivers(devices, sources);
}

void MultiGPU::exchange_inner(float* const* field, size_t width)
{
  transfer_inner<false>(*this, field, width);
}

void MultiGPU::add_inner(float* const* field, size_t width)
{
  transfer_inner<true>(*this, field, width);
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
  if (unit % 8 == 0)
    launch_reorder<pack, unsigned long long>(n, bytes, planes, order, src, dst, stream);
  else if (unit % 4 == 0)
    launch_reorder<pack, unsigned int>(n, bytes, planes, order, src, dst, stream);
  else
    launch_reorder<pack, unsigned char>(n, bytes, planes, order, src, dst, stream);
}

void MultiGPU::pack_state(int p, const void* field, size_t size, size_t bytes, size_t planes)
{
  auto& part = partitions_[p];
  const auto& order = part.exchange.order;
  const size_t n = order.size() ? order.size() : migration_[p].kept;
  if (n * bytes != size)
    PRINT_INPUT_ERROR("Per-atom state has an unexpected size.");
  auto* send = Partition::state_buffer(part.state_send, size);
  if (!n)
    return;
  if (!order.size() && planes == 1)
    part.state_send.copy_from_device_async(
      static_cast<const unsigned char*>(field), part.stream.get());
  else
    reorder_state<true>(n, bytes, planes, order.data(), field, send, part.stream.get());
}

void MultiGPU::transfer_state(
  const State_Route* route, size_t bytes, void* const* target, size_t planes)
{
  const int count = number_of_partitions_;
  order_partition_streams(route);
  for (int p = 0; p < count; ++p) {
    if (!route[p].active)
      continue;
    auto& part = partitions_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    const size_t n = route[p].count;
    auto* dst = target && planes == 1 ? static_cast<unsigned char*>(target[p])
                                      : Partition::state_buffer(part.state_receive, n * bytes);
    const size_t kept = route[p].kept * bytes;
    if (kept)
      receive(p, p, part.state_send.data() + part.state_send.size() - kept, dst, kept);
    for (int q = 0; q < count; ++q)
      receive_block(*this, q, p, route[p].incoming[q], partitions_[q].state_send, dst, bytes);
    if (planes > 1 && n)
      reorder_state<false>(n, bytes, planes, nullptr, dst, target[p], stream(p));
  }
  order_partition_streams(route);
}

namespace
{
using Index_Range = MultiGPU::Partition::Index_Range;

struct FFT_Layout {
  int axis;
  int nx;
  int ny;
  int nz;
  Index_Range planes;
  Index_Range lines;

  __host__ __device__ int plane_size() const { return nx * ny; }
  __host__ __device__ int grid_size() const { return planes.count * plane_size(); }
  __host__ __device__ int spectrum_size() const { return lines.count * nz; }
};

struct Mesh_Point {
  int center[3];
  float offset[3];
};

struct Mesh_Bounds {
  int left;
  int right;
  double squared_charge;
};

struct Mesh_Average {
  float value[6];
};
}

struct Partitioned_PPPM::Mesh {
  struct FFT {
    FFT_Layout layout;
    GPU_Vector<gpufftComplex> grid;
    GPU_Vector<gpufftComplex> spectrum;
    gpufftHandle forward_planes, forward_lines, inverse_planes, inverse_lines;

    Index_Range source(bool inverse) const { return inverse ? layout.lines : layout.planes; }
    Index_Range target(bool inverse) const { return inverse ? layout.planes : layout.lines; }
    gpufftComplex* input(bool inverse) { return inverse ? spectrum.data() : grid.data(); }
    gpufftComplex* output(bool inverse) { return inverse ? grid.data() : spectrum.data(); }

    ~FFT()
    {
      gpu_detail::Device_Guard guard(grid.device_id());
      for (auto plan : {forward_planes, forward_lines, inverse_planes, inverse_lines}) {
        if (gpufftDestroy(plan) != GPUFFT_SUCCESS)
          fprintf(stderr, "Failed to release a distributed FFT plan.\n");
      }
    }
  };

  struct Workspace {
    GPU_Vector<Mesh_Point> points;
    GPU_Vector<Mesh_Bounds> bounds;
    GPU_Vector<gpufftComplex> halo;
    GPU_Vector<double> totals;
    GPU_Event totals_ready;
  };

  PPPM::Para para = {};
  std::unique_ptr<FFT[]> fft;
  Workspace work[MultiGPU::max_partitions];
  GPU_Pinned_Vector<Mesh_Bounds> extent;
  GPU_Pinned_Vector<double> host_totals;
  int fields = 0;

  void reset_fft(MultiGPU& devices);
  void locate(MultiGPU& devices, const Box& box, const Reciprocal_Atoms& atoms, const char* label);
  void channel(MultiGPU& devices, const Reciprocal_Atoms& atoms, bool vdw);

private:
  void transform(MultiGPU& devices, bool inverse);
  void exchange(MultiGPU& devices, bool reverse, unsigned* sources);
  template <int nfields>
  void apply_mesh(MultiGPU& devices, const Reciprocal_Atoms& atoms, bool vdw, Mesh_Average average);
};

static gpufftHandle create_plan(int rank, int* dimensions, int batch, gpuStream_t stream)
{
  gpufftHandle plan;
  int distance = dimensions[0];
  if (rank == 2)
    distance *= dimensions[1];
  if (
    gpufftPlanMany(
      &plan, rank, dimensions, nullptr, 1, distance, nullptr, 1, distance, GPUFFT_C2C, batch) !=
      GPUFFT_SUCCESS ||
    gpufftSetStream(plan, stream) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Failed to prepare a distributed FFT plan.");
  return plan;
}

static void transform_data(gpufftHandle plan, gpufftComplex* values, int direction)
{
  if (gpufftExecC2C(plan, values, values, direction) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Distributed FFT failed.");
}

void Partitioned_PPPM::Mesh::reset_fft(MultiGPU& devices)
{
  const int count = devices.number_of_partitions();
  if (fft) {
    for (int p = 0; p < count; ++p)
      devices.partition(p).synchronize_stream(p);
    fft.reset();
  }
  const int* dimensions = para.K;
  const int axis = devices.partition_direction();
  if (axis < 0 || axis > 2 || fields < 1)
    PRINT_INPUT_ERROR("Invalid distributed FFT axis or batch size.");
  int elements = fields;
  for (int d = 0; d < 3; ++d) {
    if (dimensions[d] < 1 || dimensions[d] > INT_MAX / elements)
      PRINT_INPUT_ERROR("Invalid distributed FFT mesh size.");
    elements *= dimensions[d];
  }
  const int nx = dimensions[(axis + 1) % 3];
  const int ny = dimensions[(axis + 2) % 3];
  const int nz = dimensions[axis];
  if (nz < count || nx * ny < count)
    PRINT_INPUT_ERROR("The FFT mesh is too small for the GPU partitions.");
  fft = std::make_unique<FFT[]>(count);
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& w = fft[p];
    const auto stream = local.stream;
    w.layout = {
      axis,
      nx,
      ny,
      nz,
      MultiGPU::Partition::split_range(nz, p, count),
      MultiGPU::Partition::split_range(nx * ny, p, count)};
    const size_t size = std::max(w.layout.grid_size(), w.layout.spectrum_size());
    w.grid.resize(size * fields);
    w.spectrum.resize(size * fields);
    int plane[2] = {ny, nx};
    int line[1] = {nz};
    w.forward_planes = create_plan(2, plane, w.layout.planes.count, stream);
    w.forward_lines = create_plan(1, line, w.layout.lines.count, stream);
    w.inverse_planes = create_plan(2, plane, fields * w.layout.planes.count, stream);
    w.inverse_lines = create_plan(1, line, fields * w.layout.lines.count, stream);
  }
}

static __global__ void unpack_transpose(
  const gpufftComplex* input,
  gpufftComplex* output,
  int rows,
  int columns,
  int stride,
  int tiles_x,
  int tiles_y,
  int tiles)
{
  __shared__ gpufftComplex tile[32][33];
  for (int i = blockIdx.x; i < tiles; i += gridDim.x) {
    const int x = i % tiles_x * 32;
    const int y = i / tiles_x % tiles_y * 32;
    const int batch = i / (tiles_x * tiles_y);
    for (int j = threadIdx.y; j < 32; j += 8) {
      if (x + threadIdx.x < columns && y + j < rows)
        tile[j][threadIdx.x] = input[(batch * rows + y + j) * columns + x + threadIdx.x];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += 8) {
      if (y + threadIdx.x < rows && x + j < columns)
        output[(batch * columns + x + j) * stride + y + threadIdx.x] = tile[threadIdx.x][j];
    }
    __syncthreads();
  }
}

void Partitioned_PPPM::Mesh::transform(MultiGPU& devices, bool inverse)
{
  const int batch = inverse ? fields : 1;
  const int direction = inverse ? GPUFFT_INVERSE : GPUFFT_FORWARD;
  const int count = devices.number_of_partitions();
  const auto& layout = fft[0].layout;
  const int rows = inverse ? layout.plane_size() : layout.nz;
  const int columns = inverse ? layout.nz : layout.plane_size();
  const size_t bytes = sizeof(gpufftComplex);
  const auto partitions = make_atom_range(&devices);
  for (auto local : partitions) {
    auto& w = fft[local.index];
    auto* input = w.input(inverse);
    auto* output = w.output(inverse);
    transform_data(inverse ? w.inverse_lines : w.forward_planes, input, direction);
    const int height = batch * w.source(inverse).count;
    for (int q = 0; q < count; ++q) {
      const auto to = fft[q].target(inverse);
      CHECK(gpuMemcpy2DAsync(
        output + to.begin * height,
        to.count * bytes,
        input + to.begin,
        columns * bytes,
        to.count * bytes,
        height,
        gpuMemcpyDeviceToDevice,
        local.stream));
    }
  }
  devices.order_partition_streams();
  for (auto local : partitions) {
    const int q = local.index;
    auto& w = fft[q];
    const auto to = w.target(inverse);
    auto* input = w.input(inverse);
    for (int p = 0; p < count; ++p) {
      const auto from = fft[p].source(inverse);
      devices.receive(
        p,
        q,
        fft[p].output(inverse) + to.begin * from.count * batch,
        input + from.begin * to.count * batch,
        bytes * batch * from.count * to.count);
    }
  }
  devices.order_partition_streams();
  for (auto local : partitions) {
    const int q = local.index;
    auto& w = fft[q];
    const auto to = w.target(inverse);
    auto* input = w.input(inverse);
    auto* output = w.output(inverse);
    const int tiles_x = (to.count + 31) / 32;
    for (int p = 0; p < count; ++p) {
      const auto from = fft[p].source(inverse);
      const int tiles_y = (from.count + 31) / 32;
      const int tiles = tiles_x * tiles_y * batch;
      unpack_transpose<<<std::min(tiles, 65535), dim3(32, 8), 0, local.stream>>>(
        input + from.begin * to.count * batch,
        output + from.begin,
        from.count,
        to.count,
        rows,
        tiles_x,
        tiles_y,
        tiles);
      GPU_CHECK_KERNEL
    }
    transform_data(inverse ? w.inverse_planes : w.forward_lines, output, direction);
  }
}

static __global__ void locate_points(
  int n,
  Box box,
  FFT_Layout layout,
  const double* position,
  const float* charge,
  Mesh_Point* points,
  Mesh_Bounds* bounds,
  Neighbor_Error* error)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  Mesh_Point point;
  for (int d = 0; d < 3; ++d) {
    const double* h = box.cpu_h + 9 + 3 * d;
    double f = h[0] * position[i] + h[1] * position[n + i] + h[2] * position[2 * n + i];
    if (!isfinite(f)) {
      error->record(Neighbor_Error::Position, i, 0, 0);
      return;
    }
    f -= floor(f);
    const int size =
      d == layout.axis ? layout.nz : (d == (layout.axis + 1) % 3 ? layout.nx : layout.ny);
    const float s = f * size;
    point.center[d] = static_cast<int>(s + 0.5f);
    point.offset[d] = s - point.center[d];
  }

  int z = point.center[layout.axis] - layout.planes.begin;
  if (z < 0)
    z += layout.nz;
  if (2 * z > layout.nz + layout.planes.count)
    z -= layout.nz;
  point.center[layout.axis] = z;
  points[i] = point;
  if (z < 2)
    atomicMax(&bounds->left, 2 - z);
  if (z + 3 > layout.planes.count)
    atomicMax(&bounds->right, z + 3 - layout.planes.count);
  if (charge)
    atomicAdd(&bounds->squared_charge, double(charge[i]) * charge[i]);
}

static __global__ void add_planes(int n, const gpufftComplex* incoming, gpufftComplex* grid)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    grid[i].x += incoming[i].x;
}

template <int fields>
static __global__ void mesh_values(
  int n,
  FFT_Layout layout,
  Mesh_Bounds bounds,
  const Mesh_Point* points,
  gpufftComplex* grid,
  gpufftComplex* halo,
  const float* source_field,
  float* D,
  double* potential,
  double* force,
  double* virial,
  bool vdw,
  float alpha,
  Mesh_Average average)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const Mesh_Point point = points[i];
  const float source = source_field[i];
  const int axis = layout.axis;
  const int x = (axis + 1) % 3;
  const int y = (axis + 2) % 3;
  const int planes = layout.planes.count;
  const int halo_size = (bounds.left + bounds.right) * layout.plane_size();
  float weight[3][5];
  pppm_weights(point.offset[0], point.offset[1], point.offset[2], weight[0], weight[1], weight[2]);
  int offset[3][5];
  for (int j = 0; j < 5; ++j) {
    offset[x][j] = get_index_within_mesh(layout.nx, point.center[x] + j - 2);
    offset[y][j] = get_index_within_mesh(layout.ny, point.center[y] + j - 2) * layout.nx;
    int z = point.center[axis] + j - 2;
    if (z < 0)
      z += planes + bounds.left;
    else if (z >= planes)
      z += bounds.left;
    offset[axis][j] = z * layout.plane_size();
  }
  float values[10] = {};
  for (int j = 0; j < 5; ++j) {
    for (int k = 0; k < 5; ++k) {
      for (int l = 0; l < 5; ++l) {
        const float W = weight[0][j] * weight[1][k] * weight[2][l];
        const int node = offset[0][j] + offset[1][k] + offset[2][l];
        const bool local = node < layout.grid_size();
        auto* data = local ? grid + node : halo + (node - layout.grid_size());
        if (fields == 0) {
          atomicAdd(&data->x, source * W);
        } else {
          const int stride = local ? layout.grid_size() : halo_size;
          for (int m = 0; m < fields; ++m)
            values[m] += W * data[m * stride].x;
        }
      }
    }
  }
  if (fields == 0)
    return;

  const float prefactor = vdw ? 1.0f : K_C_SP;
  pppm_add_fields<fields == 10>(i, n, prefactor, source, values, D, force, virial, potential);
  if (fields == 4) {
    for (int d = 0; d < 6; ++d)
      pppm_add_virial(i, n, d, average.value[d], virial);
  }
  if (vdw)
    pppm_add_vdw_self(alpha, source, D[i], potential[i]);
}

template <bool per_atom>
static __global__ void
evaluate_modes(PPPM::Para para, FFT_Layout layout, bool vdw, gpufftComplex* mesh, double* totals)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = layout.spectrum_size();
  const int t = threadIdx.x;
  __shared__ double sum[6][128];
  if (!per_atom) {
    for (int d = 0; d < 6; ++d)
      sum[d][t] = 0.0;
  }
  if (i < n) {
    const int line = layout.lines.begin + i / layout.nz;
    int k[3];
    k[(layout.axis + 1) % 3] = line % layout.nx;
    k[(layout.axis + 2) % 3] = line / layout.nx;
    k[layout.axis] = i % layout.nz;
    DispersionMode dispersion;
    const auto mode = pppm_mode(para, k[0], k[1], k[2], vdw ? &dispersion : nullptr, !vdw);
    const float x = mode.kx;
    const float y = mode.ky;
    const float z = mode.kz;
    const float ksq = x * x + y * y + z * z;
    const float G = vdw ? dispersion.G : mode.G;
    const float H = vdw ? dispersion.H : pppm_charge_H(para.alpha_factor, G, ksq);
    const gpufftComplex S = mesh[i];
    mesh[i] = {S.x * G, S.y * G};
    mesh[i + n] = {S.y * x * G, -S.x * x * G};
    mesh[i + 2 * n] = {S.y * y * G, -S.x * y * G};
    mesh[i + 3 * n] = {S.y * z * G, -S.x * z * G};
    float B[6];
    pppm_virial_components(G, H, x, y, z, B);
    if (per_atom) {
      for (int d = 0; d < 6; ++d)
        mesh[i + (4 + d) * n] = {B[d] * S.x, B[d] * S.y};
    } else {
      const float ss = S.x * S.x + S.y * S.y;
      for (int d = 0; d < 6; ++d)
        sum[d][t] = B[d] * ss;
    }
  }
  if (!per_atom) {
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
      if (t < step) {
        for (int d = 0; d < 6; ++d)
          sum[d][t] += sum[d][t + step];
      }
      __syncthreads();
    }
    if (t < 6)
      atomicAdd(totals + t, sum[t][0]);
  }
}

void Partitioned_PPPM::Mesh::locate(
  MultiGPU& devices, const Box& box, const Reciprocal_Atoms& atoms, const char* label)
{
  const int count = devices.number_of_partitions();
  if (!extent.size())
    extent.resize(count);
  if (fields == 4 && !host_totals.size())
    host_totals.resize(6 * count);
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& w = work[p];
    const int n = local.atom.number_of_atoms;
    const auto stream = local.stream;
    if (!w.bounds.size())
      w.bounds.resize(1);
    if (fields == 4 && !w.totals.size()) {
      w.totals.resize(6);
      w.totals_ready.create(devices.device_id(p));
    }
    CHECK(gpuMemsetAsync(w.bounds.data(), 0, sizeof(Mesh_Bounds), stream));
    if (n) {
      if (w.points.size() < static_cast<size_t>(n))
        w.points.resize(n);
      locate_points<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        box,
        fft[p].layout,
        local.atom.position_per_atom.data(),
        label ? atoms.charge[p] : nullptr,
        w.points.data(),
        w.bounds.data(),
        devices.partition(p).mapped_error);
      GPU_CHECK_KERNEL
    }
    w.bounds.copy_to_host_async(extent.data() + p, stream);
  }
  double squared_charge = 0.0;
  for (int p = 0; p < count; ++p) {
    auto& w = work[p];
    devices.partition(p).synchronize_stream(p);
    squared_charge += extent[p].squared_charge;
    const size_t size =
      static_cast<size_t>(extent[p].left + extent[p].right) * fft[p].layout.plane_size() * fields;
    if (w.halo.size() < size) {
      gpu_detail::Device_Guard guard(devices.device_id(p));
      w.halo.resize(size);
    }
  }
  if (label)
    para.print_force_error(devices.number_of_atoms(), box, squared_charge, label);
}

void Partitioned_PPPM::Mesh::exchange(MultiGPU& devices, bool reverse, unsigned* sources)
{
  const int count = devices.number_of_partitions();
  std::fill_n(sources, count, 0u);
  if (!use_transfer_events)
    devices.order_partition_streams();
  else if (reverse)
    for (int p = 0; p < count; ++p)
      devices.partition(p).send_ready.record(devices.stream(p));
  for (int p = 0; p < count; ++p) {
    const auto& layout = fft[p].layout;
    const auto& bounds = extent[p];
    const int layers = bounds.left + bounds.right;
    const int plane = layout.plane_size();
    for (int slot = 0; slot < layers;) {
      const bool left = slot < bounds.left;
      const int remaining = (left ? bounds.left : layers) - slot;
      const int index = layout.planes.begin + (left ? 0 : layout.planes.count) + slot - bounds.left;
      const int global = (index + layout.nz) % layout.nz;
      const int q = get_owner(global, layout.nz, count);
      const auto& owner = fft[q].layout;
      const int first = global - owner.planes.begin;
      const int planes = std::min(remaining, owner.planes.count - first);
      auto* halo = work[p].halo.data() + slot * plane;
      auto* grid = fft[q].grid.data() + first * plane;
      const int n = planes * plane;
      const size_t bytes = sizeof(gpufftComplex) * n;
      gpu_detail::Device_Guard guard(devices.device_id(reverse ? p : q));
      if (reverse) {
        wait_for_source(devices, q, p, sources);
        for (int m = 0; m < fields; ++m)
          devices.receive(q, p, grid + m * owner.grid_size(), halo + m * layers * plane, bytes);
      } else {
        wait_for_source(devices, p, q, sources);
        auto* incoming = fft[q].spectrum.data();
        devices.receive(p, q, halo, incoming, bytes);
        add_planes<<<(n - 1) / 128 + 1, 128, 0, devices.stream(q)>>>(n, incoming, grid);
        GPU_CHECK_KERNEL
      }
      slot += planes;
    }
  }
}

template <int nfields>
void Partitioned_PPPM::Mesh::apply_mesh(
  MultiGPU& devices, const Reciprocal_Atoms& atoms, bool vdw, Mesh_Average average)
{
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const auto stream = local.stream;
    const auto& layout = fft[p].layout;
    auto& w = work[p];
    const int n = local.atom.number_of_atoms;
    const size_t halo = static_cast<size_t>(extent[p].left + extent[p].right) * layout.plane_size();
    if (nfields == 0) {
      CHECK(
        gpuMemsetAsync(fft[p].grid.data(), 0, sizeof(gpufftComplex) * layout.grid_size(), stream));
      if (halo)
        CHECK(gpuMemsetAsync(w.halo.data(), 0, sizeof(gpufftComplex) * halo, stream));
    }
    if (n) {
      mesh_values<nfields><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft[p].grid.data(),
        w.halo.data(),
        vdw ? atoms.C6[p] : atoms.charge[p],
        vdw ? atoms.D_C6[p] : atoms.D_real[p],
        local.atom.potential_per_atom.data(),
        local.atom.force_per_atom.data(),
        local.atom.virial_per_atom.data(),
        vdw,
        para.alpha,
        average);
      GPU_CHECK_KERNEL
    }
    if (nfields == 0 && use_transfer_events && halo)
      devices.partition(p).send_ready.record_on_current_device(stream);
  }
}

void Partitioned_PPPM::Mesh::channel(MultiGPU& devices, const Reciprocal_Atoms& atoms, bool vdw)
{
  const int count = devices.number_of_partitions();
  apply_mesh<0>(devices, atoms, vdw, {});
  unsigned sources[MultiGPU::max_partitions];
  exchange(devices, false, sources);
  transform(devices, false);
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const auto stream = local.stream;
    const auto& layout = fft[p].layout;
    const int blocks = (layout.spectrum_size() - 1) / 128 + 1;
    auto& w = work[p];
    if (fields == 10) {
      evaluate_modes<true>
        <<<blocks, 128, 0, stream>>>(para, layout, vdw, fft[p].spectrum.data(), nullptr);
    } else {
      w.totals.fill_async(0.0, stream);
      evaluate_modes<false>
        <<<blocks, 128, 0, stream>>>(para, layout, vdw, fft[p].spectrum.data(), w.totals.data());
    }
    GPU_CHECK_KERNEL
    if (fields == 4) {
      w.totals.copy_to_host_async(host_totals.data() + 6 * p, stream);
      w.totals_ready.record_on_current_device(stream);
    }
  }
  transform(devices, true);
  exchange(devices, true, sources);
  record_receives(devices, sources);
  Mesh_Average average = {};
  if (fields == 4) {
    double sum[6] = {};
    for (int p = 0; p < count; ++p) {
      work[p].totals_ready.synchronize();
      for (int d = 0; d < 6; ++d)
        sum[d] += host_totals[6 * p + d];
    }
    const float scale = (vdw ? 1.0f : K_C_SP) / devices.number_of_atoms();
    for (int d = 0; d < 6; ++d)
      average.value[d] = scale * sum[d];
  }
  if (fields == 10)
    apply_mesh<10>(devices, atoms, vdw, average);
  else
    apply_mesh<4>(devices, atoms, vdw, average);
  wait_for_receivers(devices, sources);
}

Partitioned_PPPM::Partitioned_PPPM() = default;

Partitioned_PPPM::~Partitioned_PPPM() = default;

void Partitioned_PPPM::compute(
  MultiGPU& devices,
  const Box& box,
  const Reciprocal_Atoms& atoms,
  float alpha,
  bool need_peratom_virial,
  double mesh_spacing,
  bool has_charge,
  bool has_vdw)
{
  if (!mesh_)
    mesh_.reset(new Mesh);
  auto& mesh = *mesh_;
  const bool first = !mesh.fft;
  const int fields = need_peratom_virial ? 10 : 4;
  mesh.para.alpha = alpha;
  mesh.para.alpha_factor = 0.25f / (alpha * alpha);
  if (mesh.para.update_mesh(box, mesh_spacing) || fields != mesh.fields) {
    mesh.fields = fields;
    mesh.reset_fft(devices);
  }
  if (first)
    mesh.para.print_mesh(
      box, mesh_spacing, has_vdw ? (has_charge ? "PPPM charge-vdW" : "PPPM vdW") : "PPPM");
  mesh.locate(
    devices, box, atoms, first && has_charge ? (has_vdw ? "PPPM charge" : "PPPM") : nullptr);
  if (has_charge)
    mesh.channel(devices, atoms, false);
  if (has_vdw)
    mesh.channel(devices, atoms, true);
}
