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

#include "force/force.cuh"
#include "force/long_range/pppm_kernels.cuh"
#include "force/molecular/input.cuh"
#include "force/molecular/molecular.cuh"
#include "force/neighbor.cuh"
#include "force/nep/nep.cuh"
#include "force/nep/nep_model.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "force/nep_charge/data.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/nep_spin/nep_spin.cuh"
#include "force/nep_spin/runtime.cuh"
#include "force/single_potential.cuh"
#include "integrate/thermo.cuh"
#include "measure/action.cuh"
#include "measure/sample.cuh"
#include "model/box.cuh"
#include "model/local_atoms.cuh"
#include "model/read_xyz.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <utility>
#ifndef USE_HIP
#include <cufft.h>
#endif

#ifdef USE_HIP
static constexpr bool use_transfer_events = false;
#else
static constexpr bool use_transfer_events = true;
#endif

struct MultiGPU::Partition {
  int device_id = -1;
  GPU_Stream stream;
  GPU_Stream communication;
  GPU_Event ghost_ready;
  GPU_Event send_ready;
  GPU_Event receive_done;
  GPU_Vector<Neighbor_Error> neighbor_error;
  GPU_Pinned_Vector<Neighbor_Error> host_neighbor_error;
  GPU_Pinned_Vector<Neighbor_Error> mapped_neighbor_error;
  Neighbor_Error* mapped_error = nullptr;

  Atom atom;
  std::vector<Group> group;
  Thermo thermo_calculator;
  std::vector<int> cpu_global_id;
  GPU_Vector<int> global_id;
  int num_centers = 0;
  int num_local = 0;
  GPU_Vector<double> local_position;
  GPU_Vector<double> local_spin;
  GPU_Vector<int> local_type;
  GPU_Vector<int> local_id;
  NeighborManager neighbor_manager;
  GPU_Pinned_Vector<unsigned char> readback;

  template <typename T>
  void begin_readback(GPU_Vector<T>& source);

  template <typename T>
  const T* finish_readback(GPU_Vector<T>& source, std::vector<T>& scratch);

  Force_Domain force_domain(const Box& box);

  void check_neighbor_error(int p) const;
  void synchronize_stream(int p) const;
};

struct MultiGPU::Staging_Buffer {
  GPU_Pinned_Vector<unsigned char> host;
  GPU_Event staged[max_partitions];
  GPU_Event copied[max_partitions];
  int receiver = -1;
};

namespace
{
struct MigratingAtom {
  double position[3];
  double velocity[3];
  double mass;
  int image[3];
  int type;
  int id;
  float charge;
};
}

struct MultiGPU::Exchange {
  struct Ghost_Block {
    int from, start, offset, size, inner;
    bool staged, first;
  };
  std::vector<Ghost_Block> ghosts;
  bool stage[2] = {};
  GPU_Exclusive_Scan scan;
  GPU_Vector<double> reference;
  GPU_Vector<int> changed;
  GPU_Vector<int> count;
  GPU_Vector<int> bucket;
  GPU_Vector<int> index;
  GPU_Vector<int> offset;
  GPU_Vector<int> order;
  GPU_Vector<MigratingAtom> send;
  GPU_Vector<MigratingAtom> receive;
  GPU_Pinned_Vector<double> staged;
  GPU_Event host_ready;
  GPU_Vector<double> send_values;
  GPU_Vector<double> receive_values;
  GPU_Vector<int2> send_metadata;
  GPU_Vector<int2> receive_metadata;
  GPU_Vector<float> send_field;
  int starts[max_partitions + 1] = {};
  int size(int k) const { return starts[k + 1] - starts[k]; }
  std::vector<int> moved;

  void select_atoms(int n, int k, int start, gpuStream_t stream);
  void prepare_indices(int n, int buckets, bool keep_local, gpuStream_t stream);
  void assemble(Partition& part, bool rebuild, int first, int end, gpuStream_t stream);
};

int MultiGPU::global_id(int p, int i) const { return partitions_[p].cpu_global_id[i]; }

int MultiGPU::device_id(int p) const { return partitions_[p].device_id; }

gpuStream_t MultiGPU::stream(int p) const { return partitions_[p].stream.get(); }

Atom& MultiGPU::local_atom(int p) { return partitions_[p].atom; }

MultiGPU::Partition& MultiGPU::partition(int p) { return partitions_[p]; }

GPU_Vector<double>& MultiGPU::local_position(int p) { return partitions_[p].local_position; }

void MultiGPU::receive(int from, int to, const void* src, void* dst, size_t bytes)
{
  transfer_to_current(from, to, src, dst, bytes, partitions_[to].stream);
}

Local_Atoms::Local_Atoms(MultiGPU::Partition& part, int p)
  : guard(part.device_id),
    atom(part.atom),
    stream(part.stream.get()),
    global_id(part.global_id.data()),
    index(p),
    groups_(&part.group)
{
}

Structure_Data Structure_Data::Partition::bind(const MultiGPU::Partition& local)
{
  groups = &local.group;
  global_ids = &local.cpu_global_id;
  cells.candidates = candidate_list(local.neighbor_manager, local.num_centers);
  cells.global_id = local.local_id.data();
  return {local.local_type, local.local_position, cells, local.atom.number_of_atoms, nullptr, this};
}

template <typename T>
void MultiGPU::Partition::begin_readback(GPU_Vector<T>& source)
{
  constexpr size_t limit = 32 * 1024 * 1024;
  const size_t bytes = source.size() * sizeof(T);
  if (bytes > limit)
    return;
  if (bytes > readback.size())
    readback.resize(std::min(bytes + bytes / 8, limit));
  source.copy_to_host_async(reinterpret_cast<T*>(readback.data()), stream.get());
}

template <typename T>
const T* MultiGPU::Partition::finish_readback(GPU_Vector<T>& source, std::vector<T>& scratch)
{
  CHECK(gpuStreamSynchronize(stream.get()));
  if (source.size() * sizeof(T) <= readback.size())
    return reinterpret_cast<const T*>(readback.data());
  scratch.resize(source.size());
  source.copy_to_host(scratch.data());
  return scratch.data();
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
    mapped_error);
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

MultiGPU::MultiGPU() = default;

MultiGPU::~MultiGPU()
{
  synchronize();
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
  if (!transfer_ready_[0].get()) {
    for (int p = 0; p < number_of_partitions_; ++p)
      transfer_ready_[p].create(device_id(p));
  }
  gpu_detail::Device_Guard guard(device_id(0));
  auto& first = partitions_[0].stream;
  for (int p = 1; p < number_of_partitions_; ++p) {
    transfer_ready_[p].record(partitions_[p].stream);
    first.wait_on_current_device(transfer_ready_[p]);
  }
  transfer_ready_[0].record_on_current_device(first.get());
  for (int p = 1; p < number_of_partitions_; ++p)
    partitions_[p].stream.wait(transfer_ready_[0]);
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

static void update_partition_groups(MultiGPU::Partition& part, const std::vector<Group>& group)
{
  const auto& ids = part.cpu_global_id;
  part.group.resize(group.size());
  for (size_t m = 0; m < group.size(); ++m) {
    auto& local = part.group[m];
    local.number = group[m].number;
    local.cpu_label.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i)
      local.cpu_label[i] = group[m].cpu_label[ids[i]];
    local.update();
  }
}

static void initialize_partition(
  MultiGPU::Partition& part,
  const Atom& atom,
  const std::vector<Group>& group,
  GPU_Vector<double>& thermo)
{
  const size_t N = atom.number_of_atoms;
  const int n = static_cast<int>(part.cpu_global_id.size());
  if (n > INT_MAX / 9) {
    PRINT_INPUT_ERROR("Too many atoms in one GPU partition.");
  }
  Atom& local = part.atom;
  local.number_of_atoms = n;
  local.type_symbols = atom.type_symbols;
  update_partition_groups(part, group);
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

  gpu_detail::Device_Guard guard(part.device_id);
  part.stream.create(part.device_id);
  part.communication.create(part.device_id);
  part.ghost_ready.create(part.device_id);
  if (use_transfer_events) {
    part.send_ready.create(part.device_id);
    part.receive_done.create(part.device_id);
  }
  allocate_memory_gpu(part.group, local, thermo);
  local.position_image.resize(3 * n, 0);
  part.global_id.resize(n);
  part.global_id.copy_from_host(part.cpu_global_id.data());
  CHECK(gpuStreamSynchronize(nullptr));

  std::vector<int>().swap(local.cpu_type);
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
    exchanges_.reset(new Exchange[partitions]);
    host_counts_.resize(max_partitions * partitions);
    neighbor_status_.resize(partitions);
    changed_.resize(partitions);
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
      if (bin - static_cast<long long>(p) * bins / count < 2)
        ++centers[(p + count - 1) % count];
      else if (static_cast<long long>(p + 1) * bins / count - bin <= 2)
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
    initialize_partition(part, atom, group, local_thermo_[p]);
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

void MultiGPU::Exchange::select_atoms(int n, int k, int start, gpuStream_t stream)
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
    auto& data = exchanges_[p];
    for (int k = 0; k < buckets; ++k) {
      data.starts[k + 1] = data.starts[k] + host_counts_[p * max_partitions + k];
    }
  }
}

void MultiGPU::Exchange::prepare_indices(int n, int buckets, bool keep_local, gpuStream_t stream)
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
  MigratingAtom* send)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int j = order ? order[i] : i;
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
  const MigratingAtom* local,
  const MigratingAtom* incoming,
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
    MultiGPU::resize_field(part.global_id, n);
    MultiGPU::resize_field(atom.type, n);
    MultiGPU::resize_field(atom.mass, n);
    MultiGPU::resize_field(atom.charge, n);
    MultiGPU::resize_field(atom.position_per_atom, 3 * n);
    MultiGPU::resize_field(atom.velocity_per_atom, 3 * n);
    MultiGPU::resize_field(atom.position_image, 3 * n);
    MultiGPU::resize_field(atom.potential_per_atom, n);
    MultiGPU::resize_field(atom.force_per_atom, 3 * n);
    MultiGPU::resize_field(atom.virial_per_atom, 9 * n);
    if (atom.has_spin) {
      MultiGPU::resize_field(atom.spin_per_atom, 3 * n);
      MultiGPU::resize_field(atom.spin_velocity_per_atom, 3 * n);
      MultiGPU::resize_field(atom.mforce_per_atom, 3 * n);
    }
  }
}

void MultiGPU::update_metadata()
{
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& moved = exchanges_[p].moved;
    if (moved.empty())
      continue;
    auto& ids = partitions_[p].cpu_global_id;
    for (int& index : moved) {
      const int id = ids[index];
      ids[index] = -1;
      index = id;
    }
    ids.erase(std::remove(ids.begin(), ids.end(), -1), ids.end());
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    const auto& route = migration_[p];
    if (!route.active)
      continue;
    auto& part = partitions_[p];
    auto& ids = part.cpu_global_id;
    if (ids.size() != size_t(route.kept))
      PRINT_INPUT_ERROR("Invalid migration of global atom indices.");
    ids.resize(route.count);
    for (int q = 0; q < number_of_partitions_; ++q) {
      const auto& block = route.incoming[q];
      if (block.size)
        std::copy_n(
          exchanges_[q].moved.data() + block.start, block.size, ids.data() + block.offset);
    }
    update_partition_groups(part, *group_);
    gpu_detail::Device_Guard guard(part.device_id);
    for (auto& g : part.group) {
      MultiGPU::resize_field(g.label, g.cpu_label.size());
      MultiGPU::resize_field(g.contents, g.cpu_contents.size());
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
  classify(box, false);
  int total_moved = 0;
  for (int p = 0; p < count; ++p)
    total_moved += exchanges_[p].starts[count];
  if (!total_moved)
    return;

  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    auto& route = migration_[p];
    const auto& atom = part.atom;
    const int n = atom.number_of_atoms;
    const int outgoing = data.starts[count];
    data.moved.resize(outgoing);
    route.kept = n - outgoing;
    route.count = route.kept;
    for (int q = 0; q < count; ++q) {
      const auto& src = exchanges_[q];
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
      std::swap(route.pack, data.order);
      route.pack.copy_to_host_async(data.moved.data(), outgoing, stream);
    } else {
      route.pack.resize_reuse(0);
    }
    if (n) {
      ensure_capacity(data.send, n);
      pack_atoms<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        route.pack.data(),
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
    auto& data = exchanges_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    const int kept = route.kept;
    for (int q = 0; q < count; ++q) {
      const auto& block = route.incoming[q];
      if (!block.size)
        continue;
      const auto& src = exchanges_[q];
      const int offset = block.offset - kept;
      receive(
        q,
        p,
        src.send.data() + block.start,
        data.receive.data() + offset,
        sizeof(MigratingAtom) * block.size);
      if (part.atom.has_spin)
        receive(
          q,
          p,
          src.send_values.data() + 6 * block.start,
          data.receive_values.data() + 6 * offset,
          6 * sizeof(double) * block.size);
    }
    const int outgoing = data.starts[count];
    const int n = route.count;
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
  int* send_index,
  double* values,
  int2* metadata)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    const int j = order[i];
    send_index[j] = i;
    metadata[i] = make_int2(type[j], id[j]);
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
  const double* values,
  const int2* metadata,
  double* local_spin,
  int* local_id,
  int* local_type,
  double* local_position)
{
  const int i = first + blockIdx.x * blockDim.x + threadIdx.x;
  if (i < end) {
    const int j = i - owned;
    const size_t offset = i < owned ? 0 : size_t(j) * (local_spin ? 6 : 3);
    if (local_id) {
      local_id[i] = i < owned ? id[i] : metadata[j].y;
      local_type[i] = i < owned ? type[i] : metadata[j].x;
    }
    for (int d = 0; d < 3; ++d) {
      local_position[i + d * local] = i < owned ? position[i + d * owned] : values[offset + d];
      if (local_spin)
        local_spin[i + d * local] = i < owned ? spin[i + d * owned] : values[offset + d + 3];
    }
  }
}

void MultiGPU::Exchange::assemble(
  Partition& part, bool rebuild, int first, int end, gpuStream_t stream)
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
    receive_values.data(),
    receive_metadata.data(),
    part.local_spin.data(),
    rebuild ? part.local_id.data() : nullptr,
    part.local_type.data(),
    part.local_position.data());
  GPU_CHECK_KERNEL
}

void MultiGPU::prepare_ghosts(size_t width)
{
  const int count = number_of_partitions_;
  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& ghosts = exchanges_[p].ghosts;
    ghosts.clear();
    part.num_centers = part.num_local = part.atom.number_of_atoms;
    const int adjacent[] = {(p + 1) % count, (p + count - 1) % count};
    for (int k = 0; k < (count == 2 ? 1 : 4); ++k) {
      const int q = adjacent[k % 2];
      auto& src = exchanges_[q];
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
    auto& data = exchanges_[p];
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

bool MultiGPU::same_periodicity(const Box& box) const
{
  return box.pbc_x == box_at_build_.pbc_x && box.pbc_y == box_at_build_.pbc_y &&
         box.pbc_z == box_at_build_.pbc_z;
}

bool MultiGPU::needs_rebuild(const Box& box)
{
  if (!partitions_valid_ || !same_periodicity(box))
    return true;
  const bool deformed = !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
  BoxDeformation deformation{};
  double limit =
    deformed
      ? deformation.displacement_limit(box, box_at_build_, rc_ + NEIGHBOR_SKIN, NEIGHBOR_SKIN)
      : 0.5 * NEIGHBOR_SKIN;
  limit = neighbor_displacement_limit(limit, box, box_at_build_);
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
  return any_partition_changed();
}

bool MultiGPU::any_partition_changed()
{
  bool rebuild = false;
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!partitions_[p].atom.number_of_atoms)
      continue;
    partitions_[p].synchronize_stream(p);
    if (changed_[p])
      rebuild = true;
  }
  return rebuild;
}

void MultiGPU::wait_for_ghost_reads()
{
  for (int p = 0; p < number_of_partitions_; ++p)
    for (const auto& block : exchanges_[p].ghosts)
      if (block.first)
        partitions_[block.from].stream.wait(partitions_[p].ghost_ready);
}

bool MultiGPU::update_partitions(Box& box)
{
  const int count = number_of_partitions_;
  const bool rebuild = needs_rebuild(box);
  const size_t width = atom_->has_spin ? 6 : 3;
  if (rebuild) {
    migrate(box);
    classify(box, true);
    prepare_ghosts(width);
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
      data.prepare_indices(n, 4, false, stream);
      ensure_capacity(data.send_metadata, outgoing);
      ensure_capacity(data.send_values, width * outgoing);
      pack_ghosts<<<(outgoing - 1) / 128 + 1, 128, 0, stream>>>(
        outgoing,
        n,
        data.order.data(),
        part.global_id.data(),
        part.atom.type.data(),
        part.atom.position_per_atom.data(),
        part.atom.spin_per_atom.data(),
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
  for (int p = 0; p < count; ++p) {
    auto& part = partitions_[p];
    auto& data = exchanges_[p];
    const int n = part.atom.number_of_atoms;
    gpu_detail::Device_Guard guard(part.device_id);
    if (rebuild) {
      resize_local(part);
      ensure_capacity(data.receive_values, width * (part.num_local - n));
      ensure_capacity(data.receive_metadata, part.num_local - n);
    }
    for (const auto& block : data.ghosts) {
      auto& src = exchanges_[block.from];
      const size_t start = width * block.start;
      const size_t bytes = sizeof(double) * width * block.size;
      auto* dst = data.receive_values.data() + width * block.offset;
      if (use_transfer_events && rebuild && block.first)
        part.stream.wait_on_current_device(partitions_[block.from].send_ready);
      if (!rebuild && block.staged) {
        if (block.first)
          part.communication.wait_on_current_device(src.host_ready);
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
        receive(
          block.from,
          p,
          src.send_metadata.data() + block.start,
          data.receive_metadata.data() + block.offset,
          sizeof(int2) * block.size);
    }
    if (part.num_local == 0) {
      continue;
    }
    const auto stream = part.stream.get();
    if (!rebuild && part.num_local > n) {
      data.assemble(part, rebuild, n, part.num_local, part.communication.get());
      part.ghost_ready.record_on_current_device(part.communication.get());
    }
    data.assemble(part, rebuild, 0, rebuild ? part.num_local : n, stream);
    if (rebuild && n) {
      MultiGPU::resize_field(data.reference, part.atom.position_per_atom.size());
      data.reference.copy_from_device_async(part.atom.position_per_atom.data(), stream);
      if (!data.changed.size())
        data.changed.resize(1);
      data.changed.fill_async(0, stream);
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
    if (use_transfer_events)
      partitions_[p].send_ready.record_on_current_device(stream(p));
  }
  if (!use_transfer_events)
    order_partition_streams();
  unsigned sources[max_partitions] = {};
  for (int p = 0; p < count; ++p) {
    const int n = local_atom(p).number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(device_id(p));
    for (const auto& block : exchanges_[p].ghosts) {
      if (!block.inner)
        break;
      wait_for_source(*this, block.from, p, sources);
      receive(
        block.from,
        p,
        exchanges_[block.from].send_field.data() + block.start,
        field[p] + n + block.offset,
        sizeof(float) * block.inner);
    }
  }
  record_receives(*this, sources);
  wait_for_receivers(*this, sources);
}

void MultiGPU::enable_unwrapped_position()
{
  if (unwrapped_enabled_)
    return;
  synchronize();
  for (int p = 0; p < number_of_partitions_; ++p) {
    gpu_detail::Device_Guard guard(device_id(p));
    local_atom(p).enable_unwrapped_position();
  }
  synchronize();
  unwrapped_enabled_ = true;
}

void MultiGPU::update_unwrapped_position(const Box& box)
{
  if (!unwrapped_enabled_)
    return;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& atom = local_atom(p);
    gpu_detail::Device_Guard guard(device_id(p));
    const size_t size = atom.position_per_atom.size();
    if (atom.unwrapped_position.size() != size)
      MultiGPU::resize_field(atom.unwrapped_position, size);
    if (size)
      atom.update_unwrapped_position(box, stream(p));
  }
  synchronize();
}

void MultiGPU::validate_order()
{
  if (validated_generation_ == atom_generation_)
    return;
  const size_t total = number_of_atoms();
  std::vector<unsigned char> seen(total, 0);
  size_t count = 0;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    if (part.cpu_global_id.size() != size_t(part.atom.number_of_atoms))
      PRINT_INPUT_ERROR("Invalid partition data size.");
    for (size_t id : part.cpu_global_id) {
      if (id >= total || seen[id])
        PRINT_INPUT_ERROR("Invalid global atom index.");
      seen[id] = 1;
      ++count;
    }
  }
  if (count != total)
    PRINT_INPUT_ERROR("Missing atoms in partition data.");
  validated_generation_ = atom_generation_;
}

template <typename T>
void MultiGPU::gather(
  GPU_Vector<T> Atom::* field,
  std::vector<T>& values,
  GPU_Vector<T>* source,
  std::vector<T>* scratch,
  bool ready)
{
  validate_order();
  if (!ready)
    synchronize();
  const size_t total = number_of_atoms();
  size_t width = 0;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    const size_t n = part.atom.number_of_atoms;
    if (!n)
      continue;
    auto& data = source ? source[p] : part.atom.*field;
    if (!width)
      width = data.size() / n;
    if (!width || data.size() != width * n)
      PRINT_INPUT_ERROR("Invalid partition data size.");
    gpu_detail::Device_Guard guard(part.device_id);
    part.begin_readback(data);
  }
  values.resize(width * total);
  std::vector<T> buffer;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    const size_t n = part.atom.number_of_atoms;
    if (!n)
      continue;
    auto& data = source ? source[p] : part.atom.*field;
    gpu_detail::Device_Guard guard(part.device_id);
    const auto* local = part.finish_readback(data, scratch ? *scratch : buffer);
    for (size_t i = 0; i < n; ++i)
      for (size_t d = 0; d < width; ++d)
        values[part.cpu_global_id[i] + d * total] = local[i + d * n];
  }
}

template void MultiGPU::gather(
  GPU_Vector<double> Atom::*,
  std::vector<double>&,
  GPU_Vector<double>*,
  std::vector<double>*,
  bool);
template void MultiGPU::gather(
  GPU_Vector<float> Atom::*, std::vector<float>&, GPU_Vector<float>*, std::vector<float>*, bool);
template void MultiGPU::gather(
  GPU_Vector<int> Atom::*, std::vector<int>&, GPU_Vector<int>*, std::vector<int>*, bool);

template <typename T>
void MultiGPU::scatter(
  GPU_Vector<T> Atom::* field, const std::vector<T>& values, GPU_Vector<T>* target)
{
  validate_order();
  if (!target)
    synchronize();
  const size_t total = number_of_atoms();
  const size_t width = values.size() / total;
  std::vector<T> local;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    const size_t n = part.atom.number_of_atoms;
    if (!n)
      continue;
    auto& data = target ? target[p] : part.atom.*field;
    if (!width || values.size() != width * total || data.size() != width * n)
      PRINT_INPUT_ERROR("Invalid distributed atom field.");
    gpu_detail::Device_Guard guard(part.device_id);
    local.resize(data.size());
    for (size_t i = 0; i < n; ++i) {
      const size_t id = part.cpu_global_id[i];
      for (size_t d = 0; d < width; ++d)
        local[i + d * n] = values[id + d * total];
    }
    data.copy_from_host_async(local.data(), part.stream.get());
    CHECK(gpuStreamSynchronize(part.stream.get()));
  }
}

template void
MultiGPU::scatter(GPU_Vector<double> Atom::*, const std::vector<double>&, GPU_Vector<double>*);
template void
MultiGPU::scatter(GPU_Vector<float> Atom::*, const std::vector<float>&, GPU_Vector<float>*);
template void MultiGPU::scatter(GPU_Vector<int> Atom::*, const std::vector<int>&, GPU_Vector<int>*);

void MultiGPU::build_routes(State_Route* routes, const std::vector<std::vector<int>>& target)
{
  const int count = number_of_partitions_;
  std::vector<int> owner(number_of_atoms(), -1), index(number_of_atoms());
  std::vector<int> send[max_partitions], receive[max_partitions];
  for (int p = 0; p < count; ++p) {
    auto& route = routes[p];
    const auto& ids = partitions_[p].cpu_global_id;
    route.active = true;
    route.count = target[p].size();
    send[p].reserve(ids.size());
    receive[p].resize(target[p].size());
    for (size_t i = 0; i < ids.size(); ++i) {
      const int id = ids[i];
      if (id < 0 || id >= number_of_atoms() || owner[id] != -1)
        PRINT_INPUT_ERROR("Invalid global atom index in partition layout.");
      owner[id] = p;
      index[id] = i;
    }
  }
  for (int p = 0; p < count; ++p) {
    auto* incoming = routes[p].incoming;
    for (int q = 0; q < count; ++q)
      incoming[q] = {static_cast<int>(send[q].size()), 0, 0};
    for (size_t i = 0; i < target[p].size(); ++i) {
      const int id = target[p][i];
      if (id < 0 || id >= number_of_atoms() || owner[id] < 0)
        PRINT_INPUT_ERROR("Per-atom state lost an atom during migration.");
      const int q = owner[id];
      receive[p][i] = incoming[q].size++;
      send[q].push_back(index[id]);
    }
    for (int q = 1; q < count; ++q)
      incoming[q].offset = incoming[q - 1].offset + incoming[q - 1].size;
    for (size_t i = 0; i < target[p].size(); ++i)
      receive[p][i] += incoming[owner[target[p][i]]].offset;
  }
  for (int p = 0; p < count; ++p) {
    auto& route = routes[p];
    gpu_detail::Device_Guard guard(device_id(p));
    MultiGPU::resize_field(route.pack, send[p].size());
    MultiGPU::resize_field(route.unpack, receive[p].size());
    route.pack.copy_from_host_async(send[p].data(), stream(p));
    route.unpack.copy_from_host_async(receive[p].data(), stream(p));
  }
  for (int p = 0; p < count; ++p)
    partitions_[p].synchronize_stream(p);
}

static unsigned char* state_buffer(GPU_Vector<unsigned char>& buffer, size_t bytes)
{
  if (buffer.size() != bytes)
    MultiGPU::resize_field(buffer, bytes);
  return buffer.data();
}

static __global__ void pack_samples(
  size_t count,
  size_t n,
  const int* index,
  const double* values,
  const double* virial,
  int virial_count,
  int direction,
  double* send)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const size_t atom = index[i];
  double* packet = send + i * (3 + virial_count);
  for (int d = 0; d < 3; ++d)
    packet[d] = values[d * n + atom];
  const int tensor[3][3] = {{0, 3, 4}, {6, 1, 5}, {7, 8, 2}};
  for (int d = 0; d < virial_count; ++d) {
    const int component = tensor[direction][d];
    packet[3 + d] = virial[component * n + atom];
  }
}

static __global__ void unpack_samples(
  MultiGPU::Sample_Block block, const int* index, const double* receive, int width, int step)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= block.size)
    return;
  const size_t atom = index[block.offset + i];
  for (int d = 0; d < width; ++d)
    block.fields[d][step * block.size + i] = receive[atom * width + d];
}

void MultiGPU::sample_atoms(Atom_Samples& samples, GPU_Vector<double> Atom::* field, int direction)
{
  if (direction >= 3)
    PRINT_INPUT_ERROR("Invalid virial components for atom sampling.");
  if (samples.routes.empty() || samples.generation != atom_generation_) {
    samples.routes.resize(number_of_partitions_);
    build_routes(samples.routes.data(), samples.ids);
    samples.generation = atom_generation_;
  }
  const int virial_count = direction < 0 ? 0 : 3;
  samples.width = 3 + virial_count;
  const size_t bytes = samples.width * sizeof(double);
  for (int p = 0; p < number_of_partitions_; ++p) {
    gpu_detail::Device_Guard guard(device_id(p));
    const auto& route = samples.routes[p];
    const auto& atom = local_atom(p);
    const size_t n = atom.number_of_atoms;
    const size_t count = route.pack.size();
    auto* send = state_buffer(state_send_[p], count * bytes);
    if (!count)
      continue;
    if ((atom.*field).size() != 3 * n || (virial_count && atom.virial_per_atom.size() != 9 * n))
      PRINT_INPUT_ERROR("Invalid partition data size for transport sampling.");
    pack_samples<<<(count + 127) / 128, 128, 0, stream(p)>>>(
      count,
      n,
      route.pack.data(),
      (atom.*field).data(),
      atom.virial_per_atom.data(),
      virial_count,
      direction,
      reinterpret_cast<double*>(send));
    GPU_CHECK_KERNEL
  }
  transfer_state(samples.routes.data(), bytes);
}

void MultiGPU::store_sample(const Atom_Samples& samples, const Sample_Block& block, int step)
{
  const int p = block.partition;
  unpack_samples<<<(block.size + 127) / 128, 128, 0, stream(p)>>>(
    block,
    samples.routes[p].unpack.data(),
    reinterpret_cast<const double*>(state_receive_[p].data()),
    samples.width,
    step);
  GPU_CHECK_KERNEL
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
  int p, const State_Route& route, size_t n, size_t bytes, size_t planes, const void* field)
{
  auto* send = state_buffer(state_send_[p], n * bytes);
  if (!n)
    return;
  if (!route.pack.size() && planes == 1)
    state_send_[p].copy_from_device_async(static_cast<const unsigned char*>(field), stream(p));
  else
    reorder_state<true>(n, bytes, planes, route.pack.data(), field, send, stream(p));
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
                                      : state_buffer(state_receive_[p], n * bytes);
    const size_t kept = route[p].kept * bytes;
    if (kept)
      receive(p, p, state_send_[p].data() + state_send_[p].size() - kept, dst, kept);
    for (int q = 0; q < count; ++q) {
      const auto& block = route[p].incoming[q];
      if (block.size)
        receive(
          q,
          p,
          state_send_[q].data() + block.start * bytes,
          dst + block.offset * bytes,
          block.size * bytes);
    }
    if (planes > 1 && n)
      reorder_state<false>(n, bytes, planes, nullptr, dst, target[p], stream(p));
  }
  order_partition_streams(route);
}

const double*
MultiGPU::read_partials(const GPU_Vector<double>* partial, size_t width, bool include_empty)
{
  const size_t size = number_of_partitions_ * width;
  if (partial_sums_.size() < size)
    partial_sums_.resize(size);
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!include_empty && !local_atom(p).number_of_atoms) {
      std::fill_n(partial_sums_.data() + width * p, width, 0.0);
      continue;
    }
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
  for (int p = 0; p < number_of_partitions_; ++p)
    if (include_empty || local_atom(p).number_of_atoms)
      partitions_[p].synchronize_stream(p);
  return partial_sums_.data();
}

void MultiGPU::reduce_sum(
  const GPU_Vector<double>* partial, double* totals, size_t width, bool include_empty)
{
  const auto* values = read_partials(partial, width, include_empty);
  std::fill_n(totals, width, 0.0);
  for (int p = 0; p < number_of_partitions_; ++p) {
    for (size_t i = 0; i < width; ++i)
      totals[i] += values[width * p + i];
  }
}

bool MultiGPU::find_thermo(
  int effective_atoms,
  double volume,
  GPU_Vector<double>& thermo,
  const GPU_Vector<double>* virial,
  double* host,
  int count,
  bool feedback_only,
  double* sample)
{
  const bool publish = publish_thermo_ && !feedback_only;
  if (!sample_thermo_ || feedback_only)
    sample = nullptr;
  if (!publish && !sample && !host)
    return false;
  if (host && (count < 1 || count > 8))
    PRINT_INPUT_ERROR("Invalid number of thermodynamic properties.");
  const int properties = publish || sample ? 8 : count;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& atom = local_atom(p);
    if (!atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(device_id(p));
    part.thermo_calculator.compute(
      effective_atoms,
      volume,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      virial ? virial[p] : atom.virial_per_atom,
      local_thermo_[p],
      stream(p),
      properties);
  }
  double total[8];
  reduce_sum(local_thermo_, total, properties);
  if (sample)
    std::copy_n(total, 8, sample);
  if (host)
    std::copy_n(total, count, host);
  if (publish) {
    gpu_detail::Device_Guard guard(0);
    thermo.copy_from_host(total, 8);
    CHECK(gpuStreamSynchronize(nullptr));
  }
  return sample != nullptr;
}

void MultiGPU::configure_integration(Integration mode)
{
  integration_ = mode;
  prepare_thermo(true);
}

bool MultiGPU::uses_partition_streams() const
{
  return integration_ == Integration::Streams || integration_ == Integration::ScaleAfterThermo;
}

void MultiGPU::prepare_thermo(bool last_step, bool sample)
{
  if (!distributed())
    return;
  const bool on_host = uses_partition_streams() || integration_ == Integration::HostThermo;
  publish_thermo_ = !on_host || last_step;
  sample_thermo_ = on_host && sample;
}

void MultiGPU::synchronize_mixed_streams()
{
  if (!uses_partition_streams())
    synchronize();
}

void MultiGPU::finish_integration(const Box& box, bool read_atoms, bool unwrapped)
{
  if (!distributed()) {
    atom_->update_unwrapped_position(box);
    return;
  }
  synchronize_mixed_streams();
  if (unwrapped_enabled_ && (unwrapped || atom_->has_spin))
    update_unwrapped_position(box);
  else if (
    uses_partition_streams() && read_atoms &&
    (integration_ == Integration::ScaleAfterThermo || (!sample_thermo_ && !publish_thermo_)))
    synchronize();
  check_box(box);
}

bool MultiGPU::scale_ghosts_for_sampling(int components, const double* factors) const
{
  if (!(structure_cutoff > 0))
    return false;
  double minimum = factors[0];
  if (components == 3)
    minimum = std::min({factors[0], factors[1], factors[2]});
  if (components == 6) {
    double distortion = 0;
    for (int i = 0; i < 9; ++i) {
      double change = factors[i] - (i % 4 == 0);
      distortion += change * change;
    }
    minimum = 1.0 - sqrt(distortion);
  }
  if (!(minimum * cutoff() >= structure_cutoff))
    PRINT_INPUT_ERROR("NPT deformation exceeds the structure neighbor margin. Reduce the time "
                      "step or analysis cutoff, or use one GPU.");
  return true;
}

#ifndef GPUMD_WPE_ENABLED
static double required_cutoff(const RunInput& input)
{
  double required = 0.0, cutoff = 0.0;
  bool scale = false, mirror = false;
  for (const auto& line : input.lines()) {
    const auto& t = line.tokens;
    if (t.empty())
      continue;
    const auto& key = t[0];
    if (key == "run") {
      if (mirror && cutoff > 0)
        return -1;
      required = std::max(required, scale ? cutoff / 0.95 : cutoff);
      cutoff = 0.0;
      scale = mirror = false;
    } else if (t.size() > 1) {
      if (key == "ensemble") {
        MultiGPU::structure_options(t[1], scale, mirror);
      } else {
        Action::supports_partitions(t, &cutoff);
      }
    }
  }
  return required;
}

static bool supports_command(const std::vector<std::string>& tokens)
{
  static const char* const supported[] = {
    "replicate",
    "potential",
    "potential_mode",
    "kspace",
    "velocity",
    "fix",
    "move",
    "run",
    "time_step",
    "change_box"};
  for (const auto* command : supported)
    if (tokens[0] == command)
      return true;
  return Action::supports_partitions(tokens);
}
#endif

Force::Partition_Mode Force::partition_mode(const Potential_Model& model)
{
  using Model = Potential_Model;
  if (model.layout == Model::Domain || model.type == Model::Nep || model.type == Model::Temperature)
    return Partition_Mode::Domain;
  if (model.type == Model::Spin)
    return Partition_Mode::Spin;
  if (model.uses_reciprocal_space())
    return Partition_Mode::Reciprocal;
  if (model.type == Model::Molecular)
    return Partition_Mode::Molecular;
  return Partition_Mode::Single;
}

std::string Force::single_gpu_reason(const RunInput& run_input, const Box& box, Atom& atom)
{
#ifdef GPUMD_WPE_ENABLED
  return "WPE";
#else
  const double required = required_cutoff(run_input);
  const auto* first_potential = run_input.find_first("potential");
  if (required < 0)
    return "structure analysis with a moving mirror";
  double cutoff = 0;
  bool ewald = false;
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty())
      continue;
    const auto& key = tokens[0];
    if (key == "ensemble") {
      if (tokens.size() > 1 && !MultiGPU::supports_ensemble(tokens[1]))
        return "ensemble " + tokens[1];
      continue;
    }
    if (key == "minimize") {
      if (tokens.size() > 1 && tokens[1] != "sd" && tokens[1] != "fire" && tokens[1] != "spin_fire")
        return "minimize " + tokens[1];
      continue;
    }
    if (!supports_command(tokens))
      return key;
    if (key == "kspace" && tokens.size() >= 2)
      ewald = tokens[1] == "ewald";
    if (key != "potential" || tokens.size() < 2)
      continue;
    const auto filename = get_compact_nep_filename(tokens[1]);
    const auto model = read_potential_model(filename, atom);
    const auto mode = partition_mode(model);
    if (mode == Partition_Mode::Single)
      return "potential " + model.name;
    if (mode != Partition_Mode::Molecular) {
      if (required > cutoff) {
        const bool first = &line == first_potential;
        if (mode == Partition_Mode::Spin) {
          const auto file = Spin_Runtime::read_model(filename);
          cutoff = std::max<double>(
            cutoff,
            std::max(
              {file.rc_radial,
               file.rc_angular,
               *std::max_element(file.spin_cutoff.begin(), file.spin_cutoff.end())}));
        } else if (model.is_nep) {
          NEP_Model_File file;
          if (mode == Partition_Mode::Domain) {
            file = NEP_Model::read(filename.c_str());
          } else {
            std::ifstream input(filename);
            std::string error;
            if (!file.read(input, error) || !file.validate_md(error))
              PRINT_INPUT_ERROR(error.c_str());
          }
          cutoff = std::max<double>(
            cutoff, *std::max_element(file.rc_radial.begin(), file.rc_radial.end()));
          if (first && mode == Partition_Mode::Domain)
            first_nep_input_ = std::make_unique<NEP_Model_File>(std::move(file));
        } else {
          gpu_detail::Device_Guard guard(MultiGPU::partition_device(0));
          auto potential = create_non_nep_potential(model, tokens, box, atom, run_input, 1);
          if (!potential)
            PRINT_INPUT_ERROR("Potential creation failed.");
          cutoff = std::max(cutoff, potential->rc);
          if (first && !model.create && !run_input.contains("change_box"))
            first_domain_potential_ = std::move(potential);
        }
      }
      continue;
    }
    if (tokens.size() != 3)
      continue;
    molecular_input_ = std::make_unique<MolecularInput>(
      read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom));
    cutoff = std::max<double>(cutoff, molecular_input_->cutoff_);
    if (!molecular_input_->pppm_spacing_)
      for (float charge : molecular_input_->charges_)
        if (charge != 0.0f)
          return "molecular Ewald";
    if (
      MultiGPU::neighbor_cells(box, molecular_input_->cutoff_) >
      std::max(1048576.0, 64.0 * atom.number_of_atoms))
      return "sparse molecular grid";
  }
  if (required > cutoff)
    return "structure cutoff";
  if (ewald)
    return "kspace ewald";
  if (!box.pbc_x && !box.pbc_y && !box.pbc_z)
    return "no periodic direction";
  return {};
#endif
}

int Force::select_partitions(int partitions, const RunInput& run_input, const Box& box, Atom& atom)
{
  if (partitions <= 1)
    return partitions;
  const auto reason = single_gpu_reason(run_input, box, atom);
  if (reason.empty())
    return partitions;
  first_nep_input_.reset();
  first_domain_potential_.reset();
  printf("Using GPU 0 only: %s.\n", reason.c_str());
  return 1;
}

namespace
{
struct Reciprocal_Atoms {
  int stride;
  const float* charge;
  const float* C6;
  float* D_real;
  float* D_C6;
  double* potential;
  double* force;
  double* virial;
};
}

class Force::Collective : public Potential
{
public:
  struct Batch {
    MultiGPU& devices;
    Box& box;
    bool publish;
    bool rebuilt = false;

    Force_Domain domain(int p) const { return devices.partition(p).force_domain(box); }

    Candidate_List candidates(int p) const
    {
      auto& part = devices.partition(p);
      return candidate_list(part.neighbor_manager, part.num_centers);
    }
  };

  virtual void compute_partitions(const Batch& batch) = 0;

protected:
  void compute_pppm(
    MultiGPU& devices,
    const Box& box,
    const Reciprocal_Atoms* atoms,
    float alpha,
    bool need_peratom_virial,
    double mesh_spacing,
    bool has_charge,
    bool has_vdw);

private:
  class FFT;
  struct Mesh;
  std::unique_ptr<Mesh> mesh_;
};

namespace
{
struct FFT_Layout {
  struct Range {
    int begin;
    int count;
  };

  int axis;
  int nx;
  int ny;
  int nz;
  Range planes;
  Range lines;

  __host__ __device__ int plane_size() const { return nx * ny; }
  __host__ __device__ int grid_size() const { return planes.count * plane_size(); }
  __host__ __device__ int spectrum_size() const { return lines.count * nz; }
};
}

class Force::Collective::FFT
{
public:
  FFT(MultiGPU& devices, const int* dimensions, int fields);
  ~FFT();

  const FFT_Layout& layout(int p) const;
  gpufftComplex* grid(int p);
  gpufftComplex* spectrum(int p);
  void forward();
  void inverse();

private:
  struct Workspace;
  std::unique_ptr<Workspace[]> work_;
  MultiGPU& devices_;
  int fields_;
  void transform(bool inverse);
};

static FFT_Layout::Range split_range(int size, int p, int partitions)
{
  const int begin = static_cast<size_t>(size) * p / partitions;
  const int end = static_cast<size_t>(size) * (p + 1) / partitions;
  return {begin, end - begin};
}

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

struct Force::Collective::FFT::Workspace {
  FFT_Layout layout;
  GPU_Vector<gpufftComplex> grid;
  GPU_Vector<gpufftComplex> spectrum;
  gpufftHandle forward_planes, forward_lines, inverse_planes, inverse_lines;

  ~Workspace()
  {
    gpu_detail::Device_Guard guard(grid.device_id());
    for (auto plan : {forward_planes, forward_lines, inverse_planes, inverse_lines}) {
      if (gpufftDestroy(plan) != GPUFFT_SUCCESS)
        fprintf(stderr, "Failed to release a distributed FFT plan.\n");
    }
  }
};

Force::Collective::FFT::FFT(MultiGPU& devices, const int* dimensions, int fields)
  : work_(new Workspace[devices.number_of_partitions()]), devices_(devices), fields_(fields)
{
  const int count = devices.number_of_partitions();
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
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const auto stream = devices.stream(p);
    w.layout = {axis, nx, ny, nz, split_range(nz, p, count), split_range(nx * ny, p, count)};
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

Force::Collective::FFT::~FFT() = default;

const FFT_Layout& Force::Collective::FFT::layout(int p) const { return work_[p].layout; }

gpufftComplex* Force::Collective::FFT::grid(int p) { return work_[p].grid.data(); }

gpufftComplex* Force::Collective::FFT::spectrum(int p) { return work_[p].spectrum.data(); }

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

void Force::Collective::FFT::transform(bool inverse)
{
  const int batch = inverse ? fields_ : 1;
  const int direction = inverse ? GPUFFT_INVERSE : GPUFFT_FORWARD;
  const int count = devices_.number_of_partitions();
  const int rows = inverse ? layout(0).plane_size() : layout(0).nz;
  const int columns = inverse ? layout(0).nz : layout(0).plane_size();
  const size_t bytes = sizeof(gpufftComplex);
  FFT_Layout::Range source[MultiGPU::max_partitions];
  FFT_Layout::Range target[MultiGPU::max_partitions];
  for (int p = 0; p < count; ++p) {
    source[p] = inverse ? layout(p).lines : layout(p).planes;
    target[p] = inverse ? layout(p).planes : layout(p).lines;
  }
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(devices_.device_id(p));
    const auto& w = work_[p];
    auto* input = inverse ? spectrum(p) : grid(p);
    auto* send = inverse ? grid(p) : spectrum(p);
    transform_data(inverse ? w.inverse_lines : w.forward_planes, input, direction);
    const int height = batch * source[p].count;
    for (int q = 0; q < count; ++q) {
      const auto to = target[q];
      CHECK(gpuMemcpy2DAsync(
        send + to.begin * height,
        to.count * bytes,
        input + to.begin,
        columns * bytes,
        to.count * bytes,
        height,
        gpuMemcpyDeviceToDevice,
        devices_.stream(p)));
    }
  }
  devices_.order_partition_streams();
  for (int q = 0; q < count; ++q) {
    gpu_detail::Device_Guard guard(devices_.device_id(q));
    const auto to = target[q];
    auto* receive = inverse ? spectrum(q) : grid(q);
    for (int p = 0; p < count; ++p) {
      const auto from = source[p];
      auto* send = inverse ? grid(p) : spectrum(p);
      devices_.receive(
        p,
        q,
        send + to.begin * from.count * batch,
        receive + from.begin * to.count * batch,
        bytes * batch * from.count * to.count);
    }
  }
  devices_.order_partition_streams();
  for (int q = 0; q < count; ++q) {
    gpu_detail::Device_Guard guard(devices_.device_id(q));
    auto* receive = inverse ? spectrum(q) : grid(q);
    auto* output = inverse ? grid(q) : spectrum(q);
    const auto to = target[q];
    const int tiles_x = (to.count + 31) / 32;
    for (int p = 0; p < count; ++p) {
      const auto from = source[p];
      const int tiles_y = (from.count + 31) / 32;
      const int tiles = tiles_x * tiles_y * batch;
      unpack_transpose<<<std::min(tiles, 65535), dim3(32, 8), 0, devices_.stream(q)>>>(
        receive + from.begin * to.count * batch,
        output + from.begin,
        from.count,
        to.count,
        rows,
        tiles_x,
        tiles_y,
        tiles);
      GPU_CHECK_KERNEL
    }
    const auto& w = work_[q];
    transform_data(inverse ? w.inverse_planes : w.forward_lines, output, direction);
  }
}

void Force::Collective::FFT::forward() { transform(false); }

void Force::Collective::FFT::inverse() { transform(true); }

namespace
{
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
  float value[7];
};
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
  Reciprocal_Atoms atoms,
  bool vdw,
  float alpha,
  Mesh_Average average)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const Mesh_Point point = points[i];
  const float source = vdw ? atoms.C6[i] : atoms.charge[i];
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
  const float factor = prefactor * source;
  float* D = vdw ? atoms.D_C6 : atoms.D_real;
  D[i] = 2.0f * prefactor * values[0];
  for (int d = 0; d < 3; ++d)
    atoms.force[i + d * atoms.stride] += 2.0f * factor * values[d + 1];
  const int order[9] = {0, 1, 2, 3, 5, 4, 3, 5, 4};
  for (int d = 0; d < 9; ++d) {
    const int j = order[d];
    atoms.virial[i + d * atoms.stride] += fields == 10 ? factor * values[4 + j] : average.value[j];
  }
  atoms.potential[i] += fields == 10 ? factor * values[0] : average.value[6];
  if (vdw) {
    const float alpha2 = alpha * alpha;
    const float alpha6 = alpha2 * alpha2 * alpha2;
    atoms.potential[i] += double(alpha6) * source * source / 12.0;
    D[i] += alpha6 * source / 6.0f;
  }
}

template <bool per_atom>
static __global__ void
evaluate_modes(PPPM::Para para, FFT_Layout layout, bool vdw, gpufftComplex* mesh, double* totals)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = layout.spectrum_size();
  const int t = threadIdx.x;
  __shared__ double sum[7][128];
  if (!per_atom) {
    for (int d = 0; d < 7; ++d)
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
    const float H =
      vdw ? dispersion.H : (ksq == 0.0f ? 0.0f : G * (2.0f * para.alpha_factor + 2.0f / ksq));
    const gpufftComplex S = mesh[i];
    mesh[i] = {S.x * G, S.y * G};
    mesh[i + n] = {S.y * x * G, -S.x * x * G};
    mesh[i + 2 * n] = {S.y * y * G, -S.x * y * G};
    mesh[i + 3 * n] = {S.y * z * G, -S.x * z * G};
    const float B[6] = {
      G - H * x * x, G - H * y * y, G - H * z * z, -H * x * y, -H * y * z, -H * z * x};
    if (per_atom) {
      for (int d = 0; d < 6; ++d)
        mesh[i + (4 + d) * n] = {B[d] * S.x, B[d] * S.y};
    } else {
      const float ss = S.x * S.x + S.y * S.y;
      for (int d = 0; d < 6; ++d)
        sum[d][t] = B[d] * ss;
      sum[6][t] = G * ss;
    }
  }
  if (!per_atom) {
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
      if (t < step) {
        for (int d = 0; d < 7; ++d)
          sum[d][t] += sum[d][t + step];
      }
      __syncthreads();
    }
    if (t < 7)
      atomicAdd(totals + t, sum[t][0]);
  }
}

struct Force::Collective::Mesh {
  struct Workspace {
    GPU_Vector<Mesh_Point> points;
    GPU_Vector<Mesh_Bounds> bounds;
    GPU_Vector<gpufftComplex> halo;
    GPU_Vector<double> totals;
    GPU_Event totals_ready;
  };

  PPPM::Para para = {};
  std::unique_ptr<FFT> fft;
  Workspace work[MultiGPU::max_partitions];
  GPU_Pinned_Vector<Mesh_Bounds> extent;
  GPU_Pinned_Vector<double> host_totals;
  int fields = 0;

  void locate(MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms, const char* label);
  void exchange(MultiGPU& devices, bool reverse, unsigned* sources);
  void channel(MultiGPU& devices, const Reciprocal_Atoms* atoms, bool vdw);
};

void Force::Collective::Mesh::locate(
  MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms, const char* label)
{
  const int count = devices.number_of_partitions();
  if (!extent.size())
    extent.resize(count);
  if (fields == 4 && !host_totals.size())
    host_totals.resize(7 * count);
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& w = work[p];
    const int n = local.atom.number_of_atoms;
    const auto stream = local.stream;
    if (!w.bounds.size())
      w.bounds.resize(1);
    if (fields == 4 && !w.totals.size()) {
      w.totals.resize(7);
      w.totals_ready.create(devices.device_id(p));
    }
    CHECK(gpuMemsetAsync(w.bounds.data(), 0, sizeof(Mesh_Bounds), stream));
    if (n) {
      if (w.points.size() < static_cast<size_t>(n))
        w.points.resize(n);
      locate_points<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        box,
        fft->layout(p),
        local.atom.position_per_atom.data(),
        label ? atoms[p].charge : nullptr,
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
      static_cast<size_t>(extent[p].left + extent[p].right) * fft->layout(p).plane_size() * fields;
    if (w.halo.size() < size) {
      gpu_detail::Device_Guard guard(devices.device_id(p));
      w.halo.resize(size);
    }
  }
  if (label)
    para.print_force_error(devices.number_of_atoms(), box, squared_charge, label);
}

void Force::Collective::Mesh::exchange(MultiGPU& devices, bool reverse, unsigned* sources)
{
  const int count = devices.number_of_partitions();
  std::fill_n(sources, count, 0u);
  if (!use_transfer_events)
    devices.order_partition_streams();
  else if (reverse)
    for (int p = 0; p < count; ++p)
      devices.partition(p).send_ready.record(devices.stream(p));
  for (int p = 0; p < count; ++p) {
    const auto& layout = fft->layout(p);
    const auto& bounds = extent[p];
    const int layers = bounds.left + bounds.right;
    const int plane = layout.plane_size();
    for (int slot = 0; slot < layers;) {
      const bool left = slot < bounds.left;
      const int remaining = (left ? bounds.left : layers) - slot;
      const int index = layout.planes.begin + (left ? 0 : layout.planes.count) + slot - bounds.left;
      const int global = (index + layout.nz) % layout.nz;
      const int q = ((global + 1) * count - 1) / layout.nz;
      const auto& owner = fft->layout(q);
      const int first = global - owner.planes.begin;
      const int planes = std::min(remaining, owner.planes.count - first);
      auto* halo = work[p].halo.data() + slot * plane;
      auto* grid = fft->grid(q) + first * plane;
      const int n = planes * plane;
      const size_t bytes = sizeof(gpufftComplex) * n;
      gpu_detail::Device_Guard guard(devices.device_id(reverse ? p : q));
      if (reverse) {
        wait_for_source(devices, q, p, sources);
        for (int m = 0; m < fields; ++m)
          devices.receive(q, p, grid + m * owner.grid_size(), halo + m * layers * plane, bytes);
      } else {
        wait_for_source(devices, p, q, sources);
        auto* incoming = fft->spectrum(q);
        devices.receive(p, q, halo, incoming, bytes);
        add_planes<<<(n - 1) / 128 + 1, 128, 0, devices.stream(q)>>>(n, incoming, grid);
        GPU_CHECK_KERNEL
      }
      slot += planes;
    }
  }
}

void Force::Collective::Mesh::channel(MultiGPU& devices, const Reciprocal_Atoms* atoms, bool vdw)
{
  const int count = devices.number_of_partitions();
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const auto stream = local.stream;
    const auto& layout = fft->layout(p);
    auto& w = work[p];
    const int n = local.atom.number_of_atoms;
    CHECK(gpuMemsetAsync(fft->grid(p), 0, sizeof(gpufftComplex) * layout.grid_size(), stream));
    const size_t halo = static_cast<size_t>(extent[p].left + extent[p].right) * layout.plane_size();
    if (halo)
      CHECK(gpuMemsetAsync(w.halo.data(), 0, sizeof(gpufftComplex) * halo, stream));
    if (n) {
      mesh_values<0><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft->grid(p),
        w.halo.data(),
        atoms[p],
        vdw,
        para.alpha,
        Mesh_Average{});
      GPU_CHECK_KERNEL
    }
    if (use_transfer_events && halo)
      devices.partition(p).send_ready.record_on_current_device(stream);
  }
  unsigned sources[MultiGPU::max_partitions];
  exchange(devices, false, sources);
  fft->forward();
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const auto stream = local.stream;
    const auto& layout = fft->layout(p);
    const int blocks = (layout.spectrum_size() - 1) / 128 + 1;
    auto& w = work[p];
    if (fields == 10) {
      evaluate_modes<true>
        <<<blocks, 128, 0, stream>>>(para, layout, vdw, fft->spectrum(p), nullptr);
    } else {
      w.totals.fill_async(0.0, stream);
      evaluate_modes<false>
        <<<blocks, 128, 0, stream>>>(para, layout, vdw, fft->spectrum(p), w.totals.data());
    }
    GPU_CHECK_KERNEL
    if (fields == 4) {
      w.totals.copy_to_host_async(host_totals.data() + 7 * p, stream);
      w.totals_ready.record_on_current_device(stream);
    }
  }
  fft->inverse();
  exchange(devices, true, sources);
  record_receives(devices, sources);
  Mesh_Average average = {};
  if (fields == 4) {
    double sum[7] = {};
    for (int p = 0; p < count; ++p) {
      work[p].totals_ready.synchronize();
      for (int d = 0; d < 7; ++d)
        sum[d] += host_totals[7 * p + d];
    }
    const float scale = (vdw ? 1.0f : K_C_SP) / devices.number_of_atoms();
    for (int d = 0; d < 7; ++d)
      average.value[d] = scale * sum[d];
  }
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    const auto stream = local.stream;
    const auto& layout = fft->layout(p);
    auto& w = work[p];
    if (fields == 10) {
      mesh_values<10><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft->grid(p),
        w.halo.data(),
        atoms[p],
        vdw,
        para.alpha,
        average);
    } else {
      mesh_values<4><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft->grid(p),
        w.halo.data(),
        atoms[p],
        vdw,
        para.alpha,
        average);
    }
    GPU_CHECK_KERNEL
  }
  wait_for_receivers(devices, sources);
}

void Force::Collective::compute_pppm(
  MultiGPU& devices,
  const Box& box,
  const Reciprocal_Atoms* atoms,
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
    if (mesh.fft) {
      for (int p = 0; p < devices.number_of_partitions(); ++p)
        devices.partition(p).synchronize_stream(p);
      mesh.fft.reset();
    }
    mesh.fft.reset(new FFT(devices, mesh.para.K, fields));
    mesh.fields = fields;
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

static __global__ void sum_charge_field(int n, const float* field, double* result)
{
  __shared__ double sum[256];
  const int tid = threadIdx.x;
  double local = 0.0;
  for (int i = tid; i < n; i += blockDim.x)
    local += field[i];
  sum[tid] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset >>= 1) {
    if (tid < offset)
      sum[tid] += sum[tid + offset];
    __syncthreads();
  }
  if (!tid)
    result[0] = sum[0];
}

static __global__ void subtract_charge_mean(int n, float mean, float* field)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    field[i] -= mean;
}

template <class Model>
class Force::Charge_Partitions : public Collective
{
public:
  Charge_Partitions(const char* filename, const RunInput& input, bool needs_ghost_charge)
    : model_(filename, input), needs_ghost_charge_(needs_ghost_charge)
  {
    rc = model_.cutoff();
    if (model_.has_charge())
      slab_.initialize(input, model_.slab_cutoff());
  }

  void compute_partitions(const Batch& batch) override
  {
    const auto& model = model_;
    const bool dispersion = model.has_dispersion();
    auto& devices = batch.devices;
    auto& box = batch.box;
    const bool has_charge = model.has_charge();
    check_charge_boundaries(box, has_charge);
    if (partitions_.empty())
      initialize(model, devices);
    if (!box.pbc_z)
      prepare_slab(batch);

    const int count = devices.number_of_partitions();
    Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
    float* field[MultiGPU::max_partitions] = {};
    const auto atoms_by_partition = make_atom_range(&devices);
    for (auto local_atoms : atoms_by_partition) {
      const int p = local_atoms.index;
      auto& atom = local_atoms.atom;
      const int n = atom.number_of_atoms;
      if (batch.publish && has_charge) {
        if (atom.model_charge.size() != size_t(n))
          MultiGPU::resize_field(atom.model_charge, n);
        if (model.options().need_bec && atom.model_bec.size() != size_t(9) * n)
          MultiGPU::resize_field(atom.model_bec, size_t(9) * n);
      }
      if (!n)
        continue;
      auto& work = partitions_[p];
      auto& data = work.data;
      const auto local = batch.domain(p);
      auto& part = devices.partition(p);
      model.find_neighbors(local, batch.candidates(p), data, part.neighbor_error.data());
      part.neighbor_error.copy_to_host_async(part.host_neighbor_error.data(), local.stream);
      model.compute_descriptors(local, work.ann, data);
      field[p] = data.charge.data();
      atoms[p] = {
        n,
        field[p],
        data.C6.data(),
        data.D_real.data(),
        data.D_C6.data(),
        local.potential,
        local.force,
        local.virial};
    }

    if (has_charge) {
      remove_mean(devices, field);
      if (needs_ghost_charge_)
        devices.exchange_inner(field);
    }

    compute_pppm(
      devices,
      box,
      atoms,
      model.alpha(),
      model.options().need_peratom_virial,
      model.options().spacing,
      has_charge,
      dispersion);

    if (has_charge) {
      for (auto local_atoms : atoms_by_partition) {
        if (!local_atoms.atom.number_of_atoms)
          continue;
        const int p = local_atoms.index;
        auto& work = partitions_[p];
        const auto local = batch.domain(p);
        model.compute_charge_terms(local, work.data);
        field[p] = atoms[p].D_real;
        if (batch.publish) {
          local_atoms.atom.model_charge.copy_from_device_async(
            work.data.charge.data(), local.stream);
          if (model.options().need_bec)
            model.compute_bec(local, work.ann, work.data, local_atoms.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        correct_slab(batch, atoms);
      remove_mean(devices, field);
      devices.exchange_inner(field);
    }
    if (dispersion) {
      for (int p = 0; p < count; ++p)
        field[p] = atoms[p].D_C6;
      devices.exchange_inner(field);
    }

    for (auto local_atoms : atoms_by_partition) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      auto& work = partitions_[p];
      const auto local = batch.domain(p);
      model.compute_forces(local, work.ann, work.data);
    }
  }

private:
  Model model_;
  bool needs_ghost_charge_;
  NEP_Slab slab_;
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    Charge_Weights weights;
  };
  std::vector<Partition> partitions_;
  GPU_Vector<double> sums_[MultiGPU::max_partitions];

  void initialize(const Model& model, MultiGPU& devices)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
    std::vector<float> parameters;
    std::vector<double> reference;
    const auto& weights = model.weights();
    const int source = weights.parameters.device_id();
    for (int p = 0; p < count; ++p) {
      const int device = devices.device_id(p);
      gpu_detail::Device_Guard guard(device);
      auto& work = partitions_[p];
      if (device == source) {
        work.ann = model.make_ann(weights);
      } else {
        if (parameters.empty()) {
          gpu_detail::Device_Guard source_guard(source);
          parameters.resize(weights.parameters.size());
          reference.resize(weights.energy_reference.size());
          weights.parameters.copy_to_host(parameters.data());
          weights.energy_reference.copy_to_host(reference.data());
        }
        work.weights.parameters.assign(parameters);
        work.weights.energy_reference.assign(reference);
        work.ann = model.make_ann(work.weights);
      }
      if (model.has_charge())
        sums_[p].resize(3);
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  double slab_origin_ = 0.0;

  void prepare_slab(const Batch& batch)
  {
    auto& devices = batch.devices;
    slab_.check_box(batch.box);
    for (auto local_atoms : make_atom_range(&devices)) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_bounds(batch.domain(p), 1, sums_[p].data());
    }
    const auto* local = devices.read_partials(sums_, 2);
    double bounds[] = {DBL_MAX, -DBL_MAX};
    for (int p = 0; p < devices.number_of_partitions(); ++p) {
      if (!devices.local_atom(p).number_of_atoms)
        continue;
      bounds[0] = std::min(bounds[0], local[2 * p]);
      bounds[1] = std::max(bounds[1], local[2 * p + 1]);
    }
    slab_.check_bounds(batch.box, bounds);
    slab_origin_ = bounds[0];
  }

  void correct_slab(const Batch& batch, const Reciprocal_Atoms* atoms)
  {
    auto& devices = batch.devices;
    const auto range = make_atom_range(&devices);
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_moments(
        batch.domain(p), atoms[p].charge, 1, sums_[p].data(), slab_origin_, false);
    }
    double sums[3];
    devices.reduce_sum(sums_, sums, 3);
    sums[1] /= devices.number_of_atoms();
    sums[2] -= sums[0] * sums[1];
    sums[0] /= devices.number_of_atoms();
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::correct(
        batch.domain(p), atoms[p].charge, atoms[p].D_real, nullptr, slab_origin_, sums);
    }
  }

  void remove_mean(MultiGPU& devices, float* const* field)
  {
    const auto atoms = make_atom_range(&devices);
    for (auto local_atoms : atoms) {
      const int n = local_atoms.atom.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      sum_charge_field<<<1, 256, 0, local_atoms.stream>>>(n, field[p], sums_[p].data());
      GPU_CHECK_KERNEL
    }
    double total;
    devices.reduce_sum(sums_, &total, 1);
    const float mean = float(total / devices.number_of_atoms());
    for (auto local_atoms : atoms) {
      const int n = local_atoms.atom.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      subtract_charge_mean<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(n, mean, field[p]);
      GPU_CHECK_KERNEL
    }
  }
};

std::unique_ptr<Potential> Force::bind_collective(std::unique_ptr<Collective> potential)
{
  partitioned_.back().collective = potential.get();
  return potential;
}

class Force::Molecular_Partitions : public Collective
{
public:
  Molecular_Partitions(MolecularInput input, Atom& atom) : input_(std::move(input))
  {
    rc = input_.cutoff_;
    alpha_ = Molecular::prepare_charges(input_, atom);
    index_.resize(atom.number_of_atoms, -1);
    mapped_.resize(
      std::max({input_.angles_.size(), input_.dihedrals_.size(), input_.impropers_.size()}), -1);
  }
  void compute_partitions(const Batch& batch) override;

private:
  struct Partition {
    Molecular::Workspace work;
    int owned = 0;
    std::vector<int> ids;
  };
  MolecularInput input_;
  float alpha_;
  std::unique_ptr<Partition[]> partitions_;
  std::vector<int> index_, mapped_, ghosts_;
  void update(MultiGPU& devices, int p);
};

std::unique_ptr<Potential> Force::create_cached_molecular(Atom& atom)
{
  if (multigpu_)
    return bind_collective(
      std::make_unique<Molecular_Partitions>(std::move(*molecular_input_), atom));
  return std::make_unique<Molecular>(std::move(*molecular_input_), atom);
}

static int local_atom(const std::vector<int>& index, int id)
{
  if (index[id] < 0)
    PRINT_INPUT_ERROR("A molecular topology atom is outside the partition ghost region.");
  return index[id];
}

static void remap_term(const std::vector<int>& index, MolecularAngle& angle)
{
  angle.first_ = local_atom(index, angle.first_);
  angle.center_ = local_atom(index, angle.center_);
  angle.last_ = local_atom(index, angle.last_);
}

static void remap_term(const std::vector<int>& index, MolecularDihedral& term)
{
  for (int& id : term.atoms_)
    id = local_atom(index, id);
}

template <int roles, typename T>
static void local_terms(
  int owned,
  const std::vector<int>& ids,
  const std::vector<int>& index,
  std::vector<int>& mapped,
  const std::vector<T>& terms,
  const std::vector<int>& offsets,
  const std::vector<int>& indices,
  std::vector<T>& local,
  std::vector<int>& local_offsets,
  std::vector<int>& local_indices)
{
  if (terms.empty())
    return;
  local_offsets.push_back(0);
  for (int i = 0; i < owned; ++i) {
    int id = ids[i];
    for (int j = offsets[id]; j < offsets[id + 1]; ++j) {
      const int t = indices[j] / roles;
      if (mapped[t] < 0) {
        mapped[t] = static_cast<int>(local.size());
        local.push_back(terms[t]);
        remap_term(index, local.back());
      }
      local_indices.push_back(roles * mapped[t] + indices[j] % roles);
    }
    local_offsets.push_back(static_cast<int>(local_indices.size()));
  }
  for (int i = 0; i < owned; ++i)
    for (int j = offsets[ids[i]]; j < offsets[ids[i] + 1]; ++j)
      mapped[indices[j] / roles] = -1;
}

void Force::Molecular_Partitions::update(MultiGPU& devices, int p)
{
  auto& local_partition = partitions_[p];
  auto& ids = local_partition.ids;
  const auto& input = input_;
  auto& index = index_;
  auto& mapped = mapped_;
  auto& part = devices.partition(p);
  const int n = part.atom.number_of_atoms;
  const size_t count = part.num_local;
  if (part.cpu_global_id.size() != size_t(n) || count < size_t(n) || part.local_id.size() != count)
    PRINT_INPUT_ERROR("Invalid partition topology indices.");
  ghosts_.resize(count - n);
  if (!ghosts_.empty())
    part.local_id.copy_to_host(ghosts_.data(), ghosts_.size(), n);
  if (
    local_partition.owned == n && ids.size() == count &&
    std::equal(part.cpu_global_id.begin(), part.cpu_global_id.end(), ids.begin()) &&
    std::equal(ghosts_.begin(), ghosts_.end(), ids.begin() + n))
    return;
  if (ids.empty())
    local_partition.work.upload_parameters(input, alpha_);
  local_partition.owned = n;
  ids = part.cpu_global_id;
  ids.insert(ids.end(), ghosts_.begin(), ghosts_.end());

  const int owned = local_partition.owned;
  MolecularInput local;
  local.types_.reserve(count);
  if (!input.charges_.empty())
    local.charges_.reserve(count);
  for (size_t i = 0; i < ids.size(); ++i) {
    int id = ids[i];
    index[id] = static_cast<int>(i);
    local.types_.push_back(input.types_[id]);
    if (!input.charges_.empty())
      local.charges_.push_back(input.charges_[id]);
  }
  if (!input.partners_.empty()) {
    local.offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids[i];
      for (int j = input.offsets_[id]; j < input.offsets_[id + 1]; ++j) {
        int partner = input.partners_[j];
        if (
          index[partner] < 0 && input.lj_weights_[j] == 0.0f &&
          (input.charges_.empty() || input.charges_[id] == 0.0f || input.charges_[partner] == 0.0f))
          continue;
        local.partners_.push_back(local_atom(index, partner));
        local.lj_weights_.push_back(input.lj_weights_[j]);
        local.coulomb_weights_.push_back(input.coulomb_weights_[j]);
      }
      local.offsets_.push_back(static_cast<int>(local.partners_.size()));
    }
  }
  if (!input.bond_partners_.empty()) {
    local.bond_offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids[i];
      for (int j = input.bond_offsets_[id]; j < input.bond_offsets_[id + 1]; ++j) {
        local.bond_partners_.push_back(local_atom(index, input.bond_partners_[j]));
        local.bond_types_.push_back(input.bond_types_[j]);
      }
      local.bond_offsets_.push_back(static_cast<int>(local.bond_partners_.size()));
    }
  }
  local_terms<1>(
    owned,
    ids,
    index,
    mapped,
    input.angles_,
    input.angle_offsets_,
    input.angle_indices_,
    local.angles_,
    local.angle_offsets_,
    local.angle_indices_);
  local_terms<4>(
    owned,
    ids,
    index,
    mapped,
    input.dihedrals_,
    input.dihedral_offsets_,
    input.dihedral_indices_,
    local.dihedrals_,
    local.dihedral_offsets_,
    local.dihedral_indices_);
  local_terms<4>(
    owned,
    ids,
    index,
    mapped,
    input.impropers_,
    input.improper_offsets_,
    input.improper_indices_,
    local.impropers_,
    local.improper_offsets_,
    local.improper_indices_);
  for (int id : ids)
    index[id] = -1;
  local_partition.work.upload_topology(local, owned);
  CHECK(gpuStreamSynchronize(nullptr));
}

void Force::Molecular_Partitions::compute_partitions(const Batch& batch)
{
  auto& devices = batch.devices;
  const bool has_charge = !input_.charges_.empty();
  if (size_t(devices.number_of_atoms()) != index_.size())
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  if (!partitions_)
    partitions_ = std::make_unique<Partition[]>(devices.number_of_partitions());
  if (batch.rebuilt)
    devices.synchronize();
  Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& part = devices.partition(p);
    auto& atom = local.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    auto& work = partitions_[p].work;
    if (batch.rebuilt)
      update(devices, p);
    const auto domain = batch.domain(p);
    work.compute_pairs(domain, part.local_id.data(), batch.candidates(p));
    work.compute_bonded(domain);
    if (!has_charge)
      continue;
    atoms[p] = {
      n,
      atom.charge.data(),
      nullptr,
      work.charge_derivative_.data(),
      nullptr,
      domain.potential,
      domain.force,
      domain.virial};
  }
  if (has_charge)
    compute_pppm(devices, batch.box, atoms, alpha_, true, input_.pppm_spacing_, true, false);
}

void Force::initialize_partitions(const Box& box)
{
  if (potentials_.empty())
    PRINT_INPUT_ERROR("A potential must be specified before the first run.");
  if (!multigpu_ || multigpu_->initialized())
    return;
  double cutoff = 0.0;
  for (const auto& potential : potentials_)
    cutoff = std::max(cutoff, potential->rc);
  multigpu_->initialize(box, cutoff, !has_non_nep_ && !spin_runtime_);
}

bool Force::can_stream_verlet() const
{
  if (!multigpu_ || multigpu_->global_atom().has_spin)
    return false;
  return is_short_range_nep_ ||
         (has_non_nep_ && !partitioned_.empty() && !partitioned_.front().copies.empty());
}

Potential& Force::partition_potential(size_t index, int p)
{
  return p ? *partitioned_[index].copies[p - 1] : *potentials_[index];
}

void Force::compute_on_partition_streams(Box& box, Evaluation evaluation)
{
  auto& multigpu = *multigpu_;
  if (evaluation == Evaluation::Synchronized || evaluation == Evaluation::Minimization)
    multigpu.synchronize();
  multigpu.check_box(box);

  for (auto local_atoms : make_atom_range(multigpu_)) {
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms)
      apply_pbc(
        box,
        atom.position_per_atom,
        atom.position_per_atom,
        evaluation == Evaluation::Minimization ? nullptr : atom.position_image.data(),
        local_atoms.stream);
  }
  const bool rebuilt = multigpu.update_partitions(box);
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int p = local_atoms.index;
    auto& part = multigpu.partition(p);
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms) {
      clear_force_properties(
        atom.number_of_atoms,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        local_atoms.stream);
      if (spin_runtime_)
        atom.mforce_per_atom.fill_async(0.0, local_atoms.stream);
    }
    if (!rebuilt && part.num_local > atom.number_of_atoms)
      part.stream.wait_on_current_device(part.ghost_ready);
  }
  if (spin_runtime_) {
    compute_spin_partitions(box);
    multigpu.synchronize();
    return;
  }
  for (size_t i = 0; i < potentials_.size(); ++i) {
    auto& model_parts = partitioned_[i];
    if (model_parts.collective) {
      model_parts.collective->compute_partitions({multigpu, box, i == 0, rebuilt});
      continue;
    }
    if (model_parts.copies.empty())
      PRINT_INPUT_ERROR("Missing partitioned potential implementation.");
    for (auto local_atoms : make_atom_range(multigpu_)) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      auto& part = multigpu.partition(p);
      auto& model = partition_potential(i, p);
      part.neighbor_manager.check_cutoff(model.domain_cutoff());
      auto domain = part.force_domain(box);
      if (part.neighbor_error.size())
        domain.pending_error = part.neighbor_error.data();
      model.compute_domain(
        domain,
        candidate_list(part.neighbor_manager, part.num_centers),
        {part.group, static_cast<float>(temperature_), part.local_id.data(), rebuilt});
      if (part.neighbor_error.size() && i + 1 == potentials_.size())
        part.neighbor_error.copy_to_host_async(part.host_neighbor_error.data(), local_atoms.stream);
    }
  }
  if (potential_mode_ == PotentialMode::Average) {
    for (auto local_atoms : make_atom_range(multigpu_)) {
      auto& atom = local_atoms.atom;
      if (atom.number_of_atoms)
        average_properties(
          atom.number_of_atoms,
          atom.potential_per_atom,
          atom.force_per_atom,
          atom.virial_per_atom,
          local_atoms.stream);
    }
  }
  if (evaluation == Evaluation::StreamVerlet && !rebuilt)
    multigpu.wait_for_ghost_reads();
  else
    multigpu.synchronize();
}

std::unique_ptr<Potential> Force::create_partitioned_potential(
  Partition_Mode mode,
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& input)
{
  if (mode == Partition_Mode::Reciprocal) {
    const char* filename = tokens[1].c_str();
    if (model.type == Potential_Model::Charge)
      return bind_collective(std::make_unique<Charge_Partitions<NEP_Charge_Model>>(
        filename, input, model.name == "qnep1"));
    return bind_collective(
      std::make_unique<Charge_Partitions<NEP_Charge_VDW_Model>>(filename, input, false));
  }
  if (mode != Partition_Mode::Domain)
    PRINT_INPUT_ERROR(("MultiGPU does not support potential " + model.name + ".").c_str());

  NEP_Model_File file;
  if (model.is_nep) {
    file = first_nep_input_ ? std::move(*first_nep_input_) : NEP_Model::read(tokens[1].c_str());
    first_nep_input_.reset();
  }
  std::unique_ptr<Potential> primary;
  for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
    auto& part = multigpu_->partition(p);
    gpu_detail::Device_Guard guard(part.device_id);
    std::unique_ptr<Potential> local;
    if (model.is_nep) {
      if (!p || part.device_id != multigpu_->device_id(0))
        nep_models_.push_back(std::make_unique<NEP_Model>(file, p == 0));
      local = std::make_unique<NEP>(*nep_models_.back(), 1);
      CHECK(gpuStreamSynchronize(nullptr));
    } else if (p == 0 && first_domain_potential_) {
      local = std::move(first_domain_potential_);
    } else {
      local = create_non_nep_potential(model, tokens, box, atom, input, 1);
    }
    if (!local)
      PRINT_INPUT_ERROR("Potential creation failed.");
    const double cutoff = local->domain_cutoff();
    if (!p) {
      if (!(cutoff > 0.0 && local->rc >= cutoff && std::isfinite(local->rc)))
        PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
      primary = std::move(local);
    } else {
      if (cutoff != primary->domain_cutoff() || local->rc != primary->rc)
        PRINT_INPUT_ERROR("Potential cutoffs differ between partitions.");
      partitioned_.back().copies.push_back(std::move(local));
    }
  }
  return primary;
}

std::unique_ptr<Potential> Force::create_spin_partitions(const NEP_Spin_Model_File& file)
{
  auto potential = spin_runtime_->create_potential(file, 0);
  for (int p = 1; p < multigpu_->number_of_partitions(); ++p) {
    gpu_detail::Device_Guard guard(multigpu_->device_id(p));
    partitioned_.back().copies.push_back(std::make_unique<NEP_Spin>(file, 0, false));
  }
  return potential;
}

void Force::compute_spin_partitions(Box& box)
{
  auto& primary = static_cast<NEP_Spin&>(partition_potential(0, 0));
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int p = local_atoms.index;
    auto& part = multigpu_->partition(p);
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms) {
      auto& model = static_cast<NEP_Spin&>(partition_potential(0, p));
      const auto domain = part.force_domain(box);
      model.compute_large_box(
        domain,
        candidate_list(part.neighbor_manager, domain.num_centers),
        part.local_spin.data(),
        atom.mforce_per_atom.data());
    }
    primary.save_force_snapshot(atom, p, local_atoms.stream);
  }
}
