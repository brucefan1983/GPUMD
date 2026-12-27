#include "measure/sample.cuh"
#include "measure/transport/correlation.cuh"
#include "multigpu.cuh"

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
    route.pack.resize_reuse(send[p].size());
    route.unpack.resize_reuse(receive[p].size());
    route.pack.copy_from_host_async(send[p].data(), stream(p));
    route.unpack.copy_from_host_async(receive[p].data(), stream(p));
  }
  for (int p = 0; p < count; ++p)
    partitions_[p].stream.synchronize();
}

static unsigned char* state_buffer(GPU_Vector<unsigned char>& buffer, size_t bytes)
{
  if (buffer.size() != bytes)
    buffer.resize_reuse(bytes);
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

void CorrelationHistory::initialize_blocks(
  const std::vector<Group>& groups, int method, int group, const std::vector<double>* mass)
{
  if (method < 0) {
    add_group(0, devices_->number_of_atoms(), nullptr, mass);
    return;
  }
  const auto& selection = groups[method];
  for (int i = first_group(); i < group_count(); ++i) {
    const int label = all_groups_ ? i : group;
    if (selection.cpu_size[label])
      add_group(
        i,
        selection.cpu_size[label],
        selection.cpu_contents.data() + selection.cpu_size_sum[label],
        mass);
  }
}

void CorrelationHistory::add_group(
  int group, int n, const int* ids, const std::vector<double>* mass)
{
  const int count = devices_->number_of_partitions();
  samples_.ids.resize(count);
  for (int p = 0; p < count; ++p) {
    const int start = static_cast<size_t>(n) * p / count;
    const int end = static_cast<size_t>(n) * (p + 1) / count;
    if (start == end)
      continue;
    blocks_.emplace_back();
    auto& block = blocks_.back();
    block.stream = devices_->stream(p);
    block.group = group;
    gpu_detail::Device_Guard guard(devices_->device_id(p));
    auto& selected = samples_.ids[p];
    block.allocate(end - start, steps_, 1, direction_ >= 0);
    block.output = {p, selected.size(), block.count, {}};
    for (int i = start; i < end; ++i)
      selected.push_back(ids ? ids[i] : i);
    if (mass) {
      std::vector<double> weights(block.count);
      for (size_t i = 0; i < block.count; ++i)
        weights[i] = (*mass)[selected[block.output.offset + i]];
      block.mass.assign(weights);
    }
    for (int i = 0; i < (direction_ < 0 ? 3 : 6); ++i)
      block.output.fields[i] = block.frame[i].data();
  }
}

void CorrelationHistory::sample_blocks(bool position, int step, bool ready)
{
  const auto field = position ? &Atom::unwrapped_position : &Atom::velocity_per_atom;
  if (blocks_.empty())
    return;
  devices_->sample_atoms(samples_, field, direction_);
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(devices_->device_id(block.output.partition));
    devices_->store_sample(samples_, block.output, step);
    if (ready)
      block.correlate(position, direction_, steps_, step, block.count, 0, 0);
  }
}

void CorrelationHistory::read_blocks(
  std::initializer_list<std::vector<double>*> components, size_t size)
{
  for (auto* values : components)
    values->assign(size, 0.0);
  const size_t width = steps_ * components.size();
  const size_t batch = devices_->number_of_partitions();
  GPU_Pinned_Vector<double> partial(width * std::min(batch, blocks_.size()));
  for (size_t start = 0; start < blocks_.size(); start += batch) {
    const size_t end = std::min(start + batch, blocks_.size());
    for (size_t i = start; i < end; ++i) {
      auto& block = blocks_[i];
      gpu_detail::Device_Guard guard(devices_->device_id(block.output.partition));
      block.sum.copy_to_host_async(partial.data() + (i - start) * width, block.stream);
    }
    for (size_t i = start; i < end; ++i) {
      auto& block = blocks_[i];
      gpu_detail::Device_Guard guard(devices_->device_id(block.output.partition));
      CHECK(gpuStreamSynchronize(block.stream));
      const size_t offset = static_cast<size_t>(block.group) * steps_;
      const double* source = partial.data() + (i - start) * width;
      for (auto* values : components) {
        for (int j = 0; j < steps_; ++j)
          (*values)[offset + j] += source[j];
        source += steps_;
      }
    }
  }
}

Structure_Data Measure_Sample::partition_data(int p)
{
  if (structure_cutoff > gpu_->cutoff())
    PRINT_INPUT_ERROR("Structure cutoff exceeds the partition neighbor radius.");
  if (parts_.empty())
    parts_ = std::vector<Structure_Data::Partition>(gpu_->number_of_partitions());
  auto& part = parts_[p];
  auto& local = gpu_->partition(p);
  part.local = &local;
  part.cells.candidates = candidate_list(local.neighbor_manager, local.num_centers);
  part.cells.global_id = local.local_id.data();
  return {
    local.local_type, local.local_position, part.cells, local.atom.number_of_atoms, nullptr, &part};
}

GPU_Vector<double>& Structure_Data::Partition::clear_histogram(size_t n)
{
  if (histogram.size() != n)
    histogram.resize_reuse(n);
  histogram.fill(0.0);
  return histogram;
}

void Structure_Data::Partition::collect_rows(
  const GPU_Vector<double>& buffer, std::vector<double>& values, size_t columns)
{
  const auto& ids = local->cpu_global_id;
  host.resize(ids.size() * columns);
  buffer.copy_to_host(host.data(), host.size());
  for (size_t i = 0; i < ids.size(); ++i)
    std::copy_n(host.data() + i * columns, columns, values.data() + size_t(ids[i]) * columns);
}
