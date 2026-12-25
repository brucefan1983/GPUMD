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

const MultiGPU::State_Route*
MultiGPU::state_routes(const std::shared_ptr<Atom_Layout>& old, const Atom_Layout& next)
{
  if (old->label < 0 && old->generation + 1 == next.generation)
    return migration_;
  if (remap_source_.lock() != old) {
    build_routes(remap_, next.ids, old.get());
    remap_source_ = old;
  }
  return remap_;
}

void MultiGPU::build_routes(
  State_Route* routes, const std::vector<std::vector<int>>& target, const Atom_Layout* source)
{
  const int count = number_of_partitions_;
  std::vector<int> owner(number_of_atoms(), -1), index(number_of_atoms());
  std::vector<int> send[max_partitions], receive[max_partitions];
  for (int p = 0; p < count; ++p) {
    auto& route = routes[p];
    const auto& ids = source ? source->ids[p] : partitions_[p].cpu_global_id;
    route.active = !source || ids != target[p];
    if (!route.active)
      continue;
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
    if (routes[p].active) {
      int offsets[max_partitions] = {};
      for (int id : target[p]) {
        if (id < 0 || id >= number_of_atoms() || owner[id] < 0)
          PRINT_INPUT_ERROR("Per-atom state lost an atom during migration.");
        ++offsets[owner[id]];
      }
      int start = 0;
      for (int q = 0; q < count; ++q) {
        const int size = offsets[q];
        offsets[q] = start;
        start += size;
      }
      for (size_t i = 0; i < target[p].size(); ++i) {
        const int id = target[p][i];
        const int q = owner[id];
        send[q].push_back(index[id]);
        receive[p][i] = offsets[q]++;
      }
    }
    for (int q = 0; q < count; ++q)
      routes[q].starts[p + 1] = send[q].size();
  }
  for (int p = 0; p < count; ++p) {
    auto& route = routes[p];
    if (!route.active)
      continue;
    if (source && send[p].size() != source->ids[p].size())
      PRINT_INPUT_ERROR("Inconsistent state transfer size.");
    gpu_detail::Device_Guard guard(device_id(p));
    route.pack.resize_reuse(send[p].size());
    route.unpack.resize_reuse(receive[p].size());
    route.pack.copy_from_host_async(send[p].data(), stream(p));
    route.unpack.copy_from_host_async(receive[p].data(), stream(p));
  }
  for (int p = 0; p < count; ++p)
    if (routes[p].active)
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
    build_routes(samples.routes.data(), samples.ids, nullptr);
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
  transfer_state(samples.routes.data(), samples.ids, bytes);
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
  int p, const State_Route& route, size_t n, size_t bytes, size_t planes, const void* field)
{
  gpu_detail::Device_Guard guard(device_id(p));
  auto* send = state_buffer(state_send_[p], n * bytes);
  if (n)
    reorder_state<true>(n, bytes, planes, route.pack.data(), field, send, stream(p));
}

void MultiGPU::transfer_state(
  const State_Route* route, const std::vector<std::vector<int>>& target, size_t bytes)
{
  const int count = number_of_partitions_;
  order_partition_streams(route);
  for (int p = 0; p < count; ++p) {
    if (!route[p].active)
      continue;
    auto& part = partitions_[p];
    gpu_detail::Device_Guard guard(part.device_id);
    const size_t expected = target[p].size() * bytes;
    auto* dst = state_buffer(state_receive_[p], expected);
    const size_t sent = route[p].starts[count] * bytes;
    size_t offset = state_send_[p].size() - sent;
    if (offset)
      receive(p, p, state_send_[p].data() + sent, dst, offset);
    for (int q = 0; q < count; ++q) {
      const auto& src = route[q];
      const size_t size = (src.starts[p + 1] - src.starts[p]) * bytes;
      if (src.active && size) {
        receive(q, p, state_send_[q].data() + src.starts[p] * bytes, dst + offset, size);
        offset += size;
      }
    }
    if (offset != expected)
      PRINT_INPUT_ERROR("Invalid migration of per-atom state.");
  }
  order_partition_streams(route);
}

void MultiGPU::unpack_state(
  int p, const State_Route& route, size_t n, size_t bytes, size_t planes, void* field)
{
  if (n)
    reorder_state<false>(
      n, bytes, planes, route.unpack.data(), state_receive_[p].data(), field, stream(p));
}
