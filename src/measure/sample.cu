#include "multigpu/local_atoms.cuh"
#include "sample.cuh"

static __global__ void gpu_sum(const int N, const double* g_data, double* g_data_sum)
{
  int number_of_rounds = (N - 1) / 1024 + 1;
  __shared__ double s_data[1024];
  s_data[threadIdx.x] = 0.0;
  for (int round = 0; round < number_of_rounds; ++round) {
    int n = threadIdx.x + round * 1024;
    if (n < N) {
      s_data[threadIdx.x] += g_data[n + blockIdx.x * N];
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_data[threadIdx.x] += s_data[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    g_data_sum[blockIdx.x] = s_data[0];
  }
}

void Measure_Sample::begin()
{
  virial_ready_ = false;
  structure_ready_ = false;
  for (auto& field : fields_)
    field.valid = false;
  for (auto& part : parts_)
    part.cutoff = -1;
}

void Measure_Sample::prepare_virial(MultiGPU* gpu, int components)
{
  if (total_.size() >= size_t(components))
    return;
  total_.resize(components);
  partial_.resize(gpu ? gpu->number_of_partitions() : 1);
  for (size_t p = 0; p < partial_.size(); ++p) {
    gpu_detail::Device_Guard guard(gpu ? gpu->device_id(p) : 0, gpu != nullptr);
    partial_[p].resize(components);
  }
}

const std::vector<double>& Measure_Sample::virial(MultiGPU* gpu, GPU_Vector<double>& data)
{
  if (virial_ready_)
    return total_;
  for (size_t p = 0; p < partial_.size(); ++p) {
    auto& local = gpu ? gpu->local_atom(p).virial_per_atom : data;
    const int n = gpu ? gpu->local_atom(p).number_of_atoms : local.size() / 9;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(gpu ? gpu->device_id(p) : 0, gpu != nullptr);
    const auto stream = gpu ? gpu->stream(p) : nullptr;
    gpu_sum<<<total_.size(), 1024, 0, stream>>>(n, local.data(), partial_[p].data());
    GPU_CHECK_KERNEL
  }
  if (gpu)
    gpu->reduce_sum(partial_.data(), total_.data(), total_.size());
  else
    partial_[0].copy_to_host(total_.data());
  virial_ready_ = true;
  return total_;
}

Measure_Sample::Field& Measure_Sample::find(Number number, Scalar scalar, int method, int group)
{
  if (method < 0)
    group = -1;
  for (auto& field : fields_)
    if (
      field.number == number && field.scalar == scalar && field.method == method &&
      field.group == group)
      return field;
  fields_.emplace_back();
  auto& field = fields_.back();
  field.number = number;
  field.scalar = scalar;
  field.method = method;
  field.group = group;
  return field;
}

template <typename T>
static __global__ void
pack_group(int count, int n, int width, const int* ids, const T* data, T* packed)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < count)
    for (int d = 0; d < width; ++d)
      packed[i + size_t(d) * count] = data[ids[i] + size_t(d) * n];
}

template <typename T>
static void read_group(
  MultiGPU& gpu,
  GPU_Vector<T> Atom::* field,
  int method,
  int group,
  const std::vector<T>* full,
  std::vector<T>& values,
  std::vector<GPU_Vector<T>>& packed,
  int& previous,
  std::vector<int>& index)
{
  const auto& global = gpu.groups()[method];
  const int total = global.cpu_size[group];
  if (!total) {
    values.clear();
    return;
  }
  if (full) {
    const size_t n = gpu.number_of_atoms();
    const size_t width = full->size() / n;
    values.resize(width * total);
    for (int i = 0; i < total; ++i) {
      const int id = global.cpu_contents[global.cpu_size_sum[group] + i];
      for (size_t d = 0; d < width; ++d)
        values[i + d * total] = (*full)[id + d * n];
    }
    return;
  }
  if (previous != method) {
    index.resize(gpu.number_of_atoms());
    for (int g = 0; g < global.number; ++g)
      for (int i = 0; i < global.cpu_size[g]; ++i)
        index[global.cpu_contents[global.cpu_size_sum[g] + i]] = i;
    previous = method;
  }
  packed.resize(gpu.number_of_partitions());
  size_t width = 0;
  int written = 0;
  for (auto local : local_atoms(&gpu)) {
    const auto& g = local.groups()[method];
    const int count = g.cpu_size[group];
    if (!count)
      continue;
    const size_t n = local.atom.number_of_atoms;
    auto& source = local.atom.*field;
    if (!width) {
      width = source.size() / n;
      values.resize(width * total);
    }
    if (!width || source.size() != width * n)
      PRINT_INPUT_ERROR("Invalid group field size.");
    auto& buffer = packed[local.index];
    buffer.resize_reuse(width * count);
    pack_group<<<(count - 1) / 128 + 1, 128, 0, local.stream>>>(
      count, n, width, g.contents.data() + g.cpu_size_sum[group], source.data(), buffer.data());
    GPU_CHECK_KERNEL
    written += count;
  }
  if (written != total)
    PRINT_INPUT_ERROR("Inconsistent group size across partitions.");
  std::vector<T> host;
  for (auto local : local_atoms(&gpu)) {
    const auto& g = local.groups()[method];
    const int count = g.cpu_size[group];
    if (!count)
      continue;
    host.resize(width * count);
    CHECK(gpuStreamSynchronize(local.stream));
    packed[local.index].copy_to_host(host.data());
    const auto& ids = gpu.partition(local.index).cpu_global_id;
    for (int i = 0; i < count; ++i) {
      const int id = ids[g.cpu_contents[g.cpu_size_sum[group] + i]];
      const int row = index[id];
      if (row >= total || global.cpu_label[id] != group)
        PRINT_INPUT_ERROR("Invalid group atom index.");
      for (size_t d = 0; d < width; ++d)
        values[row + d * total] = host[i + d * count];
    }
  }
}

const std::vector<double>& Measure_Sample::get(MultiGPU& gpu, Number key, int method, int group)
{
  auto& full = find(key, nullptr, -1, -1);
  auto& values = key == &Atom::position_per_atom ? structure_.position : full.values;
  if (method < 0) {
    if (!full.valid)
      gpu.gather(key, values);
    full.valid = true;
    return values;
  }
  auto& selected = find(key, nullptr, method, group);
  if (!selected.valid)
    read_group(
      gpu,
      key,
      method,
      group,
      full.valid ? &values : nullptr,
      selected.values,
      packed_double_,
      method_,
      group_index_);
  selected.valid = true;
  return selected.values;
}

const std::vector<float>& Measure_Sample::get(MultiGPU& gpu, Scalar key, int method, int group)
{
  auto& full = find(nullptr, key, -1, -1);
  if (method < 0) {
    if (!full.valid)
      gpu.gather(key, full.floats);
    full.valid = true;
    return full.floats;
  }
  auto& selected = find(nullptr, key, method, group);
  if (!selected.valid)
    read_group(
      gpu,
      key,
      method,
      group,
      full.valid ? &full.floats : nullptr,
      selected.floats,
      packed_float_,
      method_,
      group_index_);
  selected.valid = true;
  return selected.floats;
}

Structure_Partition&
Measure_Sample::structure(MultiGPU& gpu, const Atom& atom, const Box& box, double cutoff, int p)
{
  if (!structure_ready_) {
    get(gpu, &Atom::position_per_atom);
    structure_.prepare(gpu, box, cutoff);
    if (parts_.empty())
      parts_ = std::vector<Structure_Partition>(gpu.number_of_partitions());
    structure_ready_ = true;
  }
  auto& part = parts_[p];
  if (part.cutoff != cutoff) {
    const double radius = cutoff * box.get_area(gpu.partition_direction()) / box.get_volume() +
                          16.0 * std::numeric_limits<float>::epsilon();
    part.prepare(structure_, atom, p, radius);
    part.cutoff = cutoff;
  }
  return part;
}
