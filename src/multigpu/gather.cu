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
  if (!distributed()) {
    auto& data = source ? source[0] : (*atom_).*field;
    values.resize(data.size());
    data.copy_to_host(values.data());
    return;
  }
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
