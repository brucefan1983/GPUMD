#include "correlation.cuh"
#include "multigpu/multigpu.cuh"

void CorrelationHistory::initialize(
  MultiGPU& devices,
  int steps,
  const std::vector<Group>& groups,
  int method,
  int group,
  const std::vector<double>* mass,
  int direction)
{
  steps_ = steps;
  direction_ = direction;
  if (method < 0) {
    add_group(devices, 0, devices.number_of_atoms(), nullptr, mass);
    return;
  }
  const Group& g = groups[method];
  groups_ = group < 0 ? g.number : 1;
  const int first = group < 0 && direction_ >= 0 ? 1 : 0;
  for (int i = first; i < groups_; ++i) {
    const int id = group < 0 ? i : group;
    add_group(devices, i, g.cpu_size[id], g.cpu_contents.data() + g.cpu_size_sum[id], mass);
  }
}

void CorrelationHistory::initialize(MultiGPU& devices, int steps, const std::vector<int>& ids)
{
  steps_ = steps;
  add_group(devices, 0, ids.size(), ids.data(), nullptr);
}

void CorrelationHistory::add_group(
  MultiGPU& devices, int group, int n, const int* ids, const std::vector<double>* mass)
{
  const int count = devices.number_of_partitions();
  for (int p = 0; p < count; ++p) {
    const int start = static_cast<size_t>(n) * p / count;
    const int end = static_cast<size_t>(n) * (p + 1) / count;
    if (start == end) {
      continue;
    }
    blocks_.emplace_back();
    auto& block = blocks_.back();
    block.device = devices.partition(p).device_id;
    block.group = group;
    gpu_detail::Device_Guard guard(block.device);
    block.ids.resize(end - start);
    for (int i = start; i < end; ++i) {
      block.ids[i - start] = ids ? ids[i] : i;
    }
    if (mass) {
      std::vector<double> weights(block.ids.size());
      for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (*mass)[block.ids[i]];
      }
      block.mass.resize(weights.size());
      block.mass.copy_from_host(weights.data());
    }
    for (int i = 0; i < (direction_ < 0 ? 3 : 6); ++i) {
      block.frame[i].resize(block.ids.size() * steps_);
    }
    for (int i = 0; i < (direction_ < 0 ? 3 : 4); ++i) {
      block.sum[i].resize(steps_, 0.0);
    }
  }
}

void CorrelationHistory::Block::store(
  int step, const std::vector<double>& values, int n, int direction)
{
  const int tensor[3][3] = {{0, 3, 4}, {6, 1, 5}, {7, 8, 2}};
  std::vector<double> selected(ids.size());
  for (int d = 0; d < 3; ++d) {
    const size_t component = direction < 0 ? d : tensor[direction][d];
    for (size_t i = 0; i < ids.size(); ++i) {
      selected[i] = values[n * component + ids[i]];
    }
    frame[direction < 0 ? d : d + 3].copy_from_host(selected.data(), ids.size(), ids.size() * step);
  }
}

void CorrelationHistory::sample_position(MultiGPU& devices, int sample)
{
  std::vector<double> position;
  devices.gather(&Atom::unwrapped_position, position);
  const int step = sample % steps_;
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    block.store(step, position, devices.number_of_atoms(), -1);
    if (sample >= steps_ - 1) {
      block.find_msd(steps_, step);
    }
  }
}

void CorrelationHistory::sample_velocity(MultiGPU& devices, int sample)
{
  std::vector<double> velocity, virial;
  devices.gather(&Atom::velocity_per_atom, velocity);
  if (direction_ >= 0) {
    devices.gather(&Atom::virial_per_atom, virial);
  }
  const int step = sample % steps_;
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    block.store(step, velocity, devices.number_of_atoms(), -1);
    if (direction_ >= 0) {
      block.store(step, virial, devices.number_of_atoms(), direction_);
    }
    if (sample >= steps_ - 1) {
      if (direction_ >= 0) {
        block.find_k(steps_, step);
      } else if (block.mass.size()) {
        block.find_mass_vac(steps_, step);
      } else {
        block.find_vac(steps_, step);
      }
    }
  }
}

void CorrelationHistory::read(
  int component, GPU_Vector<double>& single, std::vector<double>& output)
{
  if (steps_ == 0) {
    single.copy_to_host(output.data());
    return;
  }
  output.assign(static_cast<size_t>(steps_) * groups_, 0.0);
  std::vector<double> local(steps_);
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    block.sum[component].copy_to_host(local.data());
    for (int i = 0; i < steps_; ++i) {
      output[static_cast<size_t>(block.group) * steps_ + i] += local[i];
    }
  }
}
