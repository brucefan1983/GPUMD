#include "multigpu.cuh"
#include "utilities/common.cuh"
#include <algorithm>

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
      partitions_[p].stream.synchronize();
  return partial_sums_.data();
}

void MultiGPU::reduce_sum(
  const GPU_Vector<double>* partial, double* totals, size_t width, bool include_empty)
{
  const auto* values = read_partials(partial, width, include_empty);
  std::fill_n(totals, width, 0.0);
  for (int p = 0; p < number_of_partitions_; ++p) {
    if (!include_empty && !local_atom(p).number_of_atoms)
      continue;
    for (size_t i = 0; i < width; ++i)
      totals[i] += values[width * p + i];
  }
}

void MultiGPU::find_thermo(
  int effective_atoms,
  double volume,
  GPU_Vector<double>& thermo,
  const GPU_Vector<double>* virial,
  const GPU_Vector<double>* potential,
  double* host,
  int count,
  bool publish,
  double* sample)
{
  if (!publish && !sample && !host)
    return;
  if (host && (count < 1 || count > 8))
    PRINT_INPUT_ERROR("Invalid number of thermodynamic properties.");
  const int properties = publish || sample ? 8 : count;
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
      potential ? potential[p] : atom.potential_per_atom,
      atom.velocity_per_atom,
      virial ? virial[p] : atom.virial_per_atom,
      local_thermo(p),
      stream(p),
      properties);
    if (distributed())
      part.thermo.copy_to_host_async(host_thermo_.data() + 8 * p, properties, stream(p));
  }
  if (!distributed()) {
    if (sample)
      thermo.copy_to_host(sample, 8);
    if (host)
      thermo.copy_to_host(host, count);
    return;
  }
  double total[8] = {};
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    if (!part.atom.number_of_atoms)
      continue;
    part.stream.synchronize();
    for (int i = 0; i < properties; ++i)
      total[i] += host_thermo_[8 * p + i];
  }
  if (sample)
    std::copy_n(total, 8, sample);
  if (host)
    std::copy_n(total, count, host);
  if (!publish)
    return;
  gpu_detail::Device_Guard guard(0);
  thermo.copy_from_host(total, 8);
  CHECK(gpuStreamSynchronize(nullptr));
}
