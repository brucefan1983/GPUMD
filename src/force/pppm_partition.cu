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

#include "pppm_partition.cuh"
#include "utilities/common.cuh"

namespace
{
__global__ void add_reciprocal(
  int owned,
  size_t stride,
  int fields,
  const float* values,
  const float* charge,
  float prefactor,
  float self,
  const double* totals,
  float scale,
  float* derivative,
  double* potential,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned)
    return;

  const float* v = values + static_cast<size_t>(i) * fields;
  const float q = prefactor * charge[i];
  derivative[i] = 2.0f * prefactor * v[0];
  for (int d = 0; d < 3; ++d)
    force[i + d * stride] += 2.0f * q * v[1 + d];

  potential[i] += fields == 4 ? totals[0] * scale : q * v[0];
  if (self != 0.0f) {
    potential[i] += double(self) * q * q / 12.0;
    derivative[i] += self * q / 6.0f;
  }
  const int index[6] = {0, 1, 2, 3, 5, 4};
#pragma unroll
  for (int d = 0; d < 6; ++d) {
    const double value = fields == 4 ? totals[1 + d] * scale : q * v[4 + d];
    virial[i + index[d] * stride] += value;
    if (d >= 3)
      virial[i + (index[d] + 3) * stride] += value;
  }
}
} // namespace

void PPPMPartition::solve(
  Partition::Step& step,
  const Box& box,
  int axis,
  const PPPM::Para& para,
  int fields,
  const Buffers& buffers,
  bool neutralize,
  PPPMChannel channel)
{
  const bool dispersion = channel == PPPMChannel::Dispersion;
  const int count = step.num_partitions();
  const FFTLayout grid(para.K, axis, count, 1);
  const FFTLayout batch(para.K, axis, count, fields);
  mesh_.assign(step, grid, box, fields, buffers.charge, !dispersion && neutralize);
  mesh_.deposit(step, charge_fft_);
  charge_fft_.forward();
  spectrum_.compute(para, batch, step.is_emulated(), charge_fft_, field_fft_, channel);
  field_fft_.inverse();
  mesh_.interpolate(step, field_fft_, buffers.values);

  const float scale = dispersion ? 1.0f / step.num_atoms() : para.potential_factor;
  const float a2 = para.alpha * para.alpha;
  for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
    const auto part = step.local(p);
    const int owned = part.layout.num_owned();
    const auto& atoms = part.atoms;
    add_reciprocal<<<(owned - 1) / 128 + 1, 128, 0, part.stream>>>(
      owned,
      atoms.potential.size(),
      fields,
      buffers.values(p).data(),
      buffers.charge(p).data(),
      dispersion ? 1.0f : K_C_SP,
      dispersion ? a2 * a2 * a2 : 0.0f,
      fields == 4 ? spectrum_.totals(p) : nullptr,
      scale,
      buffers.derivative(p).data(),
      atoms.potential.data(),
      atoms.force.data(),
      atoms.virial.data());
    GPU_CHECK_KERNEL
  }
}
