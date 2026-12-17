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

#pragma once
#include "force/partition/distributed_fft.cuh"
#include "pppm_mesh.cuh"
#include "pppm_spectrum.cuh"
#include <vector>

class PPPMPartition
{
public:
  template <typename Charge, typename Derivative>
  void find_force(
    Partition::Step& step,
    const Box& box,
    int axis,
    const PPPM::Para& para,
    int fields,
    Charge&& charge,
    Derivative&& derivative,
    bool neutralize = true,
    PPPMChannel channel = PPPMChannel::Charge)
  {
    if (fields != 4 && fields != 10)
      PRINT_INPUT_ERROR("Partitioned PPPM requires four or ten fields.");
    interpolated_.resize(step.num_partitions());
    Buffers buffers;
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      const auto part = step.local(p);
      auto& q = charge(p);
      auto& d = derivative(p);
      if (
        d.device_id() != step.device(p) ||
        d.size() < static_cast<size_t>(part.layout.num_owned()) || d.data() == q.data())
        PRINT_INPUT_ERROR("Invalid PPPM owned charge derivative buffer.");
      buffers.charge.bind(p, q);
      buffers.derivative.bind(p, d);
      auto& values = interpolated_[p];
      const size_t required = static_cast<size_t>(part.layout.num_owned()) * fields;
      if (values.device_id() != step.device(p) || values.size() < required) {
        const size_t current = values.device_id() == step.device(p) ? values.size() : 0;
        values.resize(
          Partition::grow_capacity(current, required, part.atoms.potential.size() * fields));
      }
      buffers.values.bind(p, values);
    }
    solve(step, box, axis, para, fields, buffers, neutralize, channel);
  }

private:
  struct Buffers {
    Partition::Field charge;
    Partition::Field derivative;
    Partition::Field values;
  };

  void solve(
    Partition::Step& step,
    const Box& box,
    int axis,
    const PPPM::Para& para,
    int fields,
    const Buffers& buffers,
    bool neutralize,
    PPPMChannel channel);

  PPPMMesh mesh_;
  DistributedFFT charge_fft_;
  DistributedFFT field_fft_;
  PPPMSpectrum spectrum_;
  std::vector<GPU_Vector<float>> interpolated_;
};
