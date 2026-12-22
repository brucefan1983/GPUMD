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

#include "multigpu/multigpu.cuh"

class TransportBuffer
{
public:
  void initialize(MultiGPU* devices, size_t length, const double* initial = nullptr)
  {
    const int count = devices ? devices->number_of_partitions() : 1;
    local_.resize(count);
    for (int p = 0; p < count; ++p) {
      gpu_detail::Device_Guard guard(devices ? devices->device_id(p) : 0, devices != nullptr);
      local_[p].resize(length);
      if (initial) {
        local_[p].copy_from_host(initial);
      }
    }
  }

  int count() const { return local_.size(); }
  GPU_Vector<double>& operator[](int p) { return local_[p]; }

  void sum(std::vector<double>& total)
  {
    total.resize(local_[0].size());
    local_[0].copy_to_host(total.data());
    if (count() == 1) {
      return;
    }
    partial_.resize(total.size());
    for (int p = 1; p < count(); ++p) {
      gpu_detail::Device_Guard guard(local_[p].device_id());
      local_[p].copy_to_host(partial_.data());
      for (size_t i = 0; i < total.size(); ++i) {
        total[i] += partial_[i];
      }
    }
  }

  void sum_to_all()
  {
    if (count() == 1)
      return;
    sum(total_);
    for (auto& values : local_) {
      gpu_detail::Device_Guard guard(values.device_id());
      values.copy_from_host(total_.data());
    }
  }

  double* merge()
  {
    if (count() > 1) {
      sum(total_);
      local_[0].copy_from_host(total_.data());
    }
    return local_[0].data();
  }

private:
  std::vector<GPU_Vector<double>> local_;
  std::vector<double> total_, partial_;
};
