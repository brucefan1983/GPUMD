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
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_vector.cuh"

struct Gradients {
  void allocate(int Nc, int num_variables)
  {
    grad_sum.resize(static_cast<size_t>(Nc) * num_variables);
    local_sum.resize(num_variables);
  }
  GPU_Pinned_Vector<double> host_sum;
  GPU_Vector<double> peer_sum; // One row per remote device, allocated only on device zero.
  GPU_Vector<double> grad_sum;
  GPU_Vector<double> local_sum; // deterministic per-device configuration sum
};
