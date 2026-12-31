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
#include "utilities/gpu_vector.cuh"

static __device__ __forceinline__ double
verlet_velocity(double v, double force, double mass_inv, double time_step_half)
{
  return v + force * mass_inv * time_step_half;
}

void velocity_verlet_free(
  bool first_step,
  int n,
  double time_step,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& position,
  GPU_Vector<double>& velocity,
  const GPU_Vector<double>& force,
  gpuStream_t stream,
  double position_fraction = 1.0);
