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

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once
#include "utilities/gpu_macro.cuh"

static __device__ void
add_bec_pair(int i, int j, int owned, const float* r12, const float* f12, float* bec)
{
  float value[9];
  for (int d = 0; d < 9; ++d)
    value[d] = 0.5f * (r12[d / 3] * f12[d % 3]);
  if (i < owned) {
    for (int d = 0; d < 9; ++d)
      atomicAdd(bec + size_t(d) * owned + i, value[d]);
  }
  if (j < owned) {
    for (int d = 0; d < 9; ++d)
      atomicAdd(bec + size_t(d) * owned + j, -value[d]);
  }
}
