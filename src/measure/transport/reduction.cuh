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

#include "utilities/gpu_macro.cuh"
#include <cstddef>

template <int N>
struct TransportSum {
  const double* device;
  double values[N];

  __device__ double operator[](int i) const { return device ? device[i] : values[i]; }
};

void sum_components(
  size_t n,
  int components,
  const double* values,
  double* sums,
  size_t stride = 1,
  gpuStream_t stream = nullptr);
void remove_mean_force(
  int n, int total, double* force, TransportSum<3> sums, gpuStream_t stream = nullptr);
