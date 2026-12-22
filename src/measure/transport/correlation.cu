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

#include "correlation.cuh"

static __global__ void store_frame(
  int n, const int* ids, size_t stride, const double* data, double* x, double* y, double* z)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int j = ids ? ids[i] : i;
    x[i] = data[j];
    y[i] = data[stride + j];
    z[i] = data[2 * stride + j];
  }
}

void Correlation_Series::store(int step, const GPU_Vector<double>& values, const int* ids) const
{
  if (!count)
    return;
  const size_t offset = static_cast<size_t>(step) * count;
  store_frame<<<(count - 1) / 128 + 1, 128>>>(
    count, ids, values.size() / 3, values.data(), x + offset, y + offset, z + offset);
  GPU_CHECK_KERNEL
}

static __global__ void
correlate(Correlation_Series series, int step, bool displacement, const double* mass)
{
  const int tid = threadIdx.x;
  const int frame = blockIdx.x;
  const size_t current = static_cast<size_t>(step) * series.count;
  const size_t other = static_cast<size_t>(frame) * series.count;
  double x = 0.0, y = 0.0, z = 0.0;
  if (displacement) {
    for (int i = tid; i < series.count; i += 128) {
      const double dx = series.x[current + i] - series.x[other + i];
      const double dy = series.y[current + i] - series.y[other + i];
      const double dz = series.z[current + i] - series.z[other + i];
      x += dx * dx;
      y += dy * dy;
      z += dz * dz;
    }
  } else if (mass) {
    for (int i = tid; i < series.count; i += 128) {
      x += mass[i] * series.x[current + i] * series.x[other + i];
      y += mass[i] * series.y[current + i] * series.y[other + i];
      z += mass[i] * series.z[current + i] * series.z[other + i];
    }
  } else {
    for (int i = tid; i < series.count; i += 128) {
      x += series.x[current + i] * series.x[other + i];
      y += series.y[current + i] * series.y[other + i];
      z += series.z[current + i] * series.z[other + i];
    }
  }

  __shared__ double sx[128], sy[128], sz[128];
  sx[tid] = x;
  sy[tid] = y;
  sz[tid] = z;
  __syncthreads();
  for (int offset = 64; offset > 0; offset >>= 1) {
    if (tid < offset) {
      sx[tid] += sx[tid + offset];
      sy[tid] += sy[tid + offset];
      sz[tid] += sz[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int lag = frame <= step ? step - frame : step + gridDim.x - frame;
    series.sum_x[lag] += sx[0];
    series.sum_y[lag] += sy[0];
    series.sum_z[lag] += sz[0];
  }
}

void Correlation_Series::find_msd(int steps, int step) const
{
  correlate<<<steps, 128>>>(*this, step, true, nullptr);
  GPU_CHECK_KERNEL
}

void Correlation_Series::find_vac(int steps, int step, const double* mass) const
{
  correlate<<<steps, 128>>>(*this, step, false, mass);
  GPU_CHECK_KERNEL
}
