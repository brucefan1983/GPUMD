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

#include "many_body.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

static __global__ void filter_neighbors(
  int num_centers,
  size_t stride,
  const Box box,
  float rc_square,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int* __restrict__ candidate_count,
  const int* __restrict__ candidates,
  int* NN,
  int* NL)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_centers)
    return;

  const double xi = x[i], yi = y[i], zi = z[i];
  int count = 0;
  for (int k = 0; k < candidate_count[i]; ++k) {
    const int j = candidates[k * stride + i];
    float dx = x[j] - xi;
    float dy = y[j] - yi;
    float dz = z[j] - zi;
    apply_mic(box, dx, dy, dz);
    if (dx * dx + dy * dy + dz * dz < rc_square) {
      NL[count++ * stride + i] = j;
    }
  }
  NN[i] = count;
}

void ManyBodyData::find_neighbors(const LocalPartition& local, const Box& box, double rc)
{
  const auto& neighbors = local.neighbors;
  const size_t stride = neighbors.stride();
  const size_t slots = neighbors.NL.size();
  if (NN.size() < stride)
    NN.resize(stride);
  if (NL.size() < slots) {
    NL.resize(slots);
    f12x.resize(slots);
    f12y.resize(slots);
    f12z.resize(slots);
  }

  const int num_centers = local.layout.num_centers();
  const size_t local_stride = local.atoms.position_stride();
  const double* position = local.atoms.position.data();
  filter_neighbors<<<(num_centers - 1) / 128 + 1, 128, 0, local.stream>>>(
    num_centers,
    stride,
    box,
    rc * rc,
    position,
    position + local_stride,
    position + 2 * local_stride,
    neighbors.NN.data(),
    neighbors.NL.data(),
    NN.data(),
    NL.data());
  GPU_CHECK_KERNEL
}

static __global__ void find_force_and_virial(
  int num_owned,
  int num_centers,
  size_t stride,
  size_t result_stride,
  const Box box,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const double* __restrict__ f12x,
  const double* __restrict__ f12y,
  const double* __restrict__ f12z,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_owned)
    return;

  const double xi = x[i], yi = y[i], zi = z[i];
  double fx = 0.0, fy = 0.0, fz = 0.0;
  double sxx = 0.0, syy = 0.0, szz = 0.0;
  double sxy = 0.0, sxz = 0.0, syz = 0.0;
  double syx = 0.0, szx = 0.0, szy = 0.0;
  for (int k = 0; k < NN[i]; ++k) {
    const size_t ij = k * stride + i;
    const int j = NL[ij];
    if (j < 0 || j >= num_centers) {
      printf("Invalid neighbor %d for atom %d.\n", j, i);
      return;
    }
    double dx = x[j] - xi;
    double dy = y[j] - yi;
    double dz = z[j] - zi;
    apply_mic(box, dx, dy, dz);

    int reverse = 0;
    while (reverse < NN[j] && NL[reverse * stride + j] != i)
      ++reverse;
    if (reverse == NN[j]) {
      printf("Missing reverse neighbor %d for atom %d.\n", i, j);
      return;
    }
    const size_t ji = reverse * stride + j;
    const double f21x = f12x[ji], f21y = f12y[ji], f21z = f12z[ji];
    fx += f12x[ij] - f21x;
    fy += f12y[ij] - f21y;
    fz += f12z[ij] - f21z;
    sxx += dx * f21x;
    syy += dy * f21y;
    szz += dz * f21z;
    sxy += dx * f21y;
    sxz += dx * f21z;
    syz += dy * f21z;
    syx += dy * f21x;
    szx += dz * f21x;
    szy += dz * f21y;
  }

  force[i] += fx;
  force[i + result_stride] += fy;
  force[i + 2 * result_stride] += fz;
  virial[i] += sxx;
  virial[i + result_stride] += syy;
  virial[i + 2 * result_stride] += szz;
  virial[i + 3 * result_stride] += sxy;
  virial[i + 4 * result_stride] += sxz;
  virial[i + 5 * result_stride] += syz;
  virial[i + 6 * result_stride] += syx;
  virial[i + 7 * result_stride] += szx;
  virial[i + 8 * result_stride] += szy;
}

void ManyBodyData::find_properties(const LocalPartition& local, const Box& box) const
{
  const auto& atoms = local.atoms;
  const int num_owned = local.layout.num_owned();
  const size_t local_stride = atoms.position_stride();
  const double* position = atoms.position.data();
  find_force_and_virial<<<(num_owned - 1) / 64 + 1, 64, 0, local.stream>>>(
    num_owned,
    local.layout.num_centers(),
    local.neighbors.stride(),
    atoms.result_stride(),
    box,
    NN.data(),
    NL.data(),
    f12x.data(),
    f12y.data(),
    f12z.data(),
    position,
    position + local_stride,
    position + 2 * local_stride,
    atoms.force.data(),
    atoms.virial.data());
  GPU_CHECK_KERNEL
}
