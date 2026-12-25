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

#include "model/box.cuh"
#include "nep_slab.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_slab.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace
{
constexpr int block_size = 256;

int reduction_blocks(int N) { return std::min(1024, (N - 1) / block_size + 1); }

struct Bounds {
  double lower;
  double upper;

  __device__ void merge(const Bounds& other)
  {
    lower = fmin(lower, other.lower);
    upper = fmax(upper, other.upper);
  }
};

struct Moments {
  double q;
  double z;
  double qz;

  __device__ void merge(const Moments& other)
  {
    q += other.q;
    z += other.z;
    qz += other.qz;
  }
};

template <typename T>
__device__ void reduce_block(T* shared, const T& local)
{
  const int tid = threadIdx.x;
  shared[tid] = local;
  __syncthreads();
  for (int offset = block_size / 2; offset > 0; offset >>= 1) {
    if (tid < offset) {
      shared[tid].merge(shared[tid + offset]);
    }
    __syncthreads();
  }
}

__global__ void find_bounds(int N, const double* position, size_t stride, double* partial)
{
  Bounds local{DBL_MAX, -DBL_MAX};
  for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < N; n += blockDim.x * gridDim.x) {
    const double z = position[n + 2 * stride];
    if (!isfinite(position[n]) || !isfinite(position[n + stride]) || !isfinite(z)) {
      local.merge({-DBL_MAX, DBL_MAX});
    } else {
      local.merge({z, z});
    }
  }
  __shared__ Bounds shared[block_size];
  reduce_block(shared, local);
  if (threadIdx.x == 0) {
    partial[2 * blockIdx.x] = shared[0].lower;
    partial[2 * blockIdx.x + 1] = shared[0].upper;
  }
}

__global__ void finish_bounds(int blocks, const double* partial, double* totals)
{
  Bounds local{DBL_MAX, -DBL_MAX};
  for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
    local.merge({partial[2 * i], partial[2 * i + 1]});
  }
  __shared__ Bounds shared[block_size];
  reduce_block(shared, local);
  if (threadIdx.x == 0) {
    totals[0] = shared[0].lower;
    totals[1] = shared[0].upper;
  }
}

__global__ void find_moments(
  int N, const float* charge, const double* z, double* partial, double origin, bool use_first)
{
  Moments local{0.0, 0.0, 0.0};
  const double z0 = use_first ? z[0] : origin;
  for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < N; n += blockDim.x * gridDim.x) {
    const double q = charge[n];
    const double dz = z[n] - z0;
    local.merge({q, dz, q * dz});
  }
  __shared__ Moments shared[block_size];
  reduce_block(shared, local);
  if (threadIdx.x == 0) {
    partial[3 * blockIdx.x] = shared[0].q;
    partial[3 * blockIdx.x + 1] = shared[0].z;
    partial[3 * blockIdx.x + 2] = shared[0].qz;
  }
}

__global__ void finish_moments(int N, int blocks, const double* partial, double* totals)
{
  Moments local{0.0, 0.0, 0.0};
  for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
    local.merge({partial[3 * i], partial[3 * i + 1], partial[3 * i + 2]});
  }
  __shared__ Moments shared[block_size];
  reduce_block(shared, local);
  if (threadIdx.x == 0) {
    const double mean_q = shared[0].q / N;
    const double mean_z = shared[0].z / N;
    totals[0] = mean_q;
    totals[1] = mean_z;
    totals[2] = shared[0].qz - shared[0].q * mean_z;
  }
}

__global__ void apply_correction(
  int N,
  double factor,
  const float* charge,
  const double* z,
  const double* totals,
  double* potential,
  double* fz,
  double* virial,
  float* D_real,
  double origin,
  Moments moments)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    if (totals) {
      origin = z[0];
      moments = {totals[0], totals[1], totals[2]};
    }
    const auto contribution = nep_slab_contribution(
      factor, moments.qz, double(charge[n]) - moments.q, z[n] - origin - moments.z);
    potential[n] += contribution.energy;
    fz[n] += contribution.force_z;
    D_real[n] += float(contribution.charge_derivative);
    virial[n] += contribution.energy;
    virial[n + N] += contribution.energy;
    virial[n + 2 * N] -= contribution.energy;
  }
}
} // namespace

void NEP_Slab::initialize(const RunInput& run_input, double cutoff)
{
  cutoff_ = cutoff;
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty()) {
      continue;
    }
    const auto& keyword = tokens[0];
    if (
      keyword == "dftd3" || keyword == "compute_hac" || keyword == "compute_hnemd" ||
      keyword == "compute_hnemdec" || keyword == "compute_shc" || keyword == "compute_gkma" ||
      keyword == "compute_hnema" || keyword == "dump_shock_nemd" ||
      keyword == "compute_viscosity") {
      unsupported_command_ = keyword;
      return;
    }
    if (keyword == "compute" && std::find(tokens.begin(), tokens.end(), "jp") != tokens.end()) {
      unsupported_command_ = "compute jp";
      return;
    }
  }
}

void NEP_Slab::check_box(const Box& box) const
{
  if (!unsupported_command_.empty()) {
    const std::string error =
      "qNEP slab electrostatics does not support " + unsupported_command_ + ".";
    PRINT_INPUT_ERROR(error.c_str());
  }
  if (!is_nep_slab_cell(box.cpu_h)) {
    PRINT_INPUT_ERROR("Slab requires in-plane a and b vectors and a positive c vector along z.");
  }
  if (box.is_orthogonal && (box.cpu_h[0] <= 0.0 || box.cpu_h[4] <= 0.0)) {
    PRINT_INPUT_ERROR("Slab orthogonal box lengths must be positive.");
  }
}

void NEP_Slab::check_bounds(const Box& box, const double* bounds) const
{
  if (!nep_slab_positions_inside(box.cpu_h[8], bounds[0], bounds[1])) {
    PRINT_INPUT_ERROR("Slab positions must be finite and atoms must lie within 0 <= z < Lz.");
  }
  if (!nep_slab_has_vacuum(box.cpu_h[8], bounds[0], bounds[1], cutoff_)) {
    PRINT_INPUT_ERROR("Slab vacuum gap must exceed the maximum cutoff.");
  }
}

void NEP_Slab::compute_bounds(const Force_Domain& domain, int blocks, double* partial)
{
  find_bounds<<<blocks, block_size, 0, domain.stream>>>(
    domain.num_owned, domain.position, domain.position_stride, partial);
  GPU_CHECK_KERNEL
}

void NEP_Slab::compute_moments(
  const Force_Domain& domain,
  const float* charge,
  int blocks,
  double* partial,
  double origin,
  bool use_first)
{
  const double* z = domain.position + 2 * domain.position_stride;
  find_moments<<<blocks, block_size, 0, domain.stream>>>(
    domain.num_owned, charge, z, partial, origin, use_first);
  GPU_CHECK_KERNEL
}

void NEP_Slab::correct(
  const Force_Domain& domain,
  const float* charge,
  float* derivative,
  const double* totals,
  double origin,
  const double* moments)
{
  const int n = domain.num_owned;
  Moments values{};
  if (moments)
    values = {moments[0], moments[1], moments[2]};
  apply_correction<<<(n - 1) / block_size + 1, block_size, 0, domain.stream>>>(
    n,
    nep_slab_factor(domain.box.cpu_h),
    charge,
    domain.position + 2 * domain.position_stride,
    totals,
    domain.potential,
    domain.force + 2 * n,
    domain.virial,
    derivative,
    origin,
    values);
  GPU_CHECK_KERNEL
}

void NEP_Slab::prepare(const Force_Domain& domain)
{
  const auto& box = domain.box;
  const int N = domain.num_owned;
  if (!N)
    return;
  check_box(box);
  const int blocks = reduction_blocks(N);
  const size_t partial_size = 3 * static_cast<size_t>(blocks);
  if (partial_.size() < partial_size) {
    partial_.resize(partial_size);
  }
  if (totals_.size() == 0) {
    totals_.resize(3);
  }

  compute_bounds(domain, blocks, partial_.data());
  finish_bounds<<<1, block_size, 0, domain.stream>>>(blocks, partial_.data(), totals_.data());
  GPU_CHECK_KERNEL
  double bounds[2];
  if (domain.stream) {
    totals_.copy_to_host_async(bounds, 2, domain.stream);
    CHECK(gpuStreamSynchronize(domain.stream));
  } else {
    totals_.copy_to_host(bounds, 2);
  }
  check_bounds(box, bounds);
}

void NEP_Slab::add_correction(
  const Force_Domain& domain, const GPU_Vector<float>& charge, GPU_Vector<float>& D_real)
{
  const int N = domain.num_owned;
  if (!N)
    return;
  const int blocks = reduction_blocks(N);
  compute_moments(domain, charge.data(), blocks, partial_.data(), 0.0, true);
  finish_moments<<<1, block_size, 0, domain.stream>>>(N, blocks, partial_.data(), totals_.data());
  GPU_CHECK_KERNEL
  correct(domain, charge.data(), D_real.data(), totals_.data(), 0.0, nullptr);
}
