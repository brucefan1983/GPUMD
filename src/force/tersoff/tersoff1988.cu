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
Reference:
J. Tersoff, New empirical approach for the structure and energy
    of covalent systems, PRB 37, 6991 (1988).

Major contributors:
  Alexander J. Gabourie: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "tersoff1988.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <vector>

#define BLOCK_SIZE_FORCE 64
#define EPSILON 1.0e-15

Tersoff1988::Tersoff1988(FILE* fid, int num_of_types) : Potential("Tersoff1988")
{
  num_types_ = num_of_types;
  printf("Use Tersoff-1988 (%d-element) potential with element(s):", num_types_);
  for (int n = 0; n < num_types_; ++n) {
    char atom_symbol[10];
    int count = fscanf(fid, "%9s", atom_symbol);
    PRINT_SCANF_ERROR(count, 1, "Reading error for Tersoff-1988 potential.");
    printf(" %s", atom_symbol);
  }
  printf("\n");

  int n_entries = num_types_ * num_types_ * num_types_;
  std::vector<Tersoff1988_Parameters> cpu_ters(n_entries);

  rc = 0;
  int count;
  double a, b, lambda, mu, beta, n, c, d, h, r1, r2, m, alpha, gamma;
  for (int i = 0; i < n_entries; i++) {
    count = fscanf(
      fid,
      "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
      &a,
      &b,
      &lambda,
      &mu,
      &beta,
      &n,
      &c,
      &d,
      &h,
      &r1,
      &r2,
      &m,
      &alpha,
      &gamma);
    PRINT_SCANF_ERROR(count, 14, "Expected 14 numeric parameters per Tersoff-1988 triplet.");

    const bool ijj = (i / num_types_) % num_types_ == i % num_types_;
    auto& p = cpu_ters[i];
    p.n = n;
    p.d2 = d * d;
    if (!(a >= 0.0 && b >= 0.0 && lambda >= 0.0 && mu >= 0.0 && beta >= 0.0))
      PRINT_INPUT_ERROR("Tersoff-1988 requires nonnegative A, B, lambda, mu and beta.");
    if (n < 0.0 || (ijj && !(p.n > 0.0f)))
      PRINT_INPUT_ERROR("Tersoff-1988 requires n > 0 for I J J and n >= 0 otherwise.");
    if (!(c >= 0.0 && d > 0.0 && p.d2 > 0.0f && gamma >= 0.0))
      PRINT_INPUT_ERROR("Tersoff-1988 requires c >= 0, d > 0 and gamma >= 0.");
    if (!(r1 >= 0.0 && r2 >= r1))
      PRINT_INPUT_ERROR("Tersoff-1988 requires 0 <= R <= S.");
    if (!std::isfinite(alpha))
      PRINT_INPUT_ERROR("Non-finite Tersoff-1988 alpha.");
    if (m != 1.0 && m != 3.0)
      PRINT_INPUT_ERROR("Tersoff-1988 requires m = 1 or 3.");

    p.r1 = r1;
    p.r2 = r2;
    p.pi_factor = p.r2 > p.r1 ? PI / (static_cast<double>(p.r2) - p.r1) : 0.0;
    p.lambda = lambda;
    p.mu = mu;
    p.a = a * exp(-lambda * p.r1);
    p.b = b * exp(-mu * p.r1);
    p.beta = beta;
    p.minus_half_over_n = ijj ? -0.5 / n : 0.0;
    p.h = h;
    p.gamma = gamma;
    p.gamma_c2_over_d2 = gamma * c * c / (d * d);
    p.alpha = alpha < EPSILON ? 0.0 : alpha;
    p.m = static_cast<int>(m);
    if (r2 > r1 && p.r2 == p.r1)
      PRINT_INPUT_ERROR("Tersoff-1988 cutoff interval vanishes in single precision.");
    for (float value : {p.a, p.b, p.lambda, p.mu, p.beta, p.n, p.minus_half_over_n})
      if (!std::isfinite(value))
        PRINT_INPUT_ERROR("Non-finite Tersoff-1988 pair parameter.");
    for (float value : {p.d2, p.h, p.gamma, p.gamma_c2_over_d2, p.alpha, p.r2, p.pi_factor})
      if (!std::isfinite(value))
        PRINT_INPUT_ERROR("Non-finite Tersoff-1988 triplet parameter.");
    rc = r2 > rc ? r2 : rc;
  }

  ters_.resize(n_entries);
  ters_.copy_from_host(cpu_ters.data());
}

Tersoff1988::~Tersoff1988() = default;

static __device__ float find_fc(const Tersoff1988_Parameters& p, float r, float& fcp)
{
  fcp = 0.0f;
  if (r >= p.r2)
    return 0.0f;
  if (r <= p.r1)
    return 1.0f;
  const float lo = r - p.r1;
  const float hi = p.r2 - r;
  float s, c;
  sincosf(0.5f * p.pi_factor * fminf(lo, hi), &s, &c);
  fcp = -p.pi_factor * s * c;
  return lo < hi ? c * c : s * s;
}

static __device__ float find_g(const Tersoff1988_Parameters& p, float cosine, float& gp)
{
  const float x = cosine - p.h;
  const float x2 = x * x;
  const float inv = 1.0f / (p.d2 + x2);
  const float q = p.gamma_c2_over_d2 * inv;
  gp = 2.0f * p.d2 * x * q * inv;
  return p.gamma + q * x2;
}

static __device__ float find_e(const Tersoff1988_Parameters& p, float delta, float& ep)
{
  if (p.alpha == 0.0f) {
    ep = 0.0f;
    return 1.0f;
  }
  const float a = p.m == 3 ? p.alpha * delta * delta : p.alpha;
  const float e = expf(a * delta);
  ep = (p.m == 3 ? 3.0f * a : a) * e;
  return e;
}

static __global__ void find_force_tersoff_step1(
  const size_t number_of_particles,
  const Box box,
  const int num_types,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
  const Tersoff1988_Parameters* __restrict__ ters,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  float* g_b,
  float* g_bp,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < number_of_particles) {
    int neighbor_number = g_neighbor_number[n1];
    int type1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    const int i = type1 * num_types * num_types;

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      const size_t index = i1 * number_of_particles + n1;
      int n2 = g_neighbor_list[index];
      int type2 = g_type[n2];
      const int ij = i + type2 * num_types;
      const auto& ijj = ters[ij + type2];
      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      const float d12 = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
      if (d12 >= ijj.r2 || ijj.b == 0.0f || ijj.beta == 0.0f) {
        g_b[index] = 1.0f;
        g_bp[index] = 0.0f;
        continue;
      }
      float zeta = 0.0f;
      for (int i2 = 0; i2 < neighbor_number; ++i2) {
        int n3 = g_neighbor_list[n1 + number_of_particles * i2];
        if (n3 == n2) {
          continue;
        }
        int type3 = g_type[n3];
        float x13, y13, z13;
        apply_mic_and_cast_to_float(box, g_x[n3] - x1, g_y[n3] - y1, g_z[n3] - z1, x13, y13, z13);
        const float d13 = sqrtf(x13 * x13 + y13 * y13 + z13 * z13);
        const auto& ijk = ters[ij + type3];
        if (d13 >= ijk.r2 || ijk.gamma == 0.0f)
          continue;
        const float inv = 1.0f / (d12 * d13);
        const float cos123 = (x12 * x13 + y12 * y13 + z12 * z13) * inv;
        float fcp, gp, ep;
        const float fc13 = find_fc(ijk, d13, fcp);
        zeta += fc13 * find_g(ijk, cos123, gp) * find_e(ijk, d12 - d13, ep);
      }
      if (zeta < 1.0e-16f) {
        g_b[index] = 1.0f;
        g_bp[index] = 0.0f;
      } else {
        const float bzn = powf(ijj.beta * zeta, ijj.n);
        const float b12 = powf(1.0f + bzn, ijj.minus_half_over_n);
        g_b[index] = b12;
        const float denominator = (1.0f + bzn) * zeta;
        if (!isfinite(denominator))
          error->record(Neighbor_Error::Tersoff, n1, n2, 0);
        g_bp[index] = -0.5f * b12 * bzn / denominator;
      }
    }
  }
}

static __global__ void find_force_tersoff_step2(
  const size_t number_of_particles,
  const int num_owned,
  const Box box,
  const int num_types,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
  const Tersoff1988_Parameters* __restrict__ ters,
  const float* __restrict__ g_b,
  const float* __restrict__ g_bp,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_potential,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < number_of_particles) {
    int neighbor_number = g_neighbor_number[n1];
    int type1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    const int i = type1 * num_types * num_types;
    float potential_energy = 0.0f;

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      const size_t index = i1 * number_of_particles + n1;
      int n2 = g_neighbor_list[index];
      if (n1 >= num_owned && n2 >= num_owned)
        continue;
      int type2 = g_type[n2];
      const int ij = i + type2 * num_types;
      const auto& ijj = ters[ij + type2];

      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      const float d12 = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
      const float d12inv = 1.0f / d12;
      float fcp12;
      const float fc12 = find_fc(ijj, d12, fcp12);
      const float dr12 = d12 - ijj.r1;
      const float fa12 = ijj.b * expf(-ijj.mu * dr12);
      const float fr12 = ijj.a * expf(-ijj.lambda * dr12);
      const float fap12 = -ijj.mu * fa12;
      const float frp12 = -ijj.lambda * fr12;

      float b12 = g_b[index];
      float factor3 = (fcp12 * (fr12 - b12 * fa12) + fc12 * (frp12 - b12 * fap12)) * d12inv;
      float f12x = x12 * factor3 * 0.5f;
      float f12y = y12 * factor3 * 0.5f;
      float f12z = z12 * factor3 * 0.5f;

      potential_energy += fc12 * (fr12 - b12 * fa12) * 0.5f;

      const float w12 = -fc12 * g_bp[index] * fa12;
      for (int i2 = 0; i2 < neighbor_number; ++i2) {
        const size_t index_2 = n1 + number_of_particles * i2;
        int n3 = g_neighbor_list[index_2];
        if (n3 == n2) {
          continue;
        }
        int type3 = g_type[n3];
        float x13, y13, z13;
        apply_mic_and_cast_to_float(box, g_x[n3] - x1, g_y[n3] - y1, g_z[n3] - z1, x13, y13, z13);
        const float d13 = sqrtf(x13 * x13 + y13 * y13 + z13 * z13);
        const int ik = i + type3 * num_types;
        const auto& ijk = ters[ij + type3];
        const auto& ikj = ters[ik + type2];
        const auto& ikk = ters[ik + type3];
        const float inv = 1.0f / (d12 * d13);
        const float cos123 = (x12 * x13 + y12 * y13 + z12 * z13) * inv;

        float fcp, gp, ep;
        float dc = 0.0f;
        float dr = 0.0f;
        if (w12 != 0.0f && d13 < ijk.r2 && ijk.gamma != 0.0f) {
          const float fc_ijk = find_fc(ijk, d13, fcp);
          const float g_ijk = find_g(ijk, cos123, gp);
          const float e_ijk = find_e(ijk, d12 - d13, ep);
          dc = w12 * fc_ijk * gp * e_ijk;
          dr = w12 * fc_ijk * g_ijk * ep;
        }

        const float fc13 = find_fc(ikk, d13, fcp);
        const float fa13 = ikk.b * expf(-ikk.mu * (d13 - ikk.r1));
        const float w13 = -fc13 * g_bp[index_2] * fa13;
        if (w13 != 0.0f && d12 < ikj.r2 && ikj.gamma != 0.0f) {
          const float fc_ikj = find_fc(ikj, d12, fcp);
          const float g_ikj = find_g(ikj, cos123, gp);
          const float e_ikj = find_e(ikj, d13 - d12, ep);
          dc += w13 * fc_ikj * gp * e_ikj;
          dr += w13 * g_ikj * (fcp * e_ikj - fc_ikj * ep);
        }
        dr *= d12inv;

        const float cos123_over_d12d12 = cos123 * d12inv * d12inv;
        float cos_d = x13 * inv - x12 * cos123_over_d12d12;
        f12x += (x12 * dr + dc * cos_d) * 0.5f;
        cos_d = y13 * inv - y12 * cos123_over_d12d12;
        f12y += (y12 * dr + dc * cos_d) * 0.5f;
        cos_d = z13 * inv - z12 * cos123_over_d12d12;
        f12z += (z12 * dr + dc * cos_d) * 0.5f;
      }
      if (!isfinite(f12x) || !isfinite(f12y) || !isfinite(f12z))
        error->record(Neighbor_Error::Tersoff, n1, n2, 0);
      g_f12x[index] = f12x;
      g_f12y[index] = f12y;
      g_f12z[index] = f12z;
    }
    if (n1 < num_owned) {
      g_potential[n1] += potential_energy;
    }
  }
}

void Tersoff1988::compute_forces(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&)
{
  const size_t centers = domain.num_centers;
  const size_t stride = domain.position_stride;
  workspace_.prepare(domain, candidates, rc, true);
  auto* error = neighbor_error_buffer(domain);

  const int grid_size = (domain.num_centers - 1) / BLOCK_SIZE_FORCE + 1;
  find_force_tersoff_step1<<<grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    centers,
    domain.box,
    num_types_,
    workspace_.NN.data(),
    workspace_.NL.data(),
    domain.type,
    ters_.data(),
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    workspace_.b.data(),
    workspace_.bp.data(),
    error);
  GPU_CHECK_KERNEL

  find_force_tersoff_step2<<<grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    centers,
    domain.num_owned,
    domain.box,
    num_types_,
    workspace_.NN.data(),
    workspace_.NL.data(),
    domain.type,
    ters_.data(),
    workspace_.b.data(),
    workspace_.bp.data(),
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    domain.potential,
    workspace_.f12x.data(),
    workspace_.f12y.data(),
    workspace_.f12z.data(),
    error);
  GPU_CHECK_KERNEL

  workspace_.sum_forces(domain);
}
