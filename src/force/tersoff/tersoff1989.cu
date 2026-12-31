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
J. Tersoff, Modeling solid-state chemistry: Interatomic potentials
        for multicomponent systems, Phys. Rev. B 39, 5566(R) (1989).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "tersoff1989.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

#define BLOCK_SIZE_FORCE 64

// Mix the pair parameters in double precision before packing them for the GPU.
struct Tersoff1989_Input {
  double a, b, lambda, mu, beta, n, c, d, h, r1, r2;
};

static Tersoff1989_Input read_parameters(FILE* fid)
{
  Tersoff1989_Input p;
  const int count = fscanf(
    fid,
    "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
    &p.a,
    &p.b,
    &p.lambda,
    &p.mu,
    &p.beta,
    &p.n,
    &p.c,
    &p.d,
    &p.h,
    &p.r1,
    &p.r2);
  PRINT_SCANF_ERROR(count, 11, "Reading error for Tersoff-1989 potential.");
  if (!(p.beta >= 0.0 && p.r1 >= 0.0 && p.r2 >= p.r1))
    PRINT_INPUT_ERROR("Tersoff-1989 requires beta >= 0 and 0 <= R <= S.");
  return p;
}

static void set_pair(
  Tersoff1989_Parameters& p, double a, double b, double lambda, double mu, double r1, double r2)
{
  p.r1 = r1;
  p.r2 = r2;
  if (r2 > r1 && p.r2 == p.r1)
    PRINT_INPUT_ERROR("Tersoff-1989 cutoff interval vanishes in single precision.");
  p.pi_factor = p.r2 > p.r1 ? PI / (static_cast<double>(p.r2) - p.r1) : 0.0;
  p.lambda = lambda;
  p.mu = mu;
  // Use the same rounded origin on host and device for exp[-lambda (r - r1)].
  p.a = a * exp(-lambda * p.r1);
  p.b = b * exp(-mu * p.r1);
  for (float value : {p.a, p.b, p.lambda, p.mu, p.r2, p.pi_factor})
    if (!std::isfinite(value))
      PRINT_INPUT_ERROR("Non-finite Tersoff-1989 pair parameter.");
}

static void set_element(Tersoff1989_Parameters& p, const Tersoff1989_Input& in)
{
  set_pair(p, in.a, in.b, in.lambda, in.mu, in.r1, in.r2);
  p.beta = in.beta;
  p.n = in.n;
  p.h = in.h;
  p.d2 = in.d * in.d;
  if (!(p.n > 0.0f && in.d > 0.0 && p.d2 > 0.0f))
    PRINT_INPUT_ERROR("Tersoff-1989 requires n > 0 and d > 0.");
  p.minus_half_over_n = -0.5 / in.n;
  p.c2_over_d2 = (in.c * in.c) / (in.d * in.d);
  for (float value : {p.beta, p.n, p.minus_half_over_n, p.h, p.d2, p.c2_over_d2})
    if (!std::isfinite(value))
      PRINT_INPUT_ERROR("Non-finite Tersoff-1989 element parameter.");
}

Tersoff1989::Tersoff1989(FILE* fid, int num_of_types) : Potential("Tersoff1989")
{
  if (num_of_types != 1 && num_of_types != 2)
    PRINT_INPUT_ERROR("Tersoff-1989 supports only one or two elements.");
  printf("Use Tersoff-1989 (%d-element) potential with element(s):", num_of_types);

  for (int n = 0; n < num_of_types; ++n) {
    char atom_symbol[10];
    int count = fscanf(fid, "%9s", atom_symbol);
    PRINT_SCANF_ERROR(count, 1, "Reading error for Tersoff-1989 potential.");
    printf(" %s", atom_symbol);
  }
  printf("\n");

  const auto x = read_parameters(fid);
  set_element(ters0_, x);
  rc = x.r2;

  if (num_of_types == 2) {
    const auto y = read_parameters(fid);
    set_element(ters1_, y);
    double chi;
    const int count = fscanf(fid, "%lf", &chi);
    PRINT_SCANF_ERROR(count, 1, "Reading error for Tersoff-1989 potential.");
    set_pair(
      ters2_,
      sqrt(x.a * y.a),
      chi * sqrt(x.b * y.b),
      0.5 * (x.lambda + y.lambda),
      0.5 * (x.mu + y.mu),
      sqrt(x.r1 * y.r1),
      sqrt(x.r2 * y.r2));
    rc = (x.r2 > y.r2) ? x.r2 : y.r2;
  }
}

Tersoff1989::~Tersoff1989() = default;

// Use the nearer endpoint to avoid cancellation at the outer cutoff.
static __device__ float find_fc(const Tersoff1989_Parameters& p, float r, float& fcp)
{
  fcp = 0.0f;
  if (r <= p.r1)
    return 1.0f;
  if (r >= p.r2)
    return 0.0f;
  const float lo = r - p.r1;
  const float hi = p.r2 - r;
  float s, c;
  sincosf(0.5f * p.pi_factor * fminf(lo, hi), &s, &c);
  fcp = -p.pi_factor * s * c;
  return lo < hi ? c * c : s * s;
}

// g = 1 + (c/d)^2 x^2 / (d^2 + x^2). The derivative is with respect to cos(theta).
static __device__ float find_g(const Tersoff1989_Parameters& p, float cosine, float& gp)
{
  const float x = cosine - p.h;
  const float x2 = x * x;
  const float inv = 1.0f / (p.d2 + x2);
  const float q = p.c2_over_d2 * inv;
  gp = 2.0f * p.d2 * x * q * inv;
  return 1.0f + q * x2;
}

static __global__ void find_force_tersoff_step1(
  const size_t number_of_particles,
  const Box box,
  const Tersoff1989_Parameters ters0,
  const Tersoff1989_Parameters ters1,
  const Tersoff1989_Parameters ters2,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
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
    const auto center = type1 == 0 ? ters0 : ters1;

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int n2 = g_neighbor_list[n1 + number_of_particles * i1];
      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      const float d12 = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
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
        const float inv = 1.0f / (d12 * d13);
        const float cos123 = (x12 * x13 + y12 * y13 + z12 * z13) * inv;
        const auto pair13 = type1 == type3 ? center : ters2;
        float fcp, gp;
        const float fc13 = find_fc(pair13, d13, fcp);
        zeta += fc13 * find_g(center, cos123, gp);
      }
      const size_t index = i1 * number_of_particles + n1;
      if (zeta < 1.0e-16f) {
        g_b[index] = 1.0f;
        g_bp[index] = 0.0f;
      } else {
        const float bzn = powf(center.beta * zeta, center.n);
        const float b12 = powf(1.0f + bzn, center.minus_half_over_n);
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
  const Tersoff1989_Parameters ters0,
  const Tersoff1989_Parameters ters1,
  const Tersoff1989_Parameters ters2,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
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
    const auto center = type1 == 0 ? ters0 : ters1;
    float potential_energy = 0.0f;

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      const size_t index = i1 * number_of_particles + n1;
      int n2 = g_neighbor_list[index];
      if (n1 >= num_owned && n2 >= num_owned)
        continue;
      int type2 = g_type[n2];

      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      const float d12 = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
      const float d12inv = 1.0f / d12;
      const auto pair12 = type1 == type2 ? center : ters2;
      float fcp12;
      const float fc12 = find_fc(pair12, d12, fcp12);
      const float dr12 = d12 - pair12.r1;
      const float fa12 = pair12.b * expf(-pair12.mu * dr12);
      const float fr12 = pair12.a * expf(-pair12.lambda * dr12);
      const float fap12 = -pair12.mu * fa12;
      const float frp12 = -pair12.lambda * fr12;

      float b12 = g_b[index];
      float factor3 = (fcp12 * (fr12 - b12 * fa12) + fc12 * (frp12 - b12 * fap12)) * d12inv;
      float f12x = x12 * factor3 * 0.5f;
      float f12y = y12 * factor3 * 0.5f;
      float f12z = z12 * factor3 * 0.5f;

      potential_energy += fc12 * (fr12 - b12 * fa12) * 0.5f;

      float bp12 = g_bp[index];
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
        const auto pair13 = type1 == type3 ? center : ters2;
        float fcp13;
        const float fc13 = find_fc(pair13, d13, fcp13);
        const float fa13 = pair13.b * expf(-pair13.mu * (d13 - pair13.r1));

        float bp13 = g_bp[index_2];
        float one_over_d12d13 = 1.0f / (d12 * d13);
        float cos123 = (x12 * x13 + y12 * y13 + z12 * z13) * one_over_d12d13;
        float cos123_over_d12d12 = cos123 * d12inv * d12inv;
        float gp123;
        const float g123 = find_g(center, cos123, gp123);

        float temp123a = (-bp12 * fc12 * fa12 * fc13 - bp13 * fc13 * fa13 * fc12) * gp123;
        float temp123b = -bp13 * fc13 * fa13 * fcp12 * g123 * d12inv;
        float cos_d = x13 * one_over_d12d13 - x12 * cos123_over_d12d12;
        f12x += (x12 * temp123b + temp123a * cos_d) * 0.5f;
        cos_d = y13 * one_over_d12d13 - y12 * cos123_over_d12d12;
        f12y += (y12 * temp123b + temp123a * cos_d) * 0.5f;
        cos_d = z13 * one_over_d12d13 - z12 * cos123_over_d12d12;
        f12z += (z12 * temp123b + temp123a * cos_d) * 0.5f;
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

void Tersoff1989::compute_forces(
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
    ters0_,
    ters1_,
    ters2_,
    workspace_.NN.data(),
    workspace_.NL.data(),
    domain.type,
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
    ters0_,
    ters1_,
    ters2_,
    workspace_.NN.data(),
    workspace_.NL.data(),
    domain.type,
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
