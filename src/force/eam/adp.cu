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
  Y. Mishin et al., Acta Materialia 53, 4029-4041 (2005)

Major contributors:
  Hongjian Chen: Initial implementation.
------------------------------------------------------------------------------*/

#include "adp.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <climits>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#define BLOCK_SIZE_FORCE 128

static void read_spline(
  std::istream& input, const char* filename, int n, double dx, std::vector<ADP_Data::Spline>& table)
{
  std::vector<double> y;
  for (int i = 0; i < n; ++i) {
    double value;
    if (!(input >> value) || !std::isfinite(static_cast<float>(value))) {
      PRINT_INPUT_ERROR(
        ("Invalid ADP spline value at point " + std::to_string(i + 1) + " in " + filename).c_str());
    }
    y.push_back(value);
  }

  std::vector<double> s(n);
  s[0] = y[1] - y[0];
  if (n >= 3)
    s[1] = 0.5 * (y[2] - y[0]);
  for (int i = 2; i <= n - 3; ++i) {
    s[i] = ((y[i - 2] - y[i + 2]) + 8.0 * (y[i + 1] - y[i - 1])) / 12.0;
  }
  if (n >= 3)
    s[n - 2] = 0.5 * (y[n - 1] - y[n - 3]);
  s[n - 1] = y[n - 1] - y[n - 2];

  for (int m = 0; m < n - 1; ++m) {
    const double dy = y[m + 1] - y[m];
    const double c2 = 3.0 * dy - 2.0 * s[m] - s[m + 1];
    const double c3 = s[m] + s[m + 1] - 2.0 * dy;
    table.push_back(
      {static_cast<float>(y[m]),
       static_cast<float>(s[m] / dx),
       static_cast<float>(c2 / (dx * dx)),
       static_cast<float>(c3 / (dx * dx * dx))});
    const auto& spline = table.back();
    if (
      !std::isfinite(spline.c1) || !std::isfinite(2.0f * spline.c2) || !std::isfinite(spline.c3)) {
      PRINT_INPUT_ERROR(
        (std::string("ADP spline coefficient out of range in ") + filename).c_str());
    }
  }
  table.push_back({static_cast<float>(y[n - 1]), 0.0f, 0.0f, 0.0f});
}

ADP::ADP(const char* file_potential) : Potential("ADP") { initialize(file_potential); }

ADP::~ADP() = default;

void ADP::initialize(const char* filename)
{
  std::ifstream input(filename);
  if (!input) {
    PRINT_INPUT_ERROR((std::string("Cannot open ADP potential file ") + filename).c_str());
  }

  const auto header = get_tokens(input);
  std::string line;
  std::getline(input, line);
  std::getline(input, line);

  int elements;
  if (!(input >> elements) || elements < 1 || header.size() != static_cast<size_t>(elements) + 2) {
    PRINT_INPUT_ERROR((std::string("Incorrect number of ADP elements in ") + filename).c_str());
  }
  printf("Use %d-element ADP potential with element(s): ", elements);
  for (int i = 0; i < elements; ++i) {
    std::string symbol;
    if (!(input >> symbol)) {
      PRINT_INPUT_ERROR((std::string("Missing ADP element in ") + filename).c_str());
    }
    printf("%s ", symbol.c_str());
  }
  printf("\n");

  const long long num_pairs = elements * (elements + 1LL) / 2;
  if (
    !(input >> nrho_ >> drho_ >> nr_ >> dr_ >> rc) || nrho_ < 2 || nr_ < 2 || drho_ <= 0.0 ||
    dr_ <= 0.0 || rc <= 0.0 || elements > INT_MAX / nrho_ || num_pairs > INT_MAX / nr_) {
    PRINT_INPUT_ERROR((std::string("Invalid ADP potential grid in ") + filename).c_str());
  }

  for (float value : {drho_, dr_, 1.0 / drho_, 1.0 / dr_}) {
    if (!(value > 0.0f && std::isfinite(value))) {
      PRINT_INPUT_ERROR((std::string("ADP grid spacing out of range in ") + filename).c_str());
    }
  }

  std::vector<ADP_Data::Spline> F_rho, rho_r, phi_r, u_r, w_r;
  for (int i = 0; i < elements; ++i) {
    std::string field;
    for (int j = 0; j < 4; ++j) {
      if (!(input >> field)) {
        PRINT_INPUT_ERROR((std::string("Missing ADP element data in ") + filename).c_str());
      }
    }
    read_spline(input, filename, nrho_, drho_, F_rho);
    read_spline(input, filename, nr_, dr_, rho_r);
  }
  for (auto* table : {&phi_r, &u_r, &w_r}) {
    for (int i = 0; i < num_pairs; ++i)
      read_spline(input, filename, nr_, dr_, *table);
  }

  data_.F_rho.assign(F_rho);
  data_.rho_r.assign(rho_r);
  data_.phi_r.assign(phi_r);
  data_.u_r.assign(u_r);
  data_.w_r.assign(w_r);
}

void ADP::ensure_capacity(int number_of_atoms)
{
  if (number_of_atoms <= 0) {
    return;
  }

  const size_t n = number_of_atoms;
  if (data_.NN.size() != n) {
    data_.NN.resize_reuse(n);
    data_.Fp.resize_reuse(n);
    data_.mu.resize_reuse(3 * n);
    data_.lambda.resize_reuse(6 * n);
  }
}

static __device__ __forceinline__ int
radial_interval(float r, int nr, float dr, float inv_dr, float& t)
{
  const float pp = r * inv_dr + 1.0f;
  int m = static_cast<int>(pp);
  m = (m < 1) ? 1 : ((m > nr - 1) ? nr - 1 : m);
  const float frac = (pp - m > 1.0f) ? 1.0f : (pp - m);
  t = frac * dr;
  return m - 1;
}

static __device__ __forceinline__ void
interpolate(const ADP_Data::Spline* table, int index, float t, float& y, float& yp)
{
  const auto s = table[index];
  y = s.c0 + t * (s.c1 + t * (s.c2 + t * s.c3));
  yp = s.c1 + t * (2.0f * s.c2 + 3.0f * t * s.c3);
}

static __device__ __forceinline__ float
interpolate_value(const ADP_Data::Spline* table, int index, float t)
{
  const auto s = table[index];
  return s.c0 + t * (s.c1 + t * (s.c2 + t * s.c3));
}

static __device__ __forceinline__ int get_pair_index(int type1, int type2)
{
  const int a = type1 >= type2 ? type1 : type2;
  const int b = type1 >= type2 ? type2 : type1;
  return a * (a + 1) / 2 + b;
}

static __global__ void find_force_adp_step1(
  const int N,
  const int owned,
  const size_t candidate_stride,
  Neighbor_Error* error,
  const int nrho,
  const float drho,
  const float inv_drho,
  const int nr,
  const float dr,
  const float inv_dr,
  const double rc,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  int* __restrict__ g_NN_local,
  int* __restrict__ g_NL_local,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const ADP_Data::Spline* __restrict__ F_rho,
  const ADP_Data::Spline* __restrict__ rho_r,
  const ADP_Data::Spline* __restrict__ u_r,
  const ADP_Data::Spline* __restrict__ w_r,
  float* __restrict__ g_Fp,
  float* __restrict__ g_mu,
  float* __restrict__ g_lambda,
  double* __restrict__ g_pe)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  const size_t stride = N;
  const int NN = g_NN[n1];
  const int type1 = g_type[n1];

  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];

  const double rc2 = rc * rc;

  int count = 0;
  float rho = 0.0f;
  float mu_x = 0.0f;
  float mu_y = 0.0f;
  float mu_z = 0.0f;
  float lambda_xx = 0.0f;
  float lambda_yy = 0.0f;
  float lambda_zz = 0.0f;
  float lambda_xy = 0.0f;
  float lambda_xz = 0.0f;
  float lambda_yz = 0.0f;

  for (int i1 = 0; i1 < NN; ++i1) {
    const int n2 = g_NL[i1 * candidate_stride + n1];
    const int type2 = g_type[n2];
    double dx = x1 - g_x[n2];
    double dy = y1 - g_y[n2];
    double dz = z1 - g_z[n2];

    apply_mic(box, dx, dy, dz);

    const double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= rc2 || d2 <= 1.0e-24) {
      continue;
    }

    if (count < MAX_EAM_NEIGHBORS)
      g_NL_local[count * stride + n1] = n2;
    ++count;

    const float delx = static_cast<float>(dx);
    const float dely = static_cast<float>(dy);
    const float delz = static_cast<float>(dz);
    const float d12 = sqrtf(fmaf(delz, delz, fmaf(dely, dely, delx * delx)));
    float interp_t;
    const int ir = radial_interval(d12, nr, dr, inv_dr, interp_t);

    const int rho_offset = type2 * nr + ir;
    const int pair_offset = get_pair_index(type1, type2) * nr + ir;

    rho += interpolate_value(rho_r, rho_offset, interp_t);
    const float u_val = interpolate_value(u_r, pair_offset, interp_t);
    const float w_val = interpolate_value(w_r, pair_offset, interp_t);

    mu_x += u_val * delx;
    mu_y += u_val * dely;
    mu_z += u_val * delz;

    const float delx2 = delx * delx;
    const float dely2 = dely * dely;
    const float delz2 = delz * delz;
    lambda_xx += w_val * delx2;
    lambda_yy += w_val * dely2;
    lambda_zz += w_val * delz2;
    lambda_xy += w_val * delx * dely;
    lambda_xz += w_val * delx * delz;
    lambda_yz += w_val * dely * delz;
  }

  g_NN_local[n1] = checked_neighbor_count(n1, count, MAX_EAM_NEIGHBORS, Neighbor_Error::Eam, error);

  const int F_base = type1 * nrho;
  const float pp = rho * inv_drho + 1.0f;
  int m = static_cast<int>(pp);
  m = (m < 1) ? 1 : ((m > nrho - 1) ? nrho - 1 : m);
  const float frac = (pp - m > 1.0f) ? 1.0f : (pp - m);
  const int irho = m - 1;

  float F = 0.0f;
  float Fp = 0.0f;
  interpolate(F_rho, F_base + irho, frac * drho, F, Fp);
  const float rho_max = (nrho - 1) * drho;
  if (rho > rho_max) {
    F += Fp * (rho - rho_max);
  }

  const float mu_squared = mu_x * mu_x + mu_y * mu_y + mu_z * mu_z;
  const float lambda_diagonal =
    lambda_xx * lambda_xx + lambda_yy * lambda_yy + lambda_zz * lambda_zz;
  const float lambda_offdiag =
    lambda_xy * lambda_xy + lambda_xz * lambda_xz + lambda_yz * lambda_yz;
  const float nu = lambda_xx + lambda_yy + lambda_zz;
  const float adp_energy =
    0.5f * mu_squared + 0.5f * lambda_diagonal + lambda_offdiag - (nu * nu) / 6.0f;

  if (n1 < owned) {
    g_pe[n1] += F + adp_energy;
  }
  g_Fp[n1] = Fp;

  g_mu[n1] = mu_x;
  g_mu[n1 + stride] = mu_y;
  g_mu[n1 + 2 * stride] = mu_z;

  g_lambda[n1] = lambda_xx;
  g_lambda[n1 + stride] = lambda_yy;
  g_lambda[n1 + 2 * stride] = lambda_zz;
  g_lambda[n1 + 3 * stride] = lambda_yz;
  g_lambda[n1 + 4 * stride] = lambda_xz;
  g_lambda[n1 + 5 * stride] = lambda_xy;
}

static __global__ void find_force_adp_step2(
  const int N,
  const size_t stride,
  const int nr,
  const float dr,
  const float inv_dr,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const float* __restrict__ g_Fp,
  const float* __restrict__ g_mu,
  const float* __restrict__ g_lambda,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const ADP_Data::Spline* __restrict__ rho_r,
  const ADP_Data::Spline* __restrict__ phi_r,
  const ADP_Data::Spline* __restrict__ u_r,
  const ADP_Data::Spline* __restrict__ w_r,
  double* __restrict__ g_fx,
  double* __restrict__ g_fy,
  double* __restrict__ g_fz,
  double* __restrict__ g_virial,
  double* __restrict__ g_pe)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  const size_t owned = N;
  const int NN = g_NN[n1];
  const int type1 = g_type[n1];

  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];

  const float* mu_x = g_mu;
  const float* mu_y = g_mu + stride;
  const float* mu_z = g_mu + 2 * stride;
  const float* lambda_xx = g_lambda;
  const float* lambda_yy = g_lambda + stride;
  const float* lambda_zz = g_lambda + 2 * stride;
  const float* lambda_yz = g_lambda + 3 * stride;
  const float* lambda_xz = g_lambda + 4 * stride;
  const float* lambda_xy = g_lambda + 5 * stride;

  const float mu1_x = mu_x[n1];
  const float mu1_y = mu_y[n1];
  const float mu1_z = mu_z[n1];
  const float lambda1_xx = lambda_xx[n1];
  const float lambda1_yy = lambda_yy[n1];
  const float lambda1_zz = lambda_zz[n1];
  const float lambda1_yz = lambda_yz[n1];
  const float lambda1_xz = lambda_xz[n1];
  const float lambda1_xy = lambda_xy[n1];

  float fx = 0.0f;
  float fy = 0.0f;
  float fz = 0.0f;
  float pe = 0.0f;

  float s_sxx = 0.0f;
  float s_syy = 0.0f;
  float s_szz = 0.0f;
  float s_sxy = 0.0f;
  float s_sxz = 0.0f;
  float s_syz = 0.0f;
  float s_syx = 0.0f;
  float s_szx = 0.0f;
  float s_szy = 0.0f;

  const float Fp1 = g_Fp[n1];
  const int rho1_base = type1 * nr;

  for (int i1 = 0; i1 < NN; ++i1) {
    const int n2 = g_NL[i1 * stride + n1];
    const int type2 = g_type[n2];
    double dx = x1 - g_x[n2];
    double dy = y1 - g_y[n2];
    double dz = z1 - g_z[n2];

    apply_mic(box, dx, dy, dz);

    const float delx = static_cast<float>(dx);
    const float dely = static_cast<float>(dy);
    const float delz = static_cast<float>(dz);
    const float d12 = sqrtf(fmaf(delz, delz, fmaf(dely, dely, delx * delx)));
    const float inv_r = 1.0f / d12;
    float interp_t;
    const int ir = radial_interval(d12, nr, dr, inv_dr, interp_t);

    const int rho2_base = type2 * nr;
    const int pair_offset = get_pair_index(type1, type2) * nr + ir;

    float rho_unused, rho1_deriv, rho2_deriv;
    interpolate(rho_r, rho2_base + ir, interp_t, rho_unused, rho1_deriv);
    interpolate(rho_r, rho1_base + ir, interp_t, rho_unused, rho2_deriv);

    float phi_rphi_val, phi_rphi_deriv, u_val, u_deriv, w_val, w_deriv;
    interpolate(phi_r, pair_offset, interp_t, phi_rphi_val, phi_rphi_deriv);
    interpolate(u_r, pair_offset, interp_t, u_val, u_deriv);
    interpolate(w_r, pair_offset, interp_t, w_val, w_deriv);

    const float phi_val = phi_rphi_val * inv_r;
    const float phi_deriv = phi_rphi_deriv * inv_r - phi_rphi_val * (inv_r * inv_r);

    const float Fp2 = g_Fp[n2];
    const float psip = Fp1 * rho1_deriv + Fp2 * rho2_deriv;
    const float scalar = -(phi_deriv + psip);

    const float mu2_x = mu_x[n2];
    const float mu2_y = mu_y[n2];
    const float mu2_z = mu_z[n2];

    const float lambda2_xx = lambda_xx[n2];
    const float lambda2_yy = lambda_yy[n2];
    const float lambda2_zz = lambda_zz[n2];
    const float lambda2_yz = lambda_yz[n2];
    const float lambda2_xz = lambda_xz[n2];
    const float lambda2_xy = lambda_xy[n2];

    const float delmux = mu1_x - mu2_x;
    const float delmuy = mu1_y - mu2_y;
    const float delmuz = mu1_z - mu2_z;
    const float trdelmu = delmux * delx + delmuy * dely + delmuz * delz;

    const float sumlamxx = lambda1_xx + lambda2_xx;
    const float sumlamyy = lambda1_yy + lambda2_yy;
    const float sumlamzz = lambda1_zz + lambda2_zz;
    const float sumlamyz = lambda1_yz + lambda2_yz;
    const float sumlamxz = lambda1_xz + lambda2_xz;
    const float sumlamxy = lambda1_xy + lambda2_xy;

    const float tradellam = sumlamxx * delx * delx + sumlamyy * dely * dely +
                            sumlamzz * delz * delz + 2.0f * sumlamxy * delx * dely +
                            2.0f * sumlamxz * delx * delz + 2.0f * sumlamyz * dely * delz;
    const float nu = sumlamxx + sumlamyy + sumlamzz;
    const float w_scale = w_deriv * d12 + 2.0f * w_val;
    const float nu_w_third = (1.0f / 3.0f) * nu * w_scale;
    const float w_val_2 = 2.0f * w_val;
    const float trdelmu_u_deriv_inv_r = trdelmu * u_deriv * inv_r;
    const float w_deriv_inv_r_tradellam = w_deriv * inv_r * tradellam;

    const float force_total_x =
      scalar * delx * inv_r - (delmux * u_val + trdelmu_u_deriv_inv_r * delx +
                               w_val_2 * (sumlamxx * delx + sumlamxy * dely + sumlamxz * delz) +
                               w_deriv_inv_r_tradellam * delx - nu_w_third * delx);
    const float force_total_y =
      scalar * dely * inv_r - (delmuy * u_val + trdelmu_u_deriv_inv_r * dely +
                               w_val_2 * (sumlamxy * delx + sumlamyy * dely + sumlamyz * delz) +
                               w_deriv_inv_r_tradellam * dely - nu_w_third * dely);
    const float force_total_z =
      scalar * delz * inv_r - (delmuz * u_val + trdelmu_u_deriv_inv_r * delz +
                               w_val_2 * (sumlamxz * delx + sumlamyz * dely + sumlamzz * delz) +
                               w_deriv_inv_r_tradellam * delz - nu_w_third * delz);

    fx += force_total_x;
    fy += force_total_y;
    fz += force_total_z;
    pe += 0.5f * phi_val;

    const float trmu2 = mu2_x * delx + mu2_y * dely + mu2_z * delz;
    const float trlam2 = lambda2_xx * delx * delx + lambda2_yy * dely * dely +
                         lambda2_zz * delz * delz + 2.0f * lambda2_xy * delx * dely +
                         2.0f * lambda2_xz * delx * delz + 2.0f * lambda2_yz * dely * delz;
    const float nu2 = lambda2_xx + lambda2_yy + lambda2_zz;
    const float incoming_radial =
      (-fmaf(0.5f, phi_deriv, Fp2 * rho2_deriv) + trmu2 * u_deriv - w_deriv * trlam2) * inv_r +
      (nu2 / 3.0f) * w_scale;
    const float incoming_fx = incoming_radial * delx + u_val * mu2_x -
                              w_val_2 * (lambda2_xx * delx + lambda2_xy * dely + lambda2_xz * delz);
    const float incoming_fy = incoming_radial * dely + u_val * mu2_y -
                              w_val_2 * (lambda2_xy * delx + lambda2_yy * dely + lambda2_yz * delz);
    const float incoming_fz = incoming_radial * delz + u_val * mu2_z -
                              w_val_2 * (lambda2_xz * delx + lambda2_yz * dely + lambda2_zz * delz);

    s_sxx += delx * incoming_fx;
    s_syy += dely * incoming_fy;
    s_szz += delz * incoming_fz;
    s_sxy += delx * incoming_fy;
    s_sxz += delx * incoming_fz;
    s_syz += dely * incoming_fz;
    s_syx += dely * incoming_fx;
    s_szx += delz * incoming_fx;
    s_szy += delz * incoming_fy;
  }

  g_fx[n1] += fx;
  g_fy[n1] += fy;
  g_fz[n1] += fz;

  g_virial[n1 + 0 * owned] += s_sxx;
  g_virial[n1 + 1 * owned] += s_syy;
  g_virial[n1 + 2 * owned] += s_szz;
  g_virial[n1 + 3 * owned] += s_sxy;
  g_virial[n1 + 4 * owned] += s_sxz;
  g_virial[n1 + 5 * owned] += s_syz;
  g_virial[n1 + 6 * owned] += s_syx;
  g_virial[n1 + 7 * owned] += s_szx;
  g_virial[n1 + 8 * owned] += s_szy;
  g_pe[n1] += pe;
}

void ADP::compute_forces(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&)
{
  ensure_capacity(domain.num_centers);
  const size_t slots = local_neighbor_slots(domain.num_centers, candidates, MAX_EAM_NEIGHBORS);
  if (data_.NL.size() != slots) {
    data_.NL.resize_reuse(slots);
  }
  const size_t stride = domain.position_stride;
  const size_t owned = domain.num_owned;
  const int grid_size = (domain.num_centers - 1) / BLOCK_SIZE_FORCE + 1;

  find_force_adp_step1<<<grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    domain.num_centers,
    domain.num_owned,
    candidates.stride,
    candidates.max_neighbors > MAX_EAM_NEIGHBORS ? neighbor_error_buffer(domain) : nullptr,
    nrho_,
    drho_,
    1.0 / drho_,
    nr_,
    dr_,
    1.0 / dr_,
    rc,
    domain.box,
    candidates.NN,
    candidates.NL,
    data_.NN.data(),
    data_.NL.data(),
    domain.type,
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    data_.F_rho.data(),
    data_.rho_r.data(),
    data_.u_r.data(),
    data_.w_r.data(),
    data_.Fp.data(),
    data_.mu.data(),
    data_.lambda.data(),
    domain.potential);
  GPU_CHECK_KERNEL

  const int force_grid_size = (domain.num_owned - 1) / BLOCK_SIZE_FORCE + 1;
  find_force_adp_step2<<<force_grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    domain.num_owned,
    domain.num_centers,
    nr_,
    dr_,
    1.0 / dr_,
    domain.box,
    data_.NN.data(),
    data_.NL.data(),
    domain.type,
    data_.Fp.data(),
    data_.mu.data(),
    data_.lambda.data(),
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    data_.rho_r.data(),
    data_.phi_r.data(),
    data_.u_r.data(),
    data_.w_r.data(),
    domain.force,
    domain.force + owned,
    domain.force + 2 * owned,
    domain.virial,
    domain.potential);
  GPU_CHECK_KERNEL
}
