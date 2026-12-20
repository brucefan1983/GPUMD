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
Angular Dependent Potential (ADP)

This extends the Embedded Atom Method (EAM) by incorporating angular forces
through dipole and quadrupole distortions of the local atomic environment.

Reference: Y. Mishin et al., Acta Materialia 53, 4029-4041 (2005)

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
  std::istream& input, const char* filename, int n, double dx, std::vector<double4>& table)
{
  std::vector<double> y;
  for (int i = 0; i < n; ++i) {
    double value;
    if (!(input >> value) || !std::isfinite(value)) {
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
    const double c4 = 3.0 * dy - 2.0 * s[m] - s[m + 1];
    const double c3 = s[m] + s[m + 1] - 2.0 * dy;
    table.push_back(make_double4(y[m], s[m] / dx, c4 / (dx * dx), c3 / (dx * dx * dx)));
  }
  table.push_back(make_double4(y[n - 1], 0.0, 0.0, 0.0));
}

static void upload_spline(GPU_Vector<double4>& device, const std::vector<double4>& host)
{
  device.resize(host.size());
  device.copy_from_host(host.data());
}

ADP::ADP(const char* file_potential, const int number_of_atoms)
{
  initialize(file_potential, number_of_atoms);
}

ADP::~ADP() = default;

void ADP::initialize(const char* filename, const int number_of_atoms)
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

  std::vector<double4> F_rho, rho_r, phi_r, u_r, w_r;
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

  upload_spline(data_.F_rho, F_rho);
  upload_spline(data_.rho_r, rho_r);
  upload_spline(data_.phi_r, phi_r);
  upload_spline(data_.u_r, u_r);
  upload_spline(data_.w_r, w_r);
  ensure_capacity(number_of_atoms);
}

void ADP::ensure_capacity(int number_of_atoms)
{
  if (number_of_atoms <= 0) {
    return;
  }

  neighbor_manager_.initialize_auto(rc, number_of_atoms);
  const size_t n = number_of_atoms;
  if (data_.NN.size() < n) {
    data_.NN.resize(n);
    data_.Fp.resize(n);
    data_.mu.resize(3 * n);
    data_.lambda.resize(6 * n);
  }
}

static __device__ __forceinline__ void
interpolate(const double4* table, int index, double x_frac, double dx, double& y, double& yp)
{
  const double4 c = table[index];
  const double t = x_frac * dx;
  y = c.x + t * (c.y + t * (c.z + t * c.w));
  yp = c.y + t * (2.0 * c.z + 3.0 * t * c.w);
}

static __device__ __forceinline__ double
interpolate_value(const double4* table, int index, double t)
{
  const double4 c = table[index];
  return c.x + t * (c.y + t * (c.z + t * c.w));
}

static __device__ __forceinline__ int get_pair_index(int type1, int type2)
{
  const int a = type1 >= type2 ? type1 : type2;
  const int b = type1 >= type2 ? type2 : type1;
  return a * (a + 1) / 2 + b;
}

// Calculate density and dipole/quadruple terms
static __global__ void find_force_adp_step1(
  const int N,
  const int nrho,
  const double drho,
  const double inv_drho,
  const int nr,
  const double dr,
  const double inv_dr,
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
  const double4* __restrict__ F_rho,
  const double4* __restrict__ rho_r,
  const double4* __restrict__ u_r,
  const double4* __restrict__ w_r,
  double* __restrict__ g_Fp,
  double* __restrict__ g_mu,
  double* __restrict__ g_lambda,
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
  double rho = 0.0;
  double mu_x = 0.0;
  double mu_y = 0.0;
  double mu_z = 0.0;
  double lambda_xx = 0.0;
  double lambda_yy = 0.0;
  double lambda_zz = 0.0;
  double lambda_xy = 0.0;
  double lambda_xz = 0.0;
  double lambda_yz = 0.0;

  for (int i1 = 0; i1 < NN; ++i1) {
    const int n2 = g_NL[i1 * stride + n1];
    const int type2 = g_type[n2];
    const double x2 = g_x[n2];
    const double y2 = g_y[n2];
    const double z2 = g_z[n2];

    double delx = x1 - x2;
    double dely = y1 - y2;
    double delz = z1 - z2;

    apply_mic(box, delx, dely, delz);

    const double d2 = delx * delx + dely * dely + delz * delz;
    if (d2 >= rc2 || d2 <= 1.0e-24) {
      continue;
    }

    g_NL_local[count++ * stride + n1] = n2;
    const double inv_r = rsqrt(d2);
    const double d12 = d2 * inv_r;
    const double pp = d12 * inv_dr + 1.0;
    int m = static_cast<int>(pp);
    m = (m < 1) ? 1 : ((m > nr - 1) ? nr - 1 : m);
    const double frac = (pp - m > 1.0) ? 1.0 : (pp - m);
    const int ir = m - 1;
    const double interp_t = frac * dr;

    const int rho_offset = type2 * nr + ir;
    const int pair_offset = get_pair_index(type1, type2) * nr + ir;

    rho += interpolate_value(rho_r, rho_offset, interp_t);
    const double u_val = interpolate_value(u_r, pair_offset, interp_t);
    const double w_val = interpolate_value(w_r, pair_offset, interp_t);

    mu_x += u_val * delx;
    mu_y += u_val * dely;
    mu_z += u_val * delz;

    const double delx2 = delx * delx;
    const double dely2 = dely * dely;
    const double delz2 = delz * delz;
    lambda_xx += w_val * delx2;
    lambda_yy += w_val * dely2;
    lambda_zz += w_val * delz2;
    lambda_xy += w_val * delx * dely;
    lambda_xz += w_val * delx * delz;
    lambda_yz += w_val * dely * delz;
  }

  g_NN_local[n1] = count;

  const int F_base = type1 * nrho;
  const double pp = rho * inv_drho + 1.0;
  int m = static_cast<int>(pp);
  m = (m < 1) ? 1 : ((m > nrho - 1) ? nrho - 1 : m);
  const double frac = (pp - m > 1.0) ? 1.0 : (pp - m);
  const int irho = m - 1;

  double F = 0.0;
  double Fp = 0.0;
  interpolate(F_rho, F_base + irho, frac, drho, F, Fp);
  const double rho_max = (nrho - 1) * drho;
  if (rho > rho_max) {
    F += Fp * (rho - rho_max);
  }

  const double mu_squared = mu_x * mu_x + mu_y * mu_y + mu_z * mu_z;
  const double lambda_diagonal =
    lambda_xx * lambda_xx + lambda_yy * lambda_yy + lambda_zz * lambda_zz;
  const double lambda_offdiag =
    lambda_xy * lambda_xy + lambda_xz * lambda_xz + lambda_yz * lambda_yz;
  const double nu = lambda_xx + lambda_yy + lambda_zz;
  const double adp_energy =
    0.5 * mu_squared + 0.5 * lambda_diagonal + lambda_offdiag - (nu * nu) / 6.0;

  g_pe[n1] += F + adp_energy;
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

// Calculate forces
static __global__ void find_force_adp_step2(
  const int N,
  const int nr,
  const double dr,
  const double inv_dr,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_Fp,
  const double* __restrict__ g_mu,
  const double* __restrict__ g_lambda,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const double4* __restrict__ rho_r,
  const double4* __restrict__ phi_r,
  const double4* __restrict__ u_r,
  const double4* __restrict__ w_r,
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

  const size_t stride = N;
  const int NN = g_NN[n1];
  const int type1 = g_type[n1];

  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];

  const double* mu_x = g_mu;
  const double* mu_y = g_mu + stride;
  const double* mu_z = g_mu + 2 * stride;
  const double* lambda_xx = g_lambda;
  const double* lambda_yy = g_lambda + stride;
  const double* lambda_zz = g_lambda + 2 * stride;
  const double* lambda_yz = g_lambda + 3 * stride;
  const double* lambda_xz = g_lambda + 4 * stride;
  const double* lambda_xy = g_lambda + 5 * stride;

  const double mu1_x = mu_x[n1];
  const double mu1_y = mu_y[n1];
  const double mu1_z = mu_z[n1];
  const double lambda1_xx = lambda_xx[n1];
  const double lambda1_yy = lambda_yy[n1];
  const double lambda1_zz = lambda_zz[n1];
  const double lambda1_yz = lambda_yz[n1];
  const double lambda1_xz = lambda_xz[n1];
  const double lambda1_xy = lambda_xy[n1];

  double fx = 0.0;
  double fy = 0.0;
  double fz = 0.0;
  double pe = 0.0;

  double s_sxx = 0.0;
  double s_syy = 0.0;
  double s_szz = 0.0;
  double s_sxy = 0.0;
  double s_sxz = 0.0;
  double s_syz = 0.0;
  double s_syx = 0.0;
  double s_szx = 0.0;
  double s_szy = 0.0;

  const double Fp1 = g_Fp[n1];
  const int rho1_base = type1 * nr;

  for (int i1 = 0; i1 < NN; ++i1) {
    const int n2 = g_NL[i1 * stride + n1];
    const int type2 = g_type[n2];
    const double x2 = g_x[n2];
    const double y2 = g_y[n2];
    const double z2 = g_z[n2];

    double delx = x1 - x2;
    double dely = y1 - y2;
    double delz = z1 - z2;

    apply_mic(box, delx, dely, delz);

    const double d2 = delx * delx + dely * dely + delz * delz;
    const double inv_r = rsqrt(d2);
    const double d12 = d2 * inv_r;
    const double pp = d12 * inv_dr + 1.0;
    int m = static_cast<int>(pp);
    m = (m < 1) ? 1 : ((m > nr - 1) ? nr - 1 : m);
    const double frac = (pp - m > 1.0) ? 1.0 : (pp - m);
    const int ir = m - 1;

    const int rho2_base = type2 * nr;
    const int pair_offset = get_pair_index(type1, type2) * nr + ir;

    double rho_unused, rho1_deriv, rho2_deriv;
    interpolate(rho_r, rho2_base + ir, frac, dr, rho_unused, rho1_deriv);
    interpolate(rho_r, rho1_base + ir, frac, dr, rho_unused, rho2_deriv);

    double phi_rphi_val, phi_rphi_deriv, u_val, u_deriv, w_val, w_deriv;
    interpolate(phi_r, pair_offset, frac, dr, phi_rphi_val, phi_rphi_deriv);
    interpolate(u_r, pair_offset, frac, dr, u_val, u_deriv);
    interpolate(w_r, pair_offset, frac, dr, w_val, w_deriv);

    const double phi_val = phi_rphi_val * inv_r;
    const double phi_deriv = phi_rphi_deriv * inv_r - phi_rphi_val * (inv_r * inv_r);

    const double Fp2 = g_Fp[n2];
    const double psip = Fp1 * rho1_deriv + Fp2 * rho2_deriv;
    const double scalar = -(phi_deriv + psip);

    const double mu2_x = mu_x[n2];
    const double mu2_y = mu_y[n2];
    const double mu2_z = mu_z[n2];

    const double lambda2_xx = lambda_xx[n2];
    const double lambda2_yy = lambda_yy[n2];
    const double lambda2_zz = lambda_zz[n2];
    const double lambda2_yz = lambda_yz[n2];
    const double lambda2_xz = lambda_xz[n2];
    const double lambda2_xy = lambda_xy[n2];

    const double delmux = mu1_x - mu2_x;
    const double delmuy = mu1_y - mu2_y;
    const double delmuz = mu1_z - mu2_z;
    const double trdelmu = delmux * delx + delmuy * dely + delmuz * delz;

    const double sumlamxx = lambda1_xx + lambda2_xx;
    const double sumlamyy = lambda1_yy + lambda2_yy;
    const double sumlamzz = lambda1_zz + lambda2_zz;
    const double sumlamyz = lambda1_yz + lambda2_yz;
    const double sumlamxz = lambda1_xz + lambda2_xz;
    const double sumlamxy = lambda1_xy + lambda2_xy;

    const double tradellam = sumlamxx * delx * delx + sumlamyy * dely * dely +
                             sumlamzz * delz * delz + 2.0 * sumlamxy * delx * dely +
                             2.0 * sumlamxz * delx * delz + 2.0 * sumlamyz * dely * delz;
    const double nu = sumlamxx + sumlamyy + sumlamzz;
    const double w_scale = w_deriv * d12 + 2.0 * w_val;
    const double nu_w_third = (1.0 / 3.0) * nu * w_scale;
    const double w_val_2 = 2.0 * w_val;
    const double trdelmu_u_deriv_inv_r = trdelmu * u_deriv * inv_r;
    const double w_deriv_inv_r_tradellam = w_deriv * inv_r * tradellam;

    const double force_total_x =
      scalar * delx * inv_r - (delmux * u_val + trdelmu_u_deriv_inv_r * delx +
                               w_val_2 * (sumlamxx * delx + sumlamxy * dely + sumlamxz * delz) +
                               w_deriv_inv_r_tradellam * delx - nu_w_third * delx);
    const double force_total_y =
      scalar * dely * inv_r - (delmuy * u_val + trdelmu_u_deriv_inv_r * dely +
                               w_val_2 * (sumlamxy * delx + sumlamyy * dely + sumlamyz * delz) +
                               w_deriv_inv_r_tradellam * dely - nu_w_third * dely);
    const double force_total_z =
      scalar * delz * inv_r - (delmuz * u_val + trdelmu_u_deriv_inv_r * delz +
                               w_val_2 * (sumlamxz * delx + sumlamyz * dely + sumlamzz * delz) +
                               w_deriv_inv_r_tradellam * delz - nu_w_third * delz);

    fx += force_total_x;
    fy += force_total_y;
    fz += force_total_z;
    pe += 0.5 * phi_val;

    // del = r_i - r_j. The virial of atom i uses the force on i due
    // to the site energy U_j, including the dipole and quadrupole terms.
    const double trmu2 = mu2_x * delx + mu2_y * dely + mu2_z * delz;
    const double trlam2 = lambda2_xx * delx * delx + lambda2_yy * dely * dely +
                          lambda2_zz * delz * delz + 2.0 * lambda2_xy * delx * dely +
                          2.0 * lambda2_xz * delx * delz + 2.0 * lambda2_yz * dely * delz;
    const double nu2 = lambda2_xx + lambda2_yy + lambda2_zz;
    const double incoming_radial =
      (-fma(0.5, phi_deriv, Fp2 * rho2_deriv) + trmu2 * u_deriv - w_deriv * trlam2) * inv_r +
      (nu2 / 3.0) * w_scale;
    const double incoming_fx =
      incoming_radial * delx + u_val * mu2_x -
      w_val_2 * (lambda2_xx * delx + lambda2_xy * dely + lambda2_xz * delz);
    const double incoming_fy =
      incoming_radial * dely + u_val * mu2_y -
      w_val_2 * (lambda2_xy * delx + lambda2_yy * dely + lambda2_yz * delz);
    const double incoming_fz =
      incoming_radial * delz + u_val * mu2_z -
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

  g_virial[n1 + 0 * stride] += s_sxx;
  g_virial[n1 + 1 * stride] += s_syy;
  g_virial[n1 + 2 * stride] += s_szz;
  g_virial[n1 + 3 * stride] += s_sxy;
  g_virial[n1 + 4 * stride] += s_sxz;
  g_virial[n1 + 5 * stride] += s_syz;
  g_virial[n1 + 6 * stride] += s_syx;
  g_virial[n1 + 7 * stride] += s_szx;
  g_virial[n1 + 8 * stride] += s_szy;
  g_pe[n1] += pe;
}

void ADP::compute(
  const int number_of_atoms,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const std::vector<Group>&,
  const float)
{
  if (box.is_small_box(rc + NEIGHBOR_SKIN)) {
    PRINT_INPUT_ERROR("Cannot use small box for ADP.");
  }

  const size_t stride = number_of_atoms;
  if (neighbor_manager_.get_candidate_NN().size() != stride) {
    ensure_capacity(number_of_atoms);
  }
  neighbor_manager_.update(number_of_atoms, box, position_per_atom);
  const GPU_Vector<int>& NN = neighbor_manager_.get_candidate_NN();
  const GPU_Vector<int>& NL = neighbor_manager_.get_candidate_NL();
  if (data_.NL.size() < NL.size()) {
    data_.NL.resize(NL.size());
  }

  const int grid_size = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;
  const int* type_ptr = type.data();

  // Step 1: Calculate density, embedding energy, and angular terms
  find_force_adp_step1<<<grid_size, BLOCK_SIZE_FORCE>>>(
    number_of_atoms,
    nrho_,
    drho_,
    1.0 / drho_,
    nr_,
    dr_,
    1.0 / dr_,
    rc,
    box,
    NN.data(),
    NL.data(),
    data_.NN.data(),
    data_.NL.data(),
    type_ptr,
    position_per_atom.data(),
    position_per_atom.data() + stride,
    position_per_atom.data() + 2 * stride,
    data_.F_rho.data(),
    data_.rho_r.data(),
    data_.u_r.data(),
    data_.w_r.data(),
    data_.Fp.data(),
    data_.mu.data(),
    data_.lambda.data(),
    potential_per_atom.data());
  GPU_CHECK_KERNEL

  // Step 2: Calculate forces
  find_force_adp_step2<<<grid_size, BLOCK_SIZE_FORCE>>>(
    number_of_atoms,
    nr_,
    dr_,
    1.0 / dr_,
    box,
    data_.NN.data(),
    data_.NL.data(),
    type_ptr,
    data_.Fp.data(),
    data_.mu.data(),
    data_.lambda.data(),
    position_per_atom.data(),
    position_per_atom.data() + stride,
    position_per_atom.data() + 2 * stride,
    data_.rho_r.data(),
    data_.phi_r.data(),
    data_.u_r.data(),
    data_.w_r.data(),
    force_per_atom.data(),
    force_per_atom.data() + stride,
    force_per_atom.data() + 2 * stride,
    virial_per_atom.data(),
    potential_per_atom.data());
  GPU_CHECK_KERNEL
}
