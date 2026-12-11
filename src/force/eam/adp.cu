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
#include "force/neighbor.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

#define BLOCK_SIZE_FORCE 128
constexpr int ADP_MAX_NEIGHBORS = 400;

__host__ __device__ __forceinline__ static int get_pair_index(int type1, int type2);

ADP::ADP(const char* file_potential, const int number_of_atoms)
{
  initialize(file_potential, number_of_atoms);
}

ADP::~ADP() = default;

void ADP::initialize(const char* file_potential, const int number_of_atoms)
{
  read_adp_file(file_potential);

  setup_spline();

  adp_data_.inv_drho = (adp_data_.drho != 0.0) ? 1.0 / adp_data_.drho : 0.0;
  adp_data_.inv_dr = (adp_data_.dr != 0.0) ? 1.0 / adp_data_.dr : 0.0;

  const int pair_table_size = adp_data_.Nelements * adp_data_.Nelements;
  if (pair_table_size > 0) {
    std::vector<int> pair_index_map(pair_table_size, 0);
    for (int i = 0; i < adp_data_.Nelements; ++i) {
      for (int j = 0; j < adp_data_.Nelements; ++j) {
        pair_index_map[i * adp_data_.Nelements + j] = get_pair_index(i, j);
      }
    }
    adp_data_.pair_index_map_g.resize(pair_table_size);
    adp_data_.pair_index_map_g.copy_from_host(pair_index_map.data());
  }

  ensure_capacity(number_of_atoms);

  // Copy spline coefficients to GPU
  int total_rho_points = adp_data_.Nelements * adp_data_.nrho;
  int total_r_points = adp_data_.Nelements * adp_data_.nr;
  int total_pair_points = adp_data_.Nelements * (adp_data_.Nelements + 1) / 2 * adp_data_.nr;

  adp_data_.F_rho_a_g.resize(total_rho_points);
  adp_data_.F_rho_b_g.resize(total_rho_points);
  adp_data_.F_rho_c_g.resize(total_rho_points);
  adp_data_.F_rho_d_g.resize(total_rho_points);

  adp_data_.rho_r_a_g.resize(total_r_points);
  adp_data_.rho_r_b_g.resize(total_r_points);
  adp_data_.rho_r_c_g.resize(total_r_points);
  adp_data_.rho_r_d_g.resize(total_r_points);

  adp_data_.phi_r_a_g.resize(total_pair_points);
  adp_data_.phi_r_b_g.resize(total_pair_points);
  adp_data_.phi_r_c_g.resize(total_pair_points);
  adp_data_.phi_r_d_g.resize(total_pair_points);

  adp_data_.u_r_a_g.resize(total_pair_points);
  adp_data_.u_r_b_g.resize(total_pair_points);
  adp_data_.u_r_c_g.resize(total_pair_points);
  adp_data_.u_r_d_g.resize(total_pair_points);

  adp_data_.w_r_a_g.resize(total_pair_points);
  adp_data_.w_r_b_g.resize(total_pair_points);
  adp_data_.w_r_c_g.resize(total_pair_points);
  adp_data_.w_r_d_g.resize(total_pair_points);

  // Copy spline data to GPU
  adp_data_.F_rho_a_g.copy_from_host(adp_data_.F_rho_a.data());
  adp_data_.F_rho_b_g.copy_from_host(adp_data_.F_rho_b.data());
  adp_data_.F_rho_c_g.copy_from_host(adp_data_.F_rho_c.data());
  adp_data_.F_rho_d_g.copy_from_host(adp_data_.F_rho_d.data());

  adp_data_.rho_r_a_g.copy_from_host(adp_data_.rho_r_a.data());
  adp_data_.rho_r_b_g.copy_from_host(adp_data_.rho_r_b.data());
  adp_data_.rho_r_c_g.copy_from_host(adp_data_.rho_r_c.data());
  adp_data_.rho_r_d_g.copy_from_host(adp_data_.rho_r_d.data());

  adp_data_.phi_r_a_g.copy_from_host(adp_data_.phi_r_a.data());
  adp_data_.phi_r_b_g.copy_from_host(adp_data_.phi_r_b.data());
  adp_data_.phi_r_c_g.copy_from_host(adp_data_.phi_r_c.data());
  adp_data_.phi_r_d_g.copy_from_host(adp_data_.phi_r_d.data());

  adp_data_.u_r_a_g.copy_from_host(adp_data_.u_r_a.data());
  adp_data_.u_r_b_g.copy_from_host(adp_data_.u_r_b.data());
  adp_data_.u_r_c_g.copy_from_host(adp_data_.u_r_c.data());
  adp_data_.u_r_d_g.copy_from_host(adp_data_.u_r_d.data());

  adp_data_.w_r_a_g.copy_from_host(adp_data_.w_r_a.data());
  adp_data_.w_r_b_g.copy_from_host(adp_data_.w_r_b.data());
  adp_data_.w_r_c_g.copy_from_host(adp_data_.w_r_c.data());
  adp_data_.w_r_d_g.copy_from_host(adp_data_.w_r_d.data());
}

void ADP::ensure_capacity(int number_of_atoms)
{
  if (number_of_atoms <= 0) {
    return;
  }

  auto ensure_int_capacity = [](GPU_Vector<int>& vec, size_t required) {
    if (vec.size() < required) {
      vec.resize(required);
    }
  };

  auto ensure_double_capacity = [](GPU_Vector<double>& vec, size_t required) {
    if (vec.size() < required) {
      vec.resize(required);
    }
  };

  ensure_int_capacity(adp_data_.NN, number_of_atoms);
  ensure_int_capacity(adp_data_.cell_count, number_of_atoms);
  ensure_int_capacity(adp_data_.cell_count_sum, number_of_atoms);
  ensure_int_capacity(adp_data_.cell_contents, number_of_atoms);

  const int neighbor_capacity = number_of_atoms * ADP_MAX_NEIGHBORS;
  if (adp_data_.NL.size() < static_cast<size_t>(neighbor_capacity)) {
    adp_data_.NL.resize(neighbor_capacity);
  }

  ensure_double_capacity(adp_data_.Fp, number_of_atoms);
  ensure_double_capacity(adp_data_.mu, number_of_atoms * 3);
  ensure_double_capacity(adp_data_.lambda, number_of_atoms * 6);
}

void ADP::read_adp_file(const char* file_potential)
{
  std::ifstream input_file(file_potential);
  if (!input_file.is_open()) {
    printf("Error: Cannot open ADP potential file: %s\n", file_potential);
    PRINT_INPUT_ERROR("Cannot open ADP potential file.");
  }

  std::vector<std::string> lines;
  std::string line;
  while (std::getline(input_file, line)) {
    lines.push_back(line);
  }
  input_file.close();

  // Parse all data words starting from line 4 (lines 1-3 are comments)
  std::vector<std::string> data_words;
  for (size_t i = 3; i < lines.size(); ++i) {
    std::istringstream iss(lines[i]);
    std::string word;
    while (iss >> word) {
      data_words.push_back(word);
    }
  }

  // Line 4: Nelements Element1 Element2 ... ElementN
  size_t index = 0;
  adp_data_.Nelements = std::stoi(data_words[index++]);
  adp_data_.elements_list.assign(
    data_words.begin() + index, data_words.begin() + index + adp_data_.Nelements);
  index += adp_data_.Nelements;

  // Line 5: Nrho, drho, Nr, dr, cutoff
  adp_data_.nrho = std::stoi(data_words[index++]);
  adp_data_.drho = std::stod(data_words[index++]);
  adp_data_.nr = std::stoi(data_words[index++]);
  adp_data_.dr = std::stod(data_words[index++]);
  adp_data_.rc = std::stod(data_words[index++]);

  printf("Use %d-element ADP potential with element(s): ", adp_data_.Nelements);
  for (int i = 0; i < adp_data_.Nelements; ++i) {
    printf("%s ", adp_data_.elements_list[i].c_str());
  }
  printf("\n");

  adp_data_.F_rho.resize(adp_data_.Nelements * adp_data_.nrho);
  adp_data_.rho_r.resize(adp_data_.Nelements * adp_data_.nr);

  // Read element-specific data
  for (int element = 0; element < adp_data_.Nelements; element++) {
    // Skip: atomic number, mass, lattice constant, lattice type
    index += 4;

    // Read embedding function F(rho) for this element
    int base_rho = element * adp_data_.nrho;
    for (int i = 0; i < adp_data_.nrho; i++) {
      adp_data_.F_rho[base_rho + i] = std::stod(data_words[index++]);
    }

    // Read density function rho(r) for this element
    int base_r = element * adp_data_.nr;
    for (int i = 0; i < adp_data_.nr; i++) {
      adp_data_.rho_r[base_r + i] = std::stod(data_words[index++]);
    }
  }

  // Read pairwise interactions phi(r), u(r), w(r)
  int num_pairs = adp_data_.Nelements * (adp_data_.Nelements + 1) / 2;
  adp_data_.phi_r.resize(num_pairs * adp_data_.nr);
  adp_data_.u_r.resize(num_pairs * adp_data_.nr);
  adp_data_.w_r.resize(num_pairs * adp_data_.nr);

  int pair_index = 0;
  for (int i = 0; i < adp_data_.Nelements; i++) {
    for (int j = 0; j <= i; j++) {
      int base_pair = pair_index * adp_data_.nr;

      // Read phi(r) - pair potential (multiplied by r)
      for (int k = 0; k < adp_data_.nr; k++) {
        adp_data_.phi_r[base_pair + k] = std::stod(data_words[index++]);
      }

      pair_index++;
    }
  }

  // Read u(r) functions
  pair_index = 0;
  for (int i = 0; i < adp_data_.Nelements; i++) {
    for (int j = 0; j <= i; j++) {
      int base_pair = pair_index * adp_data_.nr;

      for (int k = 0; k < adp_data_.nr; k++) {
        adp_data_.u_r[base_pair + k] = std::stod(data_words[index++]);
      }

      pair_index++;
    }
  }

  // Read w(r) functions
  pair_index = 0;
  for (int i = 0; i < adp_data_.Nelements; i++) {
    for (int j = 0; j <= i; j++) {
      int base_pair = pair_index * adp_data_.nr;

      for (int k = 0; k < adp_data_.nr; k++) {
        adp_data_.w_r[base_pair + k] = std::stod(data_words[index++]);
      }

      pair_index++;
    }
  }
}

void ADP::setup_spline()
{
  const int total_rho_points = adp_data_.Nelements * adp_data_.nrho;
  adp_data_.F_rho_a.resize(total_rho_points);
  adp_data_.F_rho_b.resize(total_rho_points);
  adp_data_.F_rho_c.resize(total_rho_points);
  adp_data_.F_rho_d.resize(total_rho_points);

  const int total_r_points = adp_data_.Nelements * adp_data_.nr;
  adp_data_.rho_r_a.resize(total_r_points);
  adp_data_.rho_r_b.resize(total_r_points);
  adp_data_.rho_r_c.resize(total_r_points);
  adp_data_.rho_r_d.resize(total_r_points);

  const int total_pair_points = adp_data_.Nelements * (adp_data_.Nelements + 1) / 2 * adp_data_.nr;
  adp_data_.phi_r_a.resize(total_pair_points);
  adp_data_.phi_r_b.resize(total_pair_points);
  adp_data_.phi_r_c.resize(total_pair_points);
  adp_data_.phi_r_d.resize(total_pair_points);

  adp_data_.u_r_a.resize(total_pair_points);
  adp_data_.u_r_b.resize(total_pair_points);
  adp_data_.u_r_c.resize(total_pair_points);
  adp_data_.u_r_d.resize(total_pair_points);

  adp_data_.w_r_a.resize(total_pair_points);
  adp_data_.w_r_b.resize(total_pair_points);
  adp_data_.w_r_c.resize(total_pair_points);
  adp_data_.w_r_d.resize(total_pair_points);

  calculate_spline(
    adp_data_.F_rho.data(),
    adp_data_.drho,
    adp_data_.F_rho_a.data(),
    adp_data_.F_rho_b.data(),
    adp_data_.F_rho_c.data(),
    adp_data_.F_rho_d.data(),
    adp_data_.Nelements,
    adp_data_.nrho);
  calculate_spline(
    adp_data_.rho_r.data(),
    adp_data_.dr,
    adp_data_.rho_r_a.data(),
    adp_data_.rho_r_b.data(),
    adp_data_.rho_r_c.data(),
    adp_data_.rho_r_d.data(),
    adp_data_.Nelements,
    adp_data_.nr);
  calculate_spline(
    adp_data_.phi_r.data(),
    adp_data_.dr,
    adp_data_.phi_r_a.data(),
    adp_data_.phi_r_b.data(),
    adp_data_.phi_r_c.data(),
    adp_data_.phi_r_d.data(),
    adp_data_.Nelements * (adp_data_.Nelements + 1) / 2,
    adp_data_.nr);
  calculate_spline(
    adp_data_.u_r.data(),
    adp_data_.dr,
    adp_data_.u_r_a.data(),
    adp_data_.u_r_b.data(),
    adp_data_.u_r_c.data(),
    adp_data_.u_r_d.data(),
    adp_data_.Nelements * (adp_data_.Nelements + 1) / 2,
    adp_data_.nr);
  calculate_spline(
    adp_data_.w_r.data(),
    adp_data_.dr,
    adp_data_.w_r_a.data(),
    adp_data_.w_r_b.data(),
    adp_data_.w_r_c.data(),
    adp_data_.w_r_d.data(),
    adp_data_.Nelements * (adp_data_.Nelements + 1) / 2,
    adp_data_.nr);
}

__device__ __forceinline__ static void interpolate(
  const double* __restrict__ a,
  const double* __restrict__ b,
  const double* __restrict__ c,
  const double* __restrict__ d,
  const int index,
  const double x_frac,
  const double dx,
  double& y,
  double& yp)
{
  const double t = x_frac * dx;
  y = a[index] + t * (b[index] + t * (c[index] + t * d[index]));
  yp = b[index] + t * (2.0 * c[index] + 3.0 * t * d[index]);
}

__device__ __forceinline__ static double interpolate_value(
  const double* __restrict__ a,
  const double* __restrict__ b,
  const double* __restrict__ c,
  const double* __restrict__ d,
  const int index,
  const double t)
{
  return a[index] + t * (b[index] + t * (c[index] + t * d[index]));
}

void ADP::calculate_spline(
  const double* y,
  double dx,
  double* a,
  double* b,
  double* c,
  double* d,
  int n_functions,
  int n_points)
{
  for (int func = 0; func < n_functions; ++func) {
    int off = func * n_points;
    const double* yf = y + off;
    double* af = a + off;
    double* bf = b + off;
    double* cf = c + off;
    double* df = d + off;

    std::vector<double> s(n_points, 0.0);
    if (n_points >= 2)
      s[0] = yf[1] - yf[0];
    if (n_points >= 3)
      s[1] = 0.5 * (yf[2] - yf[0]);
    for (int i = 2; i <= n_points - 3; ++i) {
      s[i] = ((yf[i - 2] - yf[i + 2]) + 8.0 * (yf[i + 1] - yf[i - 1])) / 12.0;
    }
    if (n_points >= 3)
      s[n_points - 2] = 0.5 * (yf[n_points - 1] - yf[n_points - 3]);
    if (n_points >= 2)
      s[n_points - 1] = yf[n_points - 1] - yf[n_points - 2];

    for (int m = 0; m < n_points - 1; ++m) {
      double dy = yf[m + 1] - yf[m];
      double c4 = 3.0 * dy - 2.0 * s[m] - s[m + 1];
      double c3 = s[m] + s[m + 1] - 2.0 * dy;
      af[m] = yf[m];
      bf[m] = s[m] / dx;
      cf[m] = c4 / (dx * dx);
      df[m] = c3 / (dx * dx * dx);
    }
    af[n_points - 1] = yf[n_points - 1];
    bf[n_points - 1] = 0.0;
    cf[n_points - 1] = 0.0;
    df[n_points - 1] = 0.0;
  }
}

// Get pair index for element types (0-based) consistent with reading order (i loop outer, j<=i)
__host__ __device__ __forceinline__ static int get_pair_index(int type1, int type2)
{
  int a = (type1 >= type2) ? type1 : type2; // ensure a >= b
  int b = (type1 >= type2) ? type2 : type1;
  // sequence: (0,0)=0; (1,0)=1,(1,1)=2; (2,0)=3,(2,1)=4,(2,2)=5; index = a*(a+1)/2 + b
  return a * (a + 1) / 2 + b;
}

// Calculate density and dipole/quadruple terms
static __global__ void find_force_adp_step1(
  const int N,
  const int Nelements,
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
  const int* __restrict__ g_type,
  const int* __restrict__ pair_index_map,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const double* __restrict__ F_rho_a,
  const double* __restrict__ F_rho_b,
  const double* __restrict__ F_rho_c,
  const double* __restrict__ F_rho_d,
  const double* __restrict__ rho_r_a,
  const double* __restrict__ rho_r_b,
  const double* __restrict__ rho_r_c,
  const double* __restrict__ rho_r_d,
  const double* __restrict__ u_r_a,
  const double* __restrict__ u_r_b,
  const double* __restrict__ u_r_c,
  const double* __restrict__ u_r_d,
  const double* __restrict__ w_r_a,
  const double* __restrict__ w_r_b,
  const double* __restrict__ w_r_c,
  const double* __restrict__ w_r_d,
  double* __restrict__ g_Fp,
  double* __restrict__ g_mu,
  double* __restrict__ g_lambda,
  double* __restrict__ g_pe)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  const int NN = g_NN[n1];
  const int type1 = g_type[n1];

  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];

  const double rc2 = rc * rc;
  const int* pair_row = pair_index_map + type1 * Nelements;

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
    const int idx = i1 * N + n1;
    const int n2 = g_NL[idx];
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

    const double inv_r = rsqrt(d2);
    const double d12 = d2 * inv_r;
    const double pp = d12 * inv_dr + 1.0;
    int m = static_cast<int>(pp);
    m = (m < 1) ? 1 : ((m > nr - 1) ? nr - 1 : m);
    const double frac = (pp - m > 1.0) ? 1.0 : (pp - m);
    const int ir = m - 1;
    const double interp_t = frac * dr;

    const int rho_offset = type2 * nr + ir;
    const int pair_offset = pair_row[type2] * nr + ir;

    rho += interpolate_value(rho_r_a, rho_r_b, rho_r_c, rho_r_d, rho_offset, interp_t);
    const double u_val = interpolate_value(u_r_a, u_r_b, u_r_c, u_r_d, pair_offset, interp_t);
    const double w_val = interpolate_value(w_r_a, w_r_b, w_r_c, w_r_d, pair_offset, interp_t);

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

  const int F_base = type1 * nrho;
  const double pp = rho * inv_drho + 1.0;
  int m = static_cast<int>(pp);
  m = (m < 1) ? 1 : ((m > nrho - 1) ? nrho - 1 : m);
  const double frac = (pp - m > 1.0) ? 1.0 : (pp - m);
  const int irho = m - 1;

  double F = 0.0;
  double Fp = 0.0;
  interpolate(F_rho_a, F_rho_b, F_rho_c, F_rho_d, F_base + irho, frac, drho, F, Fp);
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
  g_mu[n1 + N] = mu_y;
  g_mu[n1 + 2 * N] = mu_z;

  g_lambda[n1] = lambda_xx;
  g_lambda[n1 + N] = lambda_yy;
  g_lambda[n1 + 2 * N] = lambda_zz;
  g_lambda[n1 + 3 * N] = lambda_yz;
  g_lambda[n1 + 4 * N] = lambda_xz;
  g_lambda[n1 + 5 * N] = lambda_xy;
}

// Calculate forces
static __global__ void find_force_adp_step2(
  const int N,
  const int Nelements,
  const int nr,
  const double dr,
  const double inv_dr,
  const double rc,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const int* __restrict__ pair_index_map,
  const double* __restrict__ g_Fp,
  const double* __restrict__ g_mu,
  const double* __restrict__ g_lambda,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const double* __restrict__ rho_r_a,
  const double* __restrict__ rho_r_b,
  const double* __restrict__ rho_r_c,
  const double* __restrict__ rho_r_d,
  const double* __restrict__ phi_r_a,
  const double* __restrict__ phi_r_b,
  const double* __restrict__ phi_r_c,
  const double* __restrict__ phi_r_d,
  const double* __restrict__ u_r_a,
  const double* __restrict__ u_r_b,
  const double* __restrict__ u_r_c,
  const double* __restrict__ u_r_d,
  const double* __restrict__ w_r_a,
  const double* __restrict__ w_r_b,
  const double* __restrict__ w_r_c,
  const double* __restrict__ w_r_d,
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

  const int NN = g_NN[n1];
  const int type1 = g_type[n1];

  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];

  const double rc2 = rc * rc;
  const int* pair_row = pair_index_map + type1 * Nelements;

  const double* mu_x = g_mu;
  const double* mu_y = g_mu + N;
  const double* mu_z = g_mu + 2 * N;
  const double* lambda_xx = g_lambda;
  const double* lambda_yy = g_lambda + N;
  const double* lambda_zz = g_lambda + 2 * N;
  const double* lambda_yz = g_lambda + 3 * N;
  const double* lambda_xz = g_lambda + 4 * N;
  const double* lambda_xy = g_lambda + 5 * N;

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
    const int idx = i1 * N + n1;
    const int n2 = g_NL[idx];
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

    const double inv_r = rsqrt(d2);
    const double d12 = d2 * inv_r;
    const double pp = d12 * inv_dr + 1.0;
    int m = static_cast<int>(pp);
    m = (m < 1) ? 1 : ((m > nr - 1) ? nr - 1 : m);
    const double frac = (pp - m > 1.0) ? 1.0 : (pp - m);
    const int ir = m - 1;

    const int rho2_base = type2 * nr;
    const int pair_offset = pair_row[type2] * nr + ir;

    double rho_unused, rho1_deriv, rho2_deriv;
    interpolate(
      rho_r_a, rho_r_b, rho_r_c, rho_r_d, rho2_base + ir, frac, dr, rho_unused, rho1_deriv);
    interpolate(
      rho_r_a, rho_r_b, rho_r_c, rho_r_d, rho1_base + ir, frac, dr, rho_unused, rho2_deriv);

    double phi_rphi_val, phi_rphi_deriv, u_val, u_deriv, w_val, w_deriv;
    interpolate(
      phi_r_a, phi_r_b, phi_r_c, phi_r_d, pair_offset, frac, dr, phi_rphi_val, phi_rphi_deriv);
    interpolate(u_r_a, u_r_b, u_r_c, u_r_d, pair_offset, frac, dr, u_val, u_deriv);
    interpolate(w_r_a, w_r_b, w_r_c, w_r_d, pair_offset, frac, dr, w_val, w_deriv);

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
      (-(0.5 * phi_deriv + Fp2 * rho2_deriv) + trmu2 * u_deriv - w_deriv * trlam2) * inv_r +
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

  g_virial[n1 + 0 * N] += s_sxx;
  g_virial[n1 + 1 * N] += s_syy;
  g_virial[n1 + 2 * N] += s_szz;
  g_virial[n1 + 3 * N] += s_sxy;
  g_virial[n1 + 4 * N] += s_sxz;
  g_virial[n1 + 5 * N] += s_syz;
  g_virial[n1 + 6 * N] += s_syx;
  g_virial[n1 + 7 * N] += s_szx;
  g_virial[n1 + 8 * N] += s_szy;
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
  if (box.is_small_box(adp_data_.rc)) {
    PRINT_INPUT_ERROR("Cannot use small box for ADP.");
  }

  ensure_capacity(number_of_atoms);
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;
  const int* type_ptr = type.data();

  find_neighbor(
    number_of_atoms,
    adp_data_.rc,
    box,
    position_per_atom,
    cell_scan_,
    adp_data_.cell_count,
    adp_data_.cell_count_sum,
    adp_data_.cell_contents,
    adp_data_.NN,
    adp_data_.NL);

  // Zero only internal accumulators needed for this step; top-level framework already zeroed
  // force/potential/virial.
  adp_data_.mu.fill(0.0);     // size 3N
  adp_data_.lambda.fill(0.0); // size 6N
  adp_data_.Fp.fill(0.0);     // size N

  // Step 1: Calculate density, embedding energy, and angular terms
  find_force_adp_step1<<<grid_size, BLOCK_SIZE_FORCE>>>(
    number_of_atoms,
    adp_data_.Nelements,
    adp_data_.nrho,
    adp_data_.drho,
    adp_data_.inv_drho,
    adp_data_.nr,
    adp_data_.dr,
    adp_data_.inv_dr,
    adp_data_.rc,
    box,
    adp_data_.NN.data(),
    adp_data_.NL.data(),
    type_ptr,
    adp_data_.pair_index_map_g.data(),
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + number_of_atoms * 2,
    adp_data_.F_rho_a_g.data(),
    adp_data_.F_rho_b_g.data(),
    adp_data_.F_rho_c_g.data(),
    adp_data_.F_rho_d_g.data(),
    adp_data_.rho_r_a_g.data(),
    adp_data_.rho_r_b_g.data(),
    adp_data_.rho_r_c_g.data(),
    adp_data_.rho_r_d_g.data(),
    adp_data_.u_r_a_g.data(),
    adp_data_.u_r_b_g.data(),
    adp_data_.u_r_c_g.data(),
    adp_data_.u_r_d_g.data(),
    adp_data_.w_r_a_g.data(),
    adp_data_.w_r_b_g.data(),
    adp_data_.w_r_c_g.data(),
    adp_data_.w_r_d_g.data(),
    adp_data_.Fp.data(),
    adp_data_.mu.data(),
    adp_data_.lambda.data(),
    potential_per_atom.data());
  GPU_CHECK_KERNEL

  // Step 2: Calculate forces
  find_force_adp_step2<<<grid_size, BLOCK_SIZE_FORCE>>>(
    number_of_atoms,
    adp_data_.Nelements,
    adp_data_.nr,
    adp_data_.dr,
    adp_data_.inv_dr,
    adp_data_.rc,
    box,
    adp_data_.NN.data(),
    adp_data_.NL.data(),
    type_ptr,
    adp_data_.pair_index_map_g.data(),
    adp_data_.Fp.data(),
    adp_data_.mu.data(),
    adp_data_.lambda.data(),
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + number_of_atoms * 2,
    adp_data_.rho_r_a_g.data(),
    adp_data_.rho_r_b_g.data(),
    adp_data_.rho_r_c_g.data(),
    adp_data_.rho_r_d_g.data(),
    adp_data_.phi_r_a_g.data(),
    adp_data_.phi_r_b_g.data(),
    adp_data_.phi_r_c_g.data(),
    adp_data_.phi_r_d_g.data(),
    adp_data_.u_r_a_g.data(),
    adp_data_.u_r_b_g.data(),
    adp_data_.u_r_c_g.data(),
    adp_data_.u_r_d_g.data(),
    adp_data_.w_r_a_g.data(),
    adp_data_.w_r_b_g.data(),
    adp_data_.w_r_c_g.data(),
    adp_data_.w_r_d_g.data(),
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + 2 * number_of_atoms,
    virial_per_atom.data(),
    potential_per_atom.data());
  GPU_CHECK_KERNEL
}
