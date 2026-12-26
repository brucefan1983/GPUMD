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
  Yongchao Wu: Initial implementation.
  Zheyong Fan: Faster EAM force evaluation.
------------------------------------------------------------------------------*/

#include "eam_alloy.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#define BLOCK_SIZE_FORCE 256

static void input_error(const char* filename, const std::string& message)
{
  PRINT_INPUT_ERROR(("EAM/alloy " + std::string(filename) + ": " + message).c_str());
}

// LAMMPS-style Hermite cubic spline using centered finite-difference derivatives.
// Fills `out[m] = (a, b, c, d)` so that on interval m ∈ [0, n-2]:
//   f(r) = a + b*dx + c*dx^2 + d*dx^3,  dx = r - m*h
// For m = n-1 we store (y[n-1], y'(n-1)/h, 0, 0) — a linear extrapolation guard.
static std::vector<float4>
compute_lammps_spline(const char* filename, float h, const std::vector<float>& y, const char* field)
{
  const int n = static_cast<int>(y.size());
  std::vector<float4> out(n, make_float4(0.0f, 0.0f, 0.0f, 0.0f));

  // Derivative with respect to the normalized coordinate p = r/h (so dp per grid step = 1)
  std::vector<float> fp(n, 0.0f);
  fp[0] = y[1] - y[0];
  fp[n - 1] = y[n - 1] - y[n - 2];
  if (n >= 3) {
    fp[1] = 0.5f * (y[2] - y[0]);
    fp[n - 2] = 0.5f * (y[n - 1] - y[n - 3]);
  }
  for (int m = 2; m <= n - 3; ++m) {
    fp[m] = ((y[m - 2] - y[m + 2]) + 8.0f * (y[m + 1] - y[m - 1])) / 12.0f;
  }

  const float inv_h = 1.0f / h;
  const float inv_h2 = inv_h * inv_h;
  const float inv_h3 = inv_h2 * inv_h;

  for (int m = 0; m <= n - 2; ++m) {
    float dy = y[m + 1] - y[m];
    float B2 = 3.0f * dy - 2.0f * fp[m] - fp[m + 1]; // p^2 coefficient
    float B3 = fp[m] + fp[m + 1] - 2.0f * dy;        // p^3 coefficient
    out[m].x = y[m];
    out[m].y = fp[m] * inv_h;
    out[m].z = B2 * inv_h2;
    out[m].w = B3 * inv_h3;
  }
  out[n - 1].x = y[n - 1];
  out[n - 1].y = fp[n - 1] * inv_h;
  for (const auto& c : out) {
    if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z) || !std::isfinite(c.w)) {
      input_error(filename, std::string("Non-finite ") + field + " spline coefficient.");
    }
  }
  return out;
}

// Spline coefficients are stored interleaved as float4 = (a, b, c, d) per (type, interval),
// so a single 16-byte read fetches all four polynomial coefficients (vs. four scattered
// 4-byte reads from separate arrays). Loaded via __ldg through the read-only cache.
__device__ inline float
spline_value(int i, float dx, int type, const float4* __restrict__ coef, int stride)
{
  float4 c = __ldg(&coef[type * stride + i]);
  return c.x + (c.y + (c.z + c.w * dx) * dx) * dx;
}

__device__ inline float
spline_deriv(int i, float dx, int type, const float4* __restrict__ coef, int stride)
{
  float4 c = __ldg(&coef[type * stride + i]);
  return c.y + (2.0f * c.z + 3.0f * c.w * dx) * dx;
}

__device__ inline float pair_value(
  int i,
  float dx,
  int i_type,
  int j_type,
  int Nelements,
  const float4* __restrict__ coef,
  int stride)
{
  float4 c = __ldg(&coef[(i_type * Nelements + j_type) * stride + i]);
  return c.x + (c.y + (c.z + c.w * dx) * dx) * dx;
}

// Combined value + derivative lookup for phi spline: one cache miss instead of two.
__device__ inline void pair_value_and_deriv(
  int i,
  float dx,
  int i_type,
  int j_type,
  int Nelements,
  const float4* __restrict__ coef,
  int stride,
  float& val,
  float& der)
{
  float4 c = __ldg(&coef[(i_type * Nelements + j_type) * stride + i]);
  val = c.x + (c.y + (c.z + c.w * dx) * dx) * dx;
  der = c.y + (2.0f * c.z + 3.0f * c.w * dx) * dx;
}

EAMAlloy::EAMAlloy(const char* filename, const int number_of_atoms) : Potential("EAM-alloy")
{
  initialize_eamalloy(filename);

  rc = eam_data_.rc;
  eam_data_.d_F_rho_i_g.resize(number_of_atoms);
  eam_data_.NN.resize(number_of_atoms);
}

static int read_count(const char* filename, const std::string& token, const char* field)
{
  std::istringstream input(token);
  int value = 0;
  if (!(input >> value) || !input.eof() || value <= 0) {
    input_error(filename, std::string("Invalid ") + field + ".");
  }
  return value;
}

static float read_value(const char* filename, const std::string& token, const char* field)
{
  double value = 0.0;
  if (!is_valid_real(token, &value) || std::abs(value) > std::numeric_limits<float>::max()) {
    input_error(filename, std::string("Invalid ") + field + " value '" + token + "'.");
  }
  return static_cast<float>(value);
}

static void read_section(
  std::ifstream& file,
  const char* filename,
  std::vector<float>& values,
  int count,
  const char* field)
{
  std::string line;
  while (count > 0) {
    if (!std::getline(file, line)) {
      input_error(filename, std::string("Incomplete ") + field + " table.");
    }
    for (const auto& token : get_tokens_without_comments(line)) {
      values.push_back(read_value(filename, token, field));
      if (--count == 0) {
        break;
      }
    }
  }
}

void EAMAlloy::initialize_eamalloy(const char* filename)
{
  std::ifstream file(filename);
  if (!file) {
    input_error(filename, "Cannot open file.");
  }
  const auto header = get_tokens(file);
  std::string line;
  std::getline(file, line);
  std::getline(file, line);
  const auto elements = get_tokens_without_comments(file);
  if (header.size() < 3 || header[0] != "eam/alloy") {
    input_error(filename, "Invalid header on line 1.");
  }
  const int n = read_count(filename, header[1], "element count");
  if (
    static_cast<size_t>(n) != header.size() - 2 || elements.size() != header.size() - 1 ||
    read_count(filename, elements[0], "element count") != n ||
    !std::equal(elements.begin() + 1, elements.end(), header.begin() + 2)) {
    input_error(filename, "Element lists on lines 1 and 4 must match.");
  }
  eam_data_.Nelements = n;
  eam_data_.elements_list.assign(elements.begin() + 1, elements.end());

  printf("Use %d-element EAM/Alloy potential with element(s): ", eam_data_.Nelements);
  for (int i = 0; i < eam_data_.Nelements; ++i) {
    printf("%s ", eam_data_.elements_list[i].c_str());
  }
  printf("\n");

  const auto grid = get_tokens_without_comments(file);
  if (grid.size() != 5) {
    input_error(filename, "Expected nrho, drho, nr, dr and cutoff on line 5.");
  }
  const int nrho = read_count(filename, grid[0], "nrho");
  const int nr = read_count(filename, grid[2], "nr");
  if (nrho < 2 || nr < 2 || nrho > INT_MAX / n || nr > INT_MAX / n / n) {
    input_error(filename, "Invalid grid dimensions.");
  }
  eam_data_.nrho = nrho;
  eam_data_.nr = nr;
  eam_data_.drho = read_value(filename, grid[1], "drho");
  eam_data_.dr = read_value(filename, grid[3], "dr");
  eam_data_.rc = read_value(filename, grid[4], "cutoff");
  if (eam_data_.drho <= 0.0f || eam_data_.dr <= 0.0f || eam_data_.rc <= 0.0f) {
    input_error(filename, "Grid spacings and cutoff must be positive.");
  }
  if (eam_data_.rc * (1.0f / eam_data_.dr) >= static_cast<float>(INT_MAX)) {
    input_error(filename, "Cutoff exceeds the radial index range.");
  }

  std::vector<float> F_rho, rho_r, phi_r;
  for (int i = 0; i < n; ++i) {
    if (get_tokens_without_comments(file).size() < 2) {
      input_error(filename, "Missing element data for " + eam_data_.elements_list[i] + ".");
    }
    read_section(file, filename, F_rho, nrho, "embedding");
    read_section(file, filename, rho_r, nr, "density");
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      read_section(file, filename, phi_r, nr, "pair");
    }
  }

  // Build packed (a,b,c,d) coefficient tables and upload to GPU.
  std::vector<float4> F_rho_packed(eam_data_.Nelements * eam_data_.nrho);
  std::vector<float4> rho_r_packed(eam_data_.Nelements * eam_data_.nr);
  std::vector<float4> phi_r_packed(eam_data_.Nelements * eam_data_.Nelements * eam_data_.nr);

  for (int i = 0; i < eam_data_.Nelements; ++i) {
    std::vector<float> y(
      F_rho.begin() + i * eam_data_.nrho, F_rho.begin() + (i + 1) * eam_data_.nrho);
    const auto coef = compute_lammps_spline(filename, eam_data_.drho, y, "embedding");
    std::copy(coef.begin(), coef.end(), F_rho_packed.begin() + i * eam_data_.nrho);
  }

  for (int i = 0; i < eam_data_.Nelements; ++i) {
    std::vector<float> y(rho_r.begin() + i * eam_data_.nr, rho_r.begin() + (i + 1) * eam_data_.nr);
    const auto coef = compute_lammps_spline(filename, eam_data_.dr, y, "density");
    std::copy(coef.begin(), coef.end(), rho_r_packed.begin() + i * eam_data_.nr);
  }

  auto pair = phi_r.begin();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      std::vector<float> y(pair, pair + nr);
      pair += nr;
      const auto coef = compute_lammps_spline(filename, eam_data_.dr, y, "pair");
      std::copy(coef.begin(), coef.end(), phi_r_packed.begin() + (i * n + j) * nr);
      if (i != j) {
        std::copy(coef.begin(), coef.end(), phi_r_packed.begin() + (j * n + i) * nr);
      }
    }
  }

  eam_data_.F_rho_g.resize(F_rho_packed.size());
  eam_data_.rho_r_g.resize(rho_r_packed.size());
  eam_data_.phi_r_g.resize(phi_r_packed.size());
  eam_data_.F_rho_g.copy_from_host(F_rho_packed.data(), F_rho_packed.size());
  eam_data_.rho_r_g.copy_from_host(rho_r_packed.data(), rho_r_packed.size());
  eam_data_.phi_r_g.copy_from_host(phi_r_packed.data(), phi_r_packed.size());
}

EAMAlloy::~EAMAlloy() = default;

static __global__ void find_force_eam_step1(
  const int N,
  const int num_owned,
  const size_t candidate_stride,
  Neighbor_Error* error,
  const Box box,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN,
  int* g_NL,
  const int* __restrict__ g_type,
  const int nr,
  const int nrho,
  const int Nelements,
  const float rc,
  const float dr,
  const float dr_inv,
  const float drho,
  const float drho_inv,
  const float4* __restrict__ F_rho_coef,
  const float4* __restrict__ rho_r_coef,
  const float4* __restrict__ phi_r_coef,
  float* d_F_rho_i,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_pe)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;

  if (n1 < N) {
    int NN = g_NN_global[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    const int i_type = g_type[n1];
    float rho = 0.0f;
    float pe_local = 0.0f;
    int count = 0;

    for (int i1 = 0; i1 < NN; ++i1) {
      int n2 = g_NL_global[n1 + candidate_stride * i1];
      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      if (d12 <= rc) {
        if (count < MAX_EAM_NEIGHBORS)
          g_NL[size_t(count) * N + n1] = n2;
        ++count;
        const int j_type = g_type[n2];

        int ii = static_cast<int>(d12 * dr_inv);
        if (ii > nr - 2)
          ii = nr - 2;
        float dx = d12 - ii * dr;

        float z2 = pair_value(ii, dx, i_type, j_type, Nelements, phi_r_coef, nr);
        pe_local += (z2 / d12) * 0.5f;
        rho += spline_value(ii, dx, j_type, rho_r_coef, nr);
      }
    }

    g_NN[n1] = checked_neighbor_count(n1, count, MAX_EAM_NEIGHBORS, Neighbor_Error::Eam, error);

    // F(rho) lookup with LAMMPS-style p-clamping and linear extrapolation for rho > rhomax.
    // The cubic on each interval is only valid for dx ∈ [0, drho]; clamping prevents the
    // polynomial from blowing up when atoms get very close and rho exceeds the table.
    const float rhomax = (nrho - 1) * drho;
    int jj = static_cast<int>(rho * drho_inv);
    if (jj > nrho - 2)
      jj = nrho - 2;
    if (jj < 0)
      jj = 0;
    float dx_F = rho - jj * drho;
    if (dx_F > drho)
      dx_F = drho;
    if (dx_F < 0.0f)
      dx_F = 0.0f;
    float4 Fc = __ldg(&F_rho_coef[i_type * nrho + jj]);
    float F_val = Fc.x + (Fc.y + (Fc.z + Fc.w * dx_F) * dx_F) * dx_F;
    float fp_local = Fc.y + (2.0f * Fc.z + 3.0f * Fc.w * dx_F) * dx_F;
    if (rho > rhomax) {
      F_val += fp_local * (rho - rhomax);
    }
    if (n1 < num_owned)
      g_pe[n1] += pe_local + F_val;
    d_F_rho_i[n1] = fp_local;
  }
}

static __global__ void find_force_eam_step2(
  const int N,
  const size_t center_stride,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const int nr,
  const int Nelements,
  const float dr,
  const float dr_inv,
  const float4* __restrict__ rho_r_coef,
  const float4* __restrict__ phi_r_coef,
  const float* __restrict__ d_F_rho_i,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;

  if (n1 < N) {
    int NN = g_NN[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    const int i_type = g_type[n1];
    float Fp1 = __ldg(&d_F_rho_i[n1]);

    float fx_sum = 0.0f, fy_sum = 0.0f, fz_sum = 0.0f;
    float vxx = 0.0f, vyy = 0.0f, vzz = 0.0f;
    float vxy = 0.0f, vxz = 0.0f, vyz = 0.0f;

    for (int i1 = 0; i1 < NN; ++i1) {
      int n2 = g_NL[n1 + center_stride * i1];
      float xij, yij, zij;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, xij, yij, zij);
      float r = sqrt(xij * xij + yij * yij + zij * zij);
      const int j_type = __ldg(&g_type[n2]);
      float Fp2 = __ldg(&d_F_rho_i[n2]);

      int ii = static_cast<int>(r * dr_inv);
      if (ii > nr - 2)
        ii = nr - 2;
      float dx = r - ii * dr;

      float rinv = 1.0f / r;
      float z2, dz2_dr;
      pair_value_and_deriv(ii, dx, i_type, j_type, Nelements, phi_r_coef, nr, z2, dz2_dr);
      float phi_ij = z2 * rinv;
      float d_phi_r_i = (dz2_dr - phi_ij) * rinv;

      float d_F_i = spline_deriv(ii, dx, j_type, rho_r_coef, nr) * Fp1;
      float d_F_j = spline_deriv(ii, dx, i_type, rho_r_coef, nr) * Fp2;

      float fij = d_phi_r_i + d_F_i + d_F_j;
      float fx = fij * xij * rinv;
      float fy = fij * yij * rinv;
      float fz = fij * zij * rinv;

      fx_sum += fx;
      fy_sum += fy;
      fz_sum += fz;

      // The per-atom virial uses the derivative of the neighboring site energy,
      // not half of the total pair force. The force calculation above is unchanged.
      const float incoming = (0.5f * d_phi_r_i + d_F_j) * rinv;
      const float vfx = incoming * xij;
      const float vfy = incoming * yij;
      const float vfz = incoming * zij;
      vxx -= vfx * xij;
      vyy -= vfy * yij;
      vzz -= vfz * zij;
      vxy -= vfx * yij;
      vxz -= vfx * zij;
      vyz -= vfy * zij;
    }

    g_fx[n1] += fx_sum;
    g_fy[n1] += fy_sum;
    g_fz[n1] += fz_sum;
    g_virial[n1 + 0 * N] += vxx;
    g_virial[n1 + 1 * N] += vyy;
    g_virial[n1 + 2 * N] += vzz;
    g_virial[n1 + 3 * N] += vxy;
    g_virial[n1 + 4 * N] += vxz;
    g_virial[n1 + 5 * N] += vyz;
    g_virial[n1 + 6 * N] += vxy;
    g_virial[n1 + 7 * N] += vxz;
    g_virial[n1 + 8 * N] += vyz;
  }
}

// Force evaluation wrapper
void EAMAlloy::compute_forces(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&)
{
  const size_t stride = domain.position_stride;
  const size_t owned = domain.num_owned;
  const int grid1 = (domain.num_centers - 1) / BLOCK_SIZE_FORCE + 1;
  const int grid2 = (domain.num_owned - 1) / BLOCK_SIZE_FORCE + 1;
  if (eam_data_.d_F_rho_i_g.size() != static_cast<size_t>(domain.num_centers)) {
    eam_data_.d_F_rho_i_g.resize_reuse(domain.num_centers);
    eam_data_.NN.resize_reuse(domain.num_centers);
  }
  const size_t slots = local_neighbor_slots(domain.num_centers, candidates, MAX_EAM_NEIGHBORS);
  if (eam_data_.NL.size() != slots)
    eam_data_.NL.resize_reuse(slots);

  const float4* F_rho_coef = eam_data_.F_rho_g.data();
  const float4* rho_r_coef = eam_data_.rho_r_g.data();
  const float4* phi_r_coef = eam_data_.phi_r_g.data();

  find_force_eam_step1<<<grid1, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    domain.num_centers,
    domain.num_owned,
    candidates.stride,
    candidates.max_neighbors > MAX_EAM_NEIGHBORS ? neighbor_error_buffer(domain) : nullptr,
    domain.box,
    candidates.NN,
    candidates.NL,
    eam_data_.NN.data(),
    eam_data_.NL.data(),
    domain.type,
    eam_data_.nr,
    eam_data_.nrho,
    eam_data_.Nelements,
    eam_data_.rc,
    eam_data_.dr,
    1.0f / eam_data_.dr,
    eam_data_.drho,
    1.0f / eam_data_.drho,
    F_rho_coef,
    rho_r_coef,
    phi_r_coef,
    eam_data_.d_F_rho_i_g.data(),
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    domain.potential);
  GPU_CHECK_KERNEL

  find_force_eam_step2<<<grid2, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    domain.num_owned,
    domain.num_centers,
    domain.box,
    eam_data_.NN.data(),
    eam_data_.NL.data(),
    domain.type,
    eam_data_.nr,
    eam_data_.Nelements,
    eam_data_.dr,
    1.0f / eam_data_.dr,
    rho_r_coef,
    phi_r_coef,
    eam_data_.d_F_rho_i_g.data(),
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    domain.force,
    domain.force + owned,
    domain.force + 2 * owned,
    domain.virial);
  GPU_CHECK_KERNEL
}
