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

// LAMMPS-style Hermite cubic spline using centered finite-difference derivatives.
// Fills `out[m] = (a, b, c, d)` so that on interval m ∈ [0, n-2]:
//   f(r) = a + b*dx + c*dx^2 + d*dx^3,  dx = r - m*h
// For m = n-1 we store (y[n-1], y'(n-1)/h, 0, 0) — a linear extrapolation guard.
static void compute_lammps_spline(float h, const std::vector<float>& y, std::vector<float4>& out)
{
  const int n = static_cast<int>(y.size());
  out.assign(n, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
  if (n < 2)
    return;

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

EAMAlloy::EAMAlloy(Partition& partition, int direction, const char* filename)
  : LocalPotential(partition, direction)
{
  partition.print_info("EAM/Alloy");

  auto fail = [filename](const std::string& message) {
    PRINT_INPUT_ERROR(("EAM/alloy " + std::string(filename) + ": " + message).c_str());
  };
  auto read_count = [&](const std::string& token, const char* field) {
    std::istringstream input(token);
    int value = 0;
    if (!(input >> value) || !input.eof() || value <= 0) {
      fail(std::string("Invalid ") + field + ".");
    }
    return value;
  };
  auto read_value = [&](const std::string& token, const char* field) {
    double value = 0.0;
    if (!is_valid_real(token, &value) || std::abs(value) > std::numeric_limits<float>::max()) {
      fail(std::string("Invalid ") + field + " value '" + token + "'.");
    }
    return static_cast<float>(value);
  };

  std::ifstream file(filename);
  if (!file) {
    fail("Cannot open file.");
  }
  const auto header = get_tokens(file);
  std::string line;
  std::getline(file, line);
  std::getline(file, line);
  const auto elements = get_tokens_without_comments(file);
  if (header.size() < 3 || header[0] != "eam/alloy") {
    fail("Invalid header on line 1.");
  }
  const int n = read_count(header[1], "element count");
  if (
    static_cast<size_t>(n) != header.size() - 2 || elements.size() != header.size() - 1 ||
    read_count(elements[0], "element count") != n ||
    !std::equal(elements.begin() + 1, elements.end(), header.begin() + 2)) {
    fail("Element lists on lines 1 and 4 must match.");
  }
  num_elements_ = n;

  printf("Use %d-element EAM/Alloy potential with element(s): ", n);
  for (int i = 0; i < n; ++i) {
    printf("%s ", elements[i + 1].c_str());
  }
  printf("\n");

  const auto grid = get_tokens_without_comments(file);
  if (grid.size() != 5) {
    fail("Expected nrho, drho, nr, dr and cutoff on line 5.");
  }
  const int nrho = read_count(grid[0], "nrho");
  const int nr = read_count(grid[2], "nr");
  if (nrho < 2 || nr < 2 || nrho > INT_MAX / n || nr > INT_MAX / n / n) {
    fail("Invalid grid dimensions.");
  }
  nrho_ = nrho;
  nr_ = nr;
  drho_ = read_value(grid[1], "drho");
  dr_ = read_value(grid[3], "dr");
  const float cutoff = read_value(grid[4], "cutoff");
  if (drho_ <= 0.0f || dr_ <= 0.0f || cutoff <= 0.0f) {
    fail("Grid spacings and cutoff must be positive.");
  }
  if (cutoff * (1.0f / dr_) >= static_cast<float>(INT_MAX)) {
    fail("Cutoff exceeds the radial index range.");
  }

  rc = cutoff;

  auto read_section = [&](std::vector<float>& values, int count, const char* field) {
    while (count > 0) {
      if (!std::getline(file, line)) {
        fail(std::string("Incomplete ") + field + " table.");
      }
      for (const auto& token : get_tokens_without_comments(line)) {
        values.push_back(read_value(token, field));
        if (--count == 0) {
          break;
        }
      }
    }
  };
  std::vector<float> F_rho, rho_r, phi_r;
  for (int i = 0; i < n; ++i) {
    if (get_tokens_without_comments(file).size() < 2) {
      fail("Missing element data for " + elements[i + 1] + ".");
    }
    read_section(F_rho, nrho, "embedding");
    read_section(rho_r, nr, "density");
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      read_section(phi_r, nr, "pair");
    }
  }

  // Build packed (a,b,c,d) coefficient tables and upload to GPU.
  std::vector<float4> F_rho_packed(n * nrho);
  std::vector<float4> rho_r_packed(n * nr);
  std::vector<float4> phi_r_packed(n * n * nr);

  auto make_spline = [&](float h, const std::vector<float>& y, const char* field) {
    std::vector<float4> coef;
    compute_lammps_spline(h, y, coef);
    for (const auto& c : coef) {
      if (
        !std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z) || !std::isfinite(c.w)) {
        fail(std::string("Non-finite ") + field + " spline coefficient.");
      }
    }
    return coef;
  };
  for (int i = 0; i < n; ++i) {
    std::vector<float> y(F_rho.begin() + i * nrho, F_rho.begin() + (i + 1) * nrho);
    const auto coef = make_spline(drho_, y, "embedding");
    std::copy(coef.begin(), coef.end(), F_rho_packed.begin() + i * nrho);
  }

  for (int i = 0; i < n; ++i) {
    std::vector<float> y(rho_r.begin() + i * nr, rho_r.begin() + (i + 1) * nr);
    const auto coef = make_spline(dr_, y, "density");
    std::copy(coef.begin(), coef.end(), rho_r_packed.begin() + i * nr);
  }

  auto pair = phi_r.begin();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      std::vector<float> y(pair, pair + nr);
      pair += nr;
      const auto coef = make_spline(dr_, y, "pair");
      std::copy(coef.begin(), coef.end(), phi_r_packed.begin() + (i * n + j) * nr);
      if (i != j) {
        std::copy(coef.begin(), coef.end(), phi_r_packed.begin() + (j * n + i) * nr);
      }
    }
  }

  for (int p = 0; p < partition.num_partitions(); ++p) {
    partition.set_device(p);
    auto& data = data_[p];
    data.F_rho.resize(F_rho_packed.size());
    data.rho_r.resize(rho_r_packed.size());
    data.phi_r.resize(phi_r_packed.size());
    data.F_rho.copy_from_host(F_rho_packed.data());
    data.rho_r.copy_from_host(rho_r_packed.data());
    data.phi_r.copy_from_host(phi_r_packed.data());
  }
  partition.set_device(0);
}

static __global__ void find_force_eam_step1(
  const int num_centers,
  const size_t stride,
  const Box box,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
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

  if (n1 < num_centers) {
    int NN = g_NN_global[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    const int i_type = g_type[n1];
    float rho = 0.0f;
    float pe_local = 0.0f;

    for (int i1 = 0; i1 < NN; ++i1) {
      int n2 = g_NL_global[n1 + stride * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      if (d12 <= rc) {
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
    g_pe[n1] += pe_local + F_val;
    d_F_rho_i[n1] = fp_local;
  }
}

static __global__ void find_force_eam_step2(
  const int num_owned,
  const size_t stride,
  const size_t result_stride,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const int nr,
  const int Nelements,
  const float rc,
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

  if (n1 < num_owned) {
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
      int n2 = g_NL[n1 + stride * i1];
      float xij = g_x[n2] - x1;
      float yij = g_y[n2] - y1;
      float zij = g_z[n2] - z1;
      apply_mic(box, xij, yij, zij);
      float r = sqrt(xij * xij + yij * yij + zij * zij);
      if (r <= rc) {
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
    }

    g_fx[n1] += fx_sum;
    g_fy[n1] += fy_sum;
    g_fz[n1] += fz_sum;
    g_virial[n1 + 0 * result_stride] += vxx;
    g_virial[n1 + 1 * result_stride] += vyy;
    g_virial[n1 + 2 * result_stride] += vzz;
    g_virial[n1 + 3 * result_stride] += vxy;
    g_virial[n1 + 4 * result_stride] += vxz;
    g_virial[n1 + 5 * result_stride] += vyz;
    g_virial[n1 + 6 * result_stride] += vxy;
    g_virial[n1 + 7 * result_stride] += vxz;
    g_virial[n1 + 8 * result_stride] += vyz;
  }
}

PartitionRequirements EAMAlloy::partition_requirements(const Box& box) const
{
  return PartitionRequirements::large_box(box, rc, 2, "EAM-alloy");
}

void EAMAlloy::compute_local(int p, const LocalPartition& local, const Box& box, int, float)
{
  auto& data = data_[p];
  const auto& atoms = local.atoms;
  const auto& neighbors = local.neighbors;
  const int num_centers = local.layout.num_centers();
  const int num_owned = local.layout.num_owned();
  const size_t stride = neighbors.stride();
  const size_t local_stride = atoms.position_stride();
  const size_t result_stride = atoms.result_stride();
  const double* position = atoms.position.data();
  double* force = atoms.force.data();

  if (data.Fp.size() < stride)
    data.Fp.resize(stride);

  const int grid1 = (num_centers - 1) / BLOCK_SIZE_FORCE + 1;
  find_force_eam_step1<<<grid1, BLOCK_SIZE_FORCE, 0, local.stream>>>(
    num_centers,
    stride,
    box,
    neighbors.NN.data(),
    neighbors.NL.data(),
    atoms.type.data(),
    nr_,
    nrho_,
    num_elements_,
    rc,
    dr_,
    1.0f / dr_,
    drho_,
    1.0f / drho_,
    data.F_rho.data(),
    data.rho_r.data(),
    data.phi_r.data(),
    data.Fp.data(),
    position,
    position + local_stride,
    position + 2 * local_stride,
    atoms.potential.data());
  GPU_CHECK_KERNEL

  const int grid2 = (num_owned - 1) / BLOCK_SIZE_FORCE + 1;
  find_force_eam_step2<<<grid2, BLOCK_SIZE_FORCE, 0, local.stream>>>(
    num_owned,
    stride,
    result_stride,
    box,
    neighbors.NN.data(),
    neighbors.NL.data(),
    atoms.type.data(),
    nr_,
    num_elements_,
    rc,
    dr_,
    1.0f / dr_,
    data.rho_r.data(),
    data.phi_r.data(),
    data.Fp.data(),
    position,
    position + local_stride,
    position + 2 * local_stride,
    force,
    force + result_stride,
    force + 2 * result_stride,
    atoms.virial.data());
  GPU_CHECK_KERNEL
}
