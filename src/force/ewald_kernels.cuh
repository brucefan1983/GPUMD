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

#pragma once
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

namespace
{
struct KPoints {
  std::vector<float> x, y, z, g, h;
};

struct EwaldOutput {
  float* derivative;
  double* force;
  double* virial;
  double* energy;
};

static void cross_product(const float a[3], const float b[3], float c[3])
{
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}

static float get_area(const float* a, const float* b)
{
  const float s1 = a[1] * b[2] - a[2] * b[1];
  const float s2 = a[2] * b[0] - a[0] * b[2];
  const float s3 = a[0] * b[1] - a[1] * b[0];
  return sqrt(s1 * s1 + s2 * s2 + s3 * s3);
}

void make_dispersion_table(const double* box, float alpha, KPoints& table)
{
  float h[9];
  std::copy(box, box + 9, h);
  const float det = h[0] * (h[4] * h[8] - h[5] * h[7]) + h[1] * (h[5] * h[6] - h[3] * h[8]) +
                    h[2] * (h[3] * h[7] - h[4] * h[6]);
  const float a1[3] = {h[0], h[3], h[6]};
  const float a2[3] = {h[1], h[4], h[7]};
  const float a3[3] = {h[2], h[5], h[8]};
  float b1[3] = {0.0f};
  float b2[3] = {0.0f};
  float b3[3] = {0.0f};
  cross_product(a2, a3, b1);
  cross_product(a3, a1, b2);
  cross_product(a1, a2, b3);

  const float two_pi = 6.2831853f;
  const float two_pi_over_det = two_pi / det;
  for (int d = 0; d < 3; ++d) {
    b1[d] *= two_pi_over_det;
    b2[d] *= two_pi_over_det;
    b3[d] *= two_pi_over_det;
  }
  const float alpha_factor = 0.25f / (alpha * alpha);
  const float volume_k = two_pi * two_pi * two_pi / std::abs(det);
  const int n1_max = alpha * two_pi * get_area(b2, b3) / volume_k;
  const int n2_max = alpha * two_pi * get_area(b3, b1) / volume_k;
  const int n3_max = alpha * two_pi * get_area(b1, b2) / volume_k;
  const float ksq_max = two_pi * two_pi * alpha * alpha;

  for (int n1 = 0; n1 <= n1_max; ++n1) {
    for (int n2 = -n2_max; n2 <= n2_max; ++n2) {
      for (int n3 = -n3_max; n3 <= n3_max; ++n3) {
        if (n1 == 0 && (n2 < 0 || (n2 == 0 && n3 < 0)))
          continue;
        const float kx = n1 * b1[0] + n2 * b2[0] + n3 * b3[0];
        const float ky = n1 * b1[1] + n2 * b2[1] + n3 * b3[1];
        const float kz = n1 * b1[2] + n2 * b2[2] + n3 * b3[2];
        const float ksq = kx * kx + ky * ky + kz * kz;
        if (ksq < ksq_max) {
          table.x.emplace_back(kx);
          table.y.emplace_back(ky);
          table.z.emplace_back(kz);
          const float sqrt_pi = 1.77245385f;
          if (ksq == 0.0f) {
            // k=0 occurs once, unlike each nonzero +/-k pair.
            table.g.emplace_back(
              -std::abs(two_pi_over_det) * sqrt_pi * alpha * alpha * alpha / 12.0f);
            table.h.emplace_back(0.0f);
          } else {
            const float b2 = ksq * alpha_factor;
            const float b = sqrt(b2);
            const float exp_b2 = exp(-b2);
            const float k = sqrt(ksq);
            const float erfc_b = erfc(b);
            const float prefactor = std::abs(two_pi_over_det) * sqrt_pi / 24.0f;
            const float c1 = -k * ksq * (sqrt_pi * erfc_b + (0.5f / b2 - 1.0f) * exp_b2 / b);
            const float c2 = 3.0f * k * (sqrt_pi * erfc_b - exp_b2 / b);
            table.g.emplace_back(prefactor * c1);
            table.h.emplace_back(prefactor * c2);
          }
        }
      }
    }
  }
}

static __global__ void find_structure_factor(
  const int num_kpoints,
  const int N,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  float* g_S_real,
  float* g_S_imag)
{
  int nk = blockIdx.x * blockDim.x + threadIdx.x;
  if (nk < num_kpoints) {
    float S_real = 0.0f;
    float S_imag = 0.0f;
    for (int n = 0; n < N; ++n) {
      float kr = g_kx[nk] * float(g_x[n]) + g_ky[nk] * float(g_y[n]) + g_kz[nk] * float(g_z[n]);
      const float charge = g_charge[n];
      float sin_kr = sin(kr);
      float cos_kr = cos(kr);
      S_real += charge * cos_kr;
      S_imag -= charge * sin_kr;
    }
    g_S_real[nk] = S_real;
    g_S_imag[nk] = S_imag;
  }
}

template <bool split>
static __global__ void find_force_vdw_reciprocal_space(
  const int N,
  const int num_kpoints,
  const float alpha,
  const float* g_C6,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G_vdw,
  const float* g_G_vdw_virial,
  const float* g_S_real,
  const float* g_S_imag,
  EwaldOutput out,
  double* partial,
  bool charged)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const float C6_1 = g_C6[n];
    const float alpha_squared = alpha * alpha;
    const float alpha_sixth = alpha_squared * alpha_squared * alpha_squared;
    double temp_energy_sum = 0.0;
    float temp_virial_sum[6] = {0.0f};
    float temp_force_sum[3] = {0.0f};
    float temp_D_C6_sum = 0.0f;
    for (int nk = 0; nk < num_kpoints; ++nk) {
      const float kx = g_kx[nk];
      const float ky = g_ky[nk];
      const float kz = g_kz[nk];
      const float kr = kx * float(g_x[n]) + ky * float(g_y[n]) + kz * float(g_z[n]);
      const float G = g_G_vdw[nk];
      const float H = g_G_vdw_virial[nk];
      const float S_real = g_S_real[nk];
      const float S_imag = g_S_imag[nk];
      float sin_kr = sin(kr);
      float cos_kr = cos(kr);
      const float imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
      const float SE = S_real * cos_kr - S_imag * sin_kr;
      const float GSE = G * SE;
      // Use the per-atom partition of MD Ewald; summing C6_1 * SE gives |S|^2.
      const float C6_GSE = C6_1 * GSE;
      const float C6_HSE = C6_1 * H * SE;
      temp_energy_sum += C6_GSE;
      temp_virial_sum[0] += C6_GSE - C6_HSE * kx * kx; // xx
      temp_virial_sum[1] += C6_GSE - C6_HSE * ky * ky; // yy
      temp_virial_sum[2] += C6_GSE - C6_HSE * kz * kz; // zz
      temp_virial_sum[3] -= C6_HSE * kx * ky;          // xy
      temp_virial_sum[4] -= C6_HSE * ky * kz;          // yz
      temp_virial_sum[5] -= C6_HSE * kz * kx;          // zx
      temp_D_C6_sum += GSE;
      temp_force_sum[0] += kx * imag_term;
      temp_force_sum[1] += ky * imag_term;
      temp_force_sum[2] += kz * imag_term;
    }
    if (split) {
      const size_t stride = N;
      const float factor = 2.0f * C6_1;
      partial[n] = (charged ? partial[n] : 0.0) + temp_energy_sum;
      for (int d = 0; d < 3; ++d) {
        const size_t i = n + (1 + d) * stride;
        partial[i] = (charged ? partial[i] : 0.0) + factor * temp_force_sum[d];
      }
      for (int d = 0; d < 6; ++d) {
        const size_t i = n + (4 + d) * stride;
        partial[i] = (charged ? partial[i] : 0.0) + temp_virial_sum[d];
      }
      partial[n + (charged ? 11 : 10) * stride] = 2.0f * temp_D_C6_sum;
      return;
    }
    // Remove the r=0 self interaction contained in the structure factor.
    out.energy[n] += temp_energy_sum + double(alpha_sixth) * C6_1 * C6_1 / 12.0;
    out.virial[n + 0 * N] += temp_virial_sum[0];
    out.virial[n + 1 * N] += temp_virial_sum[1];
    out.virial[n + 2 * N] += temp_virial_sum[2];
    out.virial[n + 3 * N] += temp_virial_sum[3];
    out.virial[n + 4 * N] += temp_virial_sum[5];
    out.virial[n + 5 * N] += temp_virial_sum[4];
    out.virial[n + 6 * N] += temp_virial_sum[3];
    out.virial[n + 7 * N] += temp_virial_sum[5];
    out.virial[n + 8 * N] += temp_virial_sum[4];
    out.derivative[n] = 2.0f * temp_D_C6_sum + alpha_sixth * C6_1 / 6.0f;
    const float C6_factor = 2.0f * C6_1;
    out.force[n] += C6_factor * temp_force_sum[0];
    out.force[n + N] += C6_factor * temp_force_sum[1];
    out.force[n + 2 * N] += C6_factor * temp_force_sum[2];
  }
}

} // namespace
