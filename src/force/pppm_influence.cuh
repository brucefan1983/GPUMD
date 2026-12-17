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
#include "pppm.cuh"
#include <cmath>

namespace
{
__constant__ float sinc_coeff[6] = {
  1.0f, -1.6666667e-1f, 8.3333333e-3f, -1.9841270e-4f, 2.7557319e-6f, -2.5052108e-8f};
__constant__ float G_coeff[5] = {
  1.0000000e+00f, -1.6666667e+00f, 7.7777778e-01f, -8.9947090e-02f, 7.0546737e-04f};

__device__ inline float sinc(const float x)
{
  float y = 0.0f;
  if (x * x <= 1.0f) {
    float term = 1.0f;
    for (int i = 0; i < 6; ++i) {
      y += sinc_coeff[i] * term;
      term *= x * x;
    }
  } else {
    y = sin(x) / x;
  }
  return y;
}

struct PPPMMode {
  float kx, ky, kz, ksq, G;
};

struct DispersionMode {
  float kx, ky, kz, G, H;
};

__device__ inline PPPMMode
pppm_mode(const PPPM::Para& para, int x, int y, int z, DispersionMode* dispersion = nullptr)
{
  int nk[3] = {x, y, z};
  // Eqs. (2.25) and (2.26) in V. Ballenegger, J. J. Cerda, and C. Holm, JCTC 8, 936 (2012)
  float denominator[3] = {0.0f};
  for (int d = 0; d < 3; ++d) {
    if (nk[d] >= para.K_half[d]) {
      nk[d] -= para.K[d];
    }
    float t = sin(0.5f * para.two_pi_over_K[d] * nk[d]);
    t *= t;
    t = (((G_coeff[4] * t + G_coeff[3]) * t + G_coeff[2]) * t + G_coeff[1]) * t + G_coeff[0];
    denominator[d] = t * t;
  }
  const float kx = nk[0] * para.b[0][0] + nk[1] * para.b[1][0] + nk[2] * para.b[2][0];
  const float ky = nk[0] * para.b[0][1] + nk[1] * para.b[1][1] + nk[2] * para.b[2][1];
  const float kz = nk[0] * para.b[0][2] + nk[1] * para.b[1][2] + nk[2] * para.b[2][2];
  const float ksq = kx * kx + ky * ky + kz * kz;

  // Eqs. (2.21) and (2.25) in V. Ballenegger, J. J. Cerda, and C. Holm, JCTC 8, 936 (2012)
  float numerator = sinc(0.5f * para.two_pi_over_K[0] * nk[0]);
  numerator *= sinc(0.5f * para.two_pi_over_K[1] * nk[1]);
  numerator *= sinc(0.5f * para.two_pi_over_K[2] * nk[2]);
  numerator = numerator * numerator * numerator * numerator * numerator;
  numerator *= numerator;

  // Eqs. (2.25) in V. Ballenegger, J. J. Cerda, and C. Holm, JCTC 8, 936 (2012)
  float G_opt = 0.0f;
  if (ksq != 0.0f) {
    G_opt = numerator * para.two_pi_over_V / ksq * exp(-ksq * para.alpha_factor);
    G_opt /= denominator[0] * denominator[1] * denominator[2];
  }
  if (dispersion) {
    // Isele-Holder et al., JCP 137, 174107 (2012), Eqs. (3) and (7).
    // Retain only m=0 in the numerator alias sum, as in the charge channel.
    // G includes the attractive sign and 1/(2V) for a full FFT grid.
    // H = -2 dG/d(k^2), with the mesh factor held fixed under cell strain.
    // Use double here to reduce cancellation in the exponentially small tails.
    const double sqrt_pi = 1.772453850905516;
    const double alpha = para.alpha;
    const double mesh_factor = numerator / double(denominator[0] * denominator[1] * denominator[2]);
    const double prefactor = para.two_pi_over_V * sqrt_pi * mesh_factor;
    const double b2 = double(ksq) * para.alpha_factor;
    const double b = sqrt(b2);
    const double exp_b2 = exp(-b2);
    const double E = exp_b2 - sqrt_pi * b * erfc(b);
    const double B = exp_b2 - 2.0 * b2 * E;
    dispersion->kx = kx;
    dispersion->ky = ky;
    dispersion->kz = kz;
    dispersion->G = -prefactor * alpha * alpha * alpha * B / 12.0;
    dispersion->H = ksq == 0.0f ? 0.0f : -prefactor * alpha * E / 8.0;
  }
  return {kx, ky, kz, ksq, G_opt};
}
} // namespace
