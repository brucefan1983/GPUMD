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
References:
  Charge assignment weights: M. Deserno and C. Holm, J. Chem. Phys. 109, 7678 (1998), Appendix E.
  Charge influence function: V. Ballenegger, J. J. Cerdà, and C. Holm, J. Chem. Theory Comput.
    8, 936 (2012), Eqs. (2.21), (2.25), and (2.26).
  Dispersion: R. E. Isele-Holder et al., J. Chem. Phys. 137, 174107 (2012), Eqs. (3) and (7).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once
#include "pppm.cuh"
#include "utilities/gpu_macro.cuh"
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
  float kx, ky, kz, G;
};

struct DispersionMode {
  float G, H;
};

__device__ inline PPPMMode pppm_mode(
  const PPPM::Para& para,
  int x,
  int y,
  int z,
  DispersionMode* dispersion = nullptr,
  bool has_charge = true)
{
  int nk[3] = {x, y, z};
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

  float numerator = sinc(0.5f * para.two_pi_over_K[0] * nk[0]);
  numerator *= sinc(0.5f * para.two_pi_over_K[1] * nk[1]);
  numerator *= sinc(0.5f * para.two_pi_over_K[2] * nk[2]);
  numerator = numerator * numerator * numerator * numerator * numerator;
  numerator *= numerator;

  float G_opt = 0.0f;
  if (has_charge && ksq != 0.0f) {
    G_opt = numerator * para.two_pi_over_V / ksq * exp(-ksq * para.alpha_factor);
    G_opt /= denominator[0] * denominator[1] * denominator[2];
  }
  if (dispersion) {
    const double sqrt_pi = 1.772453850905516;
    const double alpha = para.alpha;
    const double mesh_factor = numerator / double(denominator[0] * denominator[1] * denominator[2]);
    const double prefactor = para.two_pi_over_V * sqrt_pi * mesh_factor;
    const double b2 = double(ksq) * para.alpha_factor;
    const double b = sqrt(b2);
    const double exp_b2 = exp(-b2);
    const double E = exp_b2 - sqrt_pi * b * erfc(b);
    const double B = exp_b2 - 2.0 * b2 * E;
    dispersion->G = -prefactor * alpha * alpha * alpha * B / 12.0;
    dispersion->H = ksq == 0.0f ? 0.0f : -prefactor * alpha * E / 8.0;
  }
  return {kx, ky, kz, G_opt};
}

__constant__ float W_coeff[5][5] = {
  {2.6041667e-03f, -2.0833333e-02f, 6.2500000e-02f, -8.3333333e-02f, 4.1666667e-02f},
  {1.9791667e-01f, -4.5833333e-01f, 2.5000000e-01f, 1.6666667e-01f, -1.6666667e-01f},
  {5.9895833e-01f, 0.0000000e+00f, -6.2500000e-01f, 0.0000000e+00f, 2.5000000e-01f},
  {1.9791667e-01f, 4.5833333e-01f, 2.5000000e-01f, -1.6666667e-01f, -1.6666667e-01f},
  {2.6041667e-03f, 2.0833333e-02f, 6.2500000e-02f, 8.3333333e-02f, 4.1666667e-02f}};

__device__ inline void pppm_weights(float dx, float dy, float dz, float* Wx, float* Wy, float* Wz)
{
  for (int d = 0; d < 5; ++d) {
    Wx[d] =
      (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx +
      W_coeff[d][0];
    Wy[d] =
      (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy +
      W_coeff[d][0];
    Wz[d] =
      (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz +
      W_coeff[d][0];
  }
}

__device__ inline bool valid_mesh_center(float shifted, int size)
{
  return shifted > 1 - size && shifted < 2 * size - 2;
}

__device__ inline bool pppm_stencil(
  const PPPM::Para& para,
  const Box& box,
  double x,
  double y,
  double z,
  int& ix,
  int& iy,
  int& iz,
  float* Wx,
  float* Wy,
  float* Wz)
{
  const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
  const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
  const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
  const float tx = sx + 0.5f;
  const float ty = sy + 0.5f;
  const float tz = sz + 0.5f;
  if (
    !valid_mesh_center(tx, para.K[0]) || !valid_mesh_center(ty, para.K[1]) ||
    !valid_mesh_center(tz, para.K[2]))
    return false;
  ix = int(tx);
  iy = int(ty);
  iz = int(tz);
  pppm_weights(sx - ix, sy - iy, sz - iz, Wx, Wy, Wz);
  return true;
}

__device__ inline int get_index_within_mesh(const int K, const int n)
{
  int y = n;
  if (n >= K) {
    y = n - K;
  } else if (n < 0) {
    y = n + K;
  }
  return y;
}

__device__ inline float pppm_charge_H(float alpha_factor, float G, float ksq)
{
  return ksq == 0.0f ? 0.0f : G * (2.0f * alpha_factor + 2.0f / ksq);
}

__device__ inline void pppm_virial_components(float G, float H, float x, float y, float z, float* B)
{
  B[0] = G - H * x * x;
  B[1] = G - H * y * y;
  B[2] = G - H * z * z;
  B[3] = -H * x * y;
  B[4] = -H * y * z;
  B[5] = -H * z * x;
}

__device__ inline void pppm_add_virial(int n, int N, int component, float value, double* virial)
{
  const int index = component == 4 ? 5 : (component == 5 ? 4 : component);
  virial[n + index * N] += value;
  if (index >= 3)
    virial[n + (index + 3) * N] += value;
}

template <bool per_atom>
__device__ inline void pppm_add_fields(
  int n,
  int N,
  float prefactor,
  float source,
  const float* values,
  float* derivative,
  double* force,
  double* virial,
  double* potential)
{
  const float factor = prefactor * source;
  const float force_factor = per_atom ? 2.0f * factor : factor * 2.0f;
  derivative[n] = 2.0f * prefactor * values[0];
  for (int d = 0; d < 3; ++d)
    force[n + d * N] += force_factor * values[d + 1];
  if (per_atom) {
    for (int d = 0; d < 6; ++d)
      pppm_add_virial(n, N, d, factor * values[4 + d], virial);
    potential[n] += factor * values[0];
  }
}

void __global__ ik_times_mesh_times_G(
  const PPPM::Para para,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const gpufftComplex* g_mesh_fft,
  gpufftComplex* g_mesh_fft_x,
  gpufftComplex* g_mesh_fft_y,
  gpufftComplex* g_mesh_fft_z)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    const float G = g_G[n];
    gpufftComplex mesh_fft = g_mesh_fft[n];
    g_mesh_fft_x[n] = {mesh_fft.y * kx * G, -mesh_fft.x * kx * G};
    g_mesh_fft_y[n] = {mesh_fft.y * ky * G, -mesh_fft.x * ky * G};
    g_mesh_fft_z[n] = {mesh_fft.y * kz * G, -mesh_fft.x * kz * G};
  }
}

void __global__ find_mesh_G(
  const PPPM::Para para, const float* g_G, const gpufftComplex* g_mesh, gpufftComplex* g_mesh_G)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const float G = g_G[n];
    gpufftComplex mesh = g_mesh[n];
    g_mesh_G[n] = {mesh.x * G, mesh.y * G};
  }
}

}
