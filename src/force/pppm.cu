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
The k-space part of the PPPM method.

Major contributors:
  Zheyong Fan: Initial implementation.
  Yingqin Lin: Corrected zero-wavevector handling in the virial mesh.
  Paul Erhart: Electrostatic force-error estimates.
------------------------------------------------------------------------------*/

#include "pppm.cuh"
#include "pppm_kernels.cuh"
#include "pppm_partition.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <vector>

namespace
{

constexpr int max_mesh_points = 512 * 512 * 512;

bool is_good_K(int n)
{
  const int primes[4] = {2, 3, 5, 7};
  for (int p : primes) {
    while (n % p == 0) {
      n /= p;
    }
  }
  return n == 1;
}

int get_best_K(const double required)
{
  int n = static_cast<int>(std::ceil(std::fmin(required, max_mesh_points)));
  if (n < 16) {
    n = 16;
  }
  if (n % 2 != 0) {
    ++n;
  }
  while (!is_good_K(n)) {
    n += 2;
  }
  return n;
}

void __global__
find_k_and_G_opt(const PPPM::Para para, float* g_kx, float* g_ky, float* g_kz, float* g_G)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const int z = n / para.K0K1;
    const int y = (n - z * para.K0K1) / para.K[0];
    const auto mode = pppm_mode(para, n % para.K[0], y, z);
    g_kx[n] = mode.kx;
    g_ky[n] = mode.ky;
    g_kz[n] = mode.kz;
    g_G[n] = mode.G;
  }
}

void __global__ set_mesh_to_zero(const PPPM::Para para, gpufftComplex* g_mesh)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    g_mesh[n].x = 0.0f;
    g_mesh[n].y = 0.0f;
  }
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

__global__ void find_mesh(
  const int N,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  gpufftComplex* g_mesh)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = g_charge[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    const float dx = sx - ix;      // (-0.5, 0.5)
    const float dy = sy - iy;      // (-0.5, 0.5)
    const float dz = sz - iz;      // (-0.5, 0.5)
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    pppm_weights(dx, dy, dz, Wx, Wy, Wz);
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0); // can be 0, ..., K[0]-1
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1); // can be 0, ..., K[1]-1
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2); // can be 0, ..., K[2]-1
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          atomicAdd(&g_mesh[neighbor012].x, q * W);
        }
      }
    }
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

void __global__ find_mesh_virial(
  const PPPM::Para para,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const gpufftComplex* g_S,
  gpufftComplex* g_mesh_virial_xx,
  gpufftComplex* g_mesh_virial_yy,
  gpufftComplex* g_mesh_virial_zz,
  gpufftComplex* g_mesh_virial_xy,
  gpufftComplex* g_mesh_virial_yz,
  gpufftComplex* g_mesh_virial_zx)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    const float ksq = kx * kx + ky * ky + kz * kz;
    if (ksq != 0.0f) {
      const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
      const float G = g_G[n];
      const gpufftComplex S = g_S[n];
      const float GSx = G * S.x;
      const float GSy = G * S.y;
      float B = 1.0f - alpha_k_factor * kx * kx;
      g_mesh_virial_xx[n] = {B * GSx, B * GSy};
      B = 1.0f - alpha_k_factor * ky * ky;
      g_mesh_virial_yy[n] = {B * GSx, B * GSy};
      B = 1.0f - alpha_k_factor * kz * kz;
      g_mesh_virial_zz[n] = {B * GSx, B * GSy};
      B = -alpha_k_factor * kx * ky;
      g_mesh_virial_xy[n] = {B * GSx, B * GSy};
      B = -alpha_k_factor * ky * kz;
      g_mesh_virial_yz[n] = {B * GSx, B * GSy};
      B = -alpha_k_factor * kz * kx;
      g_mesh_virial_zx[n] = {B * GSx, B * GSy};
    } else {
      // The k = 0 mode must be reset explicitly because mesh_virial_ is reused in-place
      // across steps and later overwritten by inverse FFT output.
      g_mesh_virial_xx[n] = {0.0f, 0.0f};
      g_mesh_virial_yy[n] = {0.0f, 0.0f};
      g_mesh_virial_zz[n] = {0.0f, 0.0f};
      g_mesh_virial_xy[n] = {0.0f, 0.0f};
      g_mesh_virial_yz[n] = {0.0f, 0.0f};
      g_mesh_virial_zx[n] = {0.0f, 0.0f};
    }
  }
}

__global__ void find_force_from_field(
  const int N,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = K_C_SP * g_charge[n] * 2.0f;
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    const float dx = sx - ix;      // (-0.5, 0.5)
    const float dy = sy - iy;      // (-0.5, 0.5)
    const float dz = sz - iz;      // (-0.5, 0.5)
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    pppm_weights(dx, dy, dz, Wx, Wy, Wz);
    float D_real = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0); // can be 0, ..., K[0]-1
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1); // can be 0, ..., K[1]-1
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2); // can be 0, ..., K[2]-1
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    g_fx[n] += q * E[0];
    g_fy[n] += q * E[1];
    g_fz[n] += q * E[2];
  }
}

__global__ void find_force_virial_potential_from_field(
  const int N,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  const gpufftComplex* g_mesh_virial_xx,
  const gpufftComplex* g_mesh_virial_yy,
  const gpufftComplex* g_mesh_virial_zz,
  const gpufftComplex* g_mesh_virial_xy,
  const gpufftComplex* g_mesh_virial_yz,
  const gpufftComplex* g_mesh_virial_zx,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = K_C_SP * g_charge[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    const float dx = sx - ix;      // (-0.5, 0.5)
    const float dy = sy - iy;      // (-0.5, 0.5)
    const float dz = sz - iz;      // (-0.5, 0.5)
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    pppm_weights(dx, dy, dz, Wx, Wy, Wz);
    float D_real = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    float V[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0); // can be 0, ..., K[0]-1
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1); // can be 0, ..., K[1]-1
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2); // can be 0, ..., K[2]-1
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
          V[0] += W * g_mesh_virial_xx[neighbor012].x;
          V[1] += W * g_mesh_virial_yy[neighbor012].x;
          V[2] += W * g_mesh_virial_zz[neighbor012].x;
          V[3] += W * g_mesh_virial_xy[neighbor012].x;
          V[4] += W * g_mesh_virial_yz[neighbor012].x;
          V[5] += W * g_mesh_virial_zx[neighbor012].x;
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    g_fx[n] += 2.0f * q * E[0];
    g_fy[n] += 2.0f * q * E[1];
    g_fz[n] += 2.0f * q * E[2];
    // virial order
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n + 0 * N] += q * V[0]; // xx
    g_virial[n + 1 * N] += q * V[1]; // yy
    g_virial[n + 2 * N] += q * V[2]; // zz
    g_virial[n + 3 * N] += q * V[3]; // xy
    g_virial[n + 6 * N] += q * V[3]; // yx
    g_virial[n + 5 * N] += q * V[4]; // yz
    g_virial[n + 8 * N] += q * V[4]; // zy
    g_virial[n + 4 * N] += q * V[5]; // xz
    g_virial[n + 7 * N] += q * V[5]; // zx
    g_pe[n] += q * D_real;
  }
}

void __global__ find_potential_and_virial(
  const int N,
  const PPPM::Para para,
  const gpufftComplex* g_S,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  double* g_virial,
  double* g_pe)
{
  const int tid = threadIdx.x;
  int number_of_batches = (para.K0K1K2 - 1) / 1024 + 1;
  __shared__ float s_data[1024];
  float data = 0.0f;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < para.K0K1K2) {
      gpufftComplex S = g_S[n];
      const float GSS = g_G[n] * (S.x * S.x + S.y * S.y);
      const float kx = g_kx[n];
      const float ky = g_ky[n];
      const float kz = g_kz[n];
      const float ksq = kx * kx + ky * ky + kz * kz;
      if (ksq != 0.0f) {
        const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
        switch (blockIdx.x) {
          case 0:
            data += GSS * (1.0f - alpha_k_factor * kx * kx); // xx
            break;
          case 1:
            data += GSS * (1.0f - alpha_k_factor * ky * ky); // yy
            break;
          case 2:
            data += GSS * (1.0f - alpha_k_factor * kz * kz); // zz
            break;
          case 3:
            data -= GSS * (alpha_k_factor * kx * ky); // xy
            break;
          case 4:
            data -= GSS * (alpha_k_factor * ky * kz); // yz
            break;
          case 5:
            data -= GSS * (alpha_k_factor * kz * kx); // zx
            break;
          case 6:
            data += GSS; // potential
            break;
        }
      }
    }
  }
  s_data[tid] = data;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }

  number_of_batches = (N - 1) / 1024 + 1;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < N) {
      // virial order
      // xx xy xz    0 3 4
      // yx yy yz    6 1 5
      // zx zy zz    7 8 2
      switch (blockIdx.x) {
        case 0:
          g_virial[n + 0 * N] += s_data[0] * para.potential_factor; // xx
          break;
        case 1:
          g_virial[n + 1 * N] += s_data[0] * para.potential_factor; // yy
          break;
        case 2:
          g_virial[n + 2 * N] += s_data[0] * para.potential_factor; // zz
          break;
        case 3:
          g_virial[n + 3 * N] += s_data[0] * para.potential_factor; // xy
          g_virial[n + 6 * N] += s_data[0] * para.potential_factor; // yx
          break;
        case 4:
          g_virial[n + 5 * N] += s_data[0] * para.potential_factor; // yz
          g_virial[n + 8 * N] += s_data[0] * para.potential_factor; // zy
          break;
        case 5:
          g_virial[n + 4 * N] += s_data[0] * para.potential_factor; // xz
          g_virial[n + 7 * N] += s_data[0] * para.potential_factor; // zx
          break;
        case 6:
          g_pe[n] += s_data[0] * para.potential_factor;
          break;
      }
    }
  }
}

} // namespace

PPPM::PPPM() = default;

PPPM::~PPPM() { destroy_plans(); }

void PPPM::destroy_plans()
{
  if (plan_initialized_) {
    gpufftDestroy(plan_);
    plan_initialized_ = false;
  }
  if (plan_virial_initialized_) {
    gpufftDestroy(plan_virial_);
    plan_virial_initialized_ = false;
  }
}

void PPPM::allocate_memory()
{
  destroy_plans();
  kx_.resize(para_.K0K1K2);
  ky_.resize(para_.K0K1K2);
  kz_.resize(para_.K0K1K2);
  G_.resize(para_.K0K1K2);
  mesh_.resize(para_.K0K1K2);
  mesh_G_.resize(para_.K0K1K2);
  mesh_x_.resize(para_.K0K1K2);
  mesh_y_.resize(para_.K0K1K2);
  mesh_z_.resize(para_.K0K1K2);
  // para_.K[2] is the slowest changing dimension; para_.K[0] is the fastest changing dimension
  if (gpufftPlan3d(&plan_, para_.K[2], para_.K[1], para_.K[0], GPUFFT_C2C) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: Plan creation failed" << std::endl;
    exit(1);
  }
  plan_initialized_ = true;

  if (need_peratom_virial_) {
    mesh_virial_.resize(para_.K0K1K2 * 6);
    int n[3] = {para_.K[2], para_.K[1], para_.K[0]};
    if (
      gpufftPlanMany(
        &plan_virial_, 3, n, NULL, 1, para_.K0K1K2, NULL, 1, para_.K0K1K2, GPUFFT_C2C, 6) !=
      GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: plan_virial creation failed" << std::endl;
      exit(1);
    }
    plan_virial_initialized_ = true;
  }
}

void PPPM::initialize(
  const float alpha_input, const bool need_peratom_virial_input, const double mesh_spacing_input)
{
  destroy_plans();
  para_ = {};
  mesh_reported_ = false;
  mesh_spacing_ = mesh_spacing_input;
  need_peratom_virial_ = need_peratom_virial_input;
  para_.alpha = alpha_input;
  para_.alpha_factor = 0.25f / (para_.alpha * para_.alpha);
}

const PPPM::Para& PPPM::update_parameters(const int N, const Box& box)
{
  if (N < 1)
    PRINT_INPUT_ERROR("PPPM requires a positive atom count.");
  const float two_pi = 6.2831853f;
  const double volume = box.get_volume();
  para_.two_pi_over_V = two_pi / volume;
  for (int d = 0; d < 3; ++d) {
    // The reciprocal vectors inside the cutoff sphere reach |m_d| = k_max |a_d| / (2 pi) along
    // b_d, so the number of mesh points follows the length of cell vector d.
    const double required = box.get_cell_vector_length(d) / mesh_spacing_;
    if (required > para_.K[d]) {
      para_.K[d] = get_best_K(required);
    }
    para_.K_half[d] = para_.K[d] / 2;
    para_.two_pi_over_K[d] = two_pi / para_.K[d];
  }
  const double number_of_points = double(para_.K[0]) * para_.K[1] * para_.K[2];
  if (number_of_points > max_mesh_points) {
    PRINT_INPUT_ERROR("PPPM mesh is too large; increase spacing or reduce the box size.");
  }
  para_.K0K1 = para_.K[0] * para_.K[1];
  para_.K0K1K2 = static_cast<int>(number_of_points);
  para_.potential_factor = K_C_SP / N;
  for (int d = 0; d < 3; ++d) {
    para_.b[0][d] = two_pi * (float)box.cpu_h[9 + d];
    para_.b[1][d] = two_pi * (float)box.cpu_h[12 + d];
    para_.b[2][d] = two_pi * (float)box.cpu_h[15 + d];
  }
  return para_;
}

void PPPM::report_mesh_once(
  const int number_of_charges, const Box& box, const GPU_Vector<float>& charge)
{
  if (mesh_reported_)
    return;
  mesh_reported_ = true;
  const double volume = box.get_volume();
  printf(
    "PPPM mesh: %d x %d x %d (target spacing %.17g A; actual spacing %.17g %.17g %.17g A).\n",
    para_.K[0],
    para_.K[1],
    para_.K[2],
    mesh_spacing_,
    box.get_cell_vector_length(0) / para_.K[0],
    box.get_cell_vector_length(1) / para_.K[1],
    box.get_cell_vector_length(2) / para_.K[2]);

  // Root-mean-square force error for ik differentiation and five-point charge assignment
  // with the optimal influence function, Eq. (38) of M. Deserno and C. Holm, JCP 109, 7694 (1998).
  // The coefficients are a_m^(5) of Table II therein.
  // Eq. (38) holds for a cubic box. Here it is evaluated per direction with the thickness of the
  // cell as L and the mesh spacing along the cell vector as h, and the root mean square of the
  // three values is reported.
  const double coefficients[5] = {
    1.0 / 23232.0,
    7601.0 / 13628160.0,
    143.0 / 69120.0,
    517231.0 / 106536960.0,
    106640677.0 / 11737571328.0};
  std::vector<float> q(number_of_charges);
  CHECK(
    gpuMemcpy(q.data(), charge.data(), sizeof(float) * number_of_charges, gpuMemcpyDeviceToHost));
  double sum_of_squared_charges = 0.0;
  for (const float q_i : q) {
    sum_of_squared_charges += double(q_i) * q_i;
  }
  const double alpha = para_.alpha;
  double squared_error = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / box.get_area(d);
    const double h_alpha = box.get_cell_vector_length(d) / para_.K[d] * alpha;
    double sum = 0.0;
    for (int m = 0; m < 5; ++m) {
      sum += coefficients[m] * std::pow(h_alpha, 2 * m);
    }
    const double error =
      K_C_SP * sum_of_squared_charges * std::pow(h_alpha, 5) *
      std::sqrt(alpha * thickness * std::sqrt(2.0 * PI) * sum / number_of_charges) /
      (thickness * thickness);
    squared_error += error * error;
  }
  printf("PPPM force error estimate: %.3e eV/A.\n", std::sqrt(squared_error / 3.0));
}

void PPPM::find_force(
  const int N,
  const Box& box,
  const GPU_Vector<float>& charge,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<float>& D_real,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& potential_per_atom)
{
  update_parameters(N, box);
  if (!plan_initialized_ || mesh_.size() != static_cast<size_t>(para_.K0K1K2))
    allocate_memory();
  report_mesh_once(N, box, charge);

  find_k_and_G_opt<<<(para_.K0K1K2 - 1) / 64 + 1, 64>>>(
    para_, kx_.data(), ky_.data(), kz_.data(), G_.data());
  GPU_CHECK_KERNEL

  set_mesh_to_zero<<<(para_.K0K1K2 - 1) / 64 + 1, 64>>>(para_, mesh_.data());
  GPU_CHECK_KERNEL

  find_mesh<<<(N - 1) / 64 + 1, 64>>>(
    N,
    para_,
    box,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    mesh_.data());
  GPU_CHECK_KERNEL

  if (gpufftExecC2C(plan_, mesh_.data(), mesh_.data(), GPUFFT_FORWARD) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Forward failed" << std::endl;
    exit(1);
  }

  ik_times_mesh_times_G<<<(para_.K0K1K2 - 1) / 64 + 1, 64>>>(
    para_,
    kx_.data(),
    ky_.data(),
    kz_.data(),
    G_.data(),
    mesh_.data(),
    mesh_x_.data(),
    mesh_y_.data(),
    mesh_z_.data());
  GPU_CHECK_KERNEL

  find_mesh_G<<<(para_.K0K1K2 - 1) / 64 + 1, 64>>>(para_, G_.data(), mesh_.data(), mesh_G_.data());
  GPU_CHECK_KERNEL

  if (need_peratom_virial_) {
    find_mesh_virial<<<(para_.K0K1K2 - 1) / 64 + 1, 64>>>(
      para_,
      kx_.data(),
      ky_.data(),
      kz_.data(),
      G_.data(),
      mesh_.data(),
      mesh_virial_.data() + para_.K0K1K2 * 0,
      mesh_virial_.data() + para_.K0K1K2 * 1,
      mesh_virial_.data() + para_.K0K1K2 * 2,
      mesh_virial_.data() + para_.K0K1K2 * 3,
      mesh_virial_.data() + para_.K0K1K2 * 4,
      mesh_virial_.data() + para_.K0K1K2 * 5);
    GPU_CHECK_KERNEL
  }

  if (gpufftExecC2C(plan_, mesh_G_.data(), mesh_G_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (gpufftExecC2C(plan_, mesh_x_.data(), mesh_x_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (gpufftExecC2C(plan_, mesh_y_.data(), mesh_y_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (gpufftExecC2C(plan_, mesh_z_.data(), mesh_z_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (need_peratom_virial_) {
    if (
      gpufftExecC2C(plan_virial_, mesh_virial_.data(), mesh_virial_.data(), GPUFFT_INVERSE) !=
      GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
      exit(1);
    }

    // get force, virial, and potential in single kernel
    find_force_virial_potential_from_field<<<(N - 1) / 64 + 1, 64>>>(
      N,
      para_,
      box,
      charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      mesh_G_.data(),
      mesh_x_.data(),
      mesh_y_.data(),
      mesh_z_.data(),
      mesh_virial_.data() + para_.K0K1K2 * 0,
      mesh_virial_.data() + para_.K0K1K2 * 1,
      mesh_virial_.data() + para_.K0K1K2 * 2,
      mesh_virial_.data() + para_.K0K1K2 * 3,
      mesh_virial_.data() + para_.K0K1K2 * 4,
      mesh_virial_.data() + para_.K0K1K2 * 5,
      D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data());
    GPU_CHECK_KERNEL
  } else {
    // get force only
    find_force_from_field<<<(N - 1) / 64 + 1, 64>>>(
      N,
      para_,
      box,
      charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      mesh_G_.data(),
      mesh_x_.data(),
      mesh_y_.data(),
      mesh_z_.data(),
      D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2);
    GPU_CHECK_KERNEL

    // then get average potential and virial
    find_potential_and_virial<<<7, 1024>>>(
      N,
      para_,
      mesh_.data(),
      kx_.data(),
      ky_.data(),
      kz_.data(),
      G_.data(),
      virial_per_atom.data(),
      potential_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

namespace
{
constexpr int threads = 128;

int plane_owner(int center, int size, int partitions)
{
  return ((static_cast<long long>(center) + 1) * partitions - 1) / size;
}

struct Position {
  float s[3];
};

struct Halo {
  int left, right;
  int size() const { return left + right; }
};

struct Mesh {
  int k[3];
};

__global__ void prepare_positions(
  int owned,
  size_t stride,
  const double* position,
  const float* charge,
  Box box,
  Mesh mesh,
  Position* scaled,
  double* total)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = threadIdx.x;
  float q = 0.0f;
  if (i < owned) {
    const double x = position[i];
    const double y = position[i + stride];
    const double z = position[i + 2 * stride];
    for (int d = 0; d < 3; ++d) {
      const double* h = box.cpu_h + 9 + 3 * d;
      double f = h[0] * x + h[1] * y + h[2] * z;
      if (f < 0.0 || f >= 1.0)
        f -= floor(f);
      if (!isfinite(f))
        gpuTrap();
      scaled[i].s[d] = static_cast<float>(f * mesh.k[d]);
    }
    q = charge[i];
    if (!isfinite(q))
      gpuTrap();
  }
  if (total) {
    __shared__ double sum[threads];
    sum[t] = q;
    __syncthreads();
    for (int offset = threads / 2; offset; offset /= 2) {
      if (t < offset)
        sum[t] += sum[t + offset];
      __syncthreads();
    }
    if (t == 0)
      atomicAdd(total, sum[0]);
  }
}

__device__ int wrap_index(int i, int n)
{
  if (n == 1)
    return 0;
  return i < 0 ? i + n : (i >= n ? i - n : i);
}

struct Stencil {
  int x[5], y[5], z;
  float wx[5], wy[5], wz[5];

  __device__ Stencil(const float* s, int axis, int nx, int ny, int nz, int begin)
  {
    const float sx = s[(axis + 1) % 3];
    const float sy = s[(axis + 2) % 3];
    const float sz = s[axis];
    const int ix = static_cast<int>(sx + 0.5f);
    const int iy = static_cast<int>(sy + 0.5f);
    const int iz = static_cast<int>(sz + 0.5f);
    pppm_weights(sx - ix, sy - iy, sz - iz, wx, wy, wz);
    for (int i = 0; i < 5; ++i) {
      x[i] = wrap_index((ix == nx ? 0 : ix) + i - 2, nx);
      y[i] = wrap_index((iy == ny ? 0 : iy) + i - 2, ny);
    }
    z = wrap_index(iz - begin, nz);
  }

  __device__ int layer(int k, int nz, int count, Halo halo, bool& local) const
  {
    const int index = wrap_index(z + k - 2, nz);
    local = index < count;
    if (local)
      return index;
    if (index >= nz - halo.left)
      return index - (nz - halo.left);
    if (index >= count + halo.right)
      gpuTrap();
    return halo.left + index - count;
  }
};

__global__ void clear_charge_grid(size_t n, gpufftComplex* grid, size_t extra, float* halo)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    grid[i] = {0.0f, 0.0f};
  if (i < extra)
    halo[i] = 0.0f;
}

__global__ void deposit_charge(
  int n,
  const Position* scaled,
  float* charge,
  const double* total,
  int num_atoms,
  Halo layers,
  int axis,
  int nx,
  int ny,
  int nz,
  FFTLayout::Slab slab,
  gpufftComplex* grid,
  float* halo)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float q = charge[i];
  if (total) {
    q -= static_cast<float>(*total / num_atoms);
    charge[i] = q;
  }
  const Stencil stencil(scaled[i].s, axis, nx, ny, nz, slab.begin);
  const size_t plane = static_cast<size_t>(nx) * ny;
  for (int k = 0; k < 5; ++k) {
    bool local;
    const size_t base = stencil.layer(k, nz, slab.count, layers, local) * plane;
    for (int j = 0; j < 5; ++j) {
      const size_t row = base + static_cast<size_t>(stencil.y[j]) * nx;
      for (int m = 0; m < 5; ++m) {
        const size_t index = row + stencil.x[m];
        const float weight = stencil.wx[m] * stencil.wy[j] * stencil.wz[k];
        float* dest = local ? &grid[index].x : halo + index;
        atomicAdd(dest, q * weight);
      }
    }
  }
}

__global__ void add_plane(size_t size, const float* values, gpufftComplex* grid)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size)
    grid[i].x += values[i];
}

__global__ void pack_planes(
  size_t size, size_t plane, size_t stride, int fields, const gpufftComplex* grid, float* buffer)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    const size_t offset = i + (i / plane) * (fields - 1) * plane;
    for (int f = 0; f < fields; ++f)
      buffer[offset + f * plane] = grid[f * stride + i].x;
  }
}

template <int fields>
__global__ void interpolate_fields(
  int n,
  const Position* scaled,
  Halo layers,
  int axis,
  int nx,
  int ny,
  int nz,
  FFTLayout::Slab slab,
  const gpufftComplex* grid,
  const float* halo,
  float* result)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const Stencil stencil(scaled[i].s, axis, nx, ny, nz, slab.begin);
  const size_t plane = static_cast<size_t>(nx) * ny;
  float values[fields] = {};
  for (int k = 0; k < 5; ++k) {
    bool local;
    const int layer = stencil.layer(k, nz, slab.count, layers, local);
    const size_t base = layer * plane * (local ? 1 : fields);
    for (int j = 0; j < 5; ++j) {
      const size_t row = base + static_cast<size_t>(stencil.y[j]) * nx;
      for (int m = 0; m < 5; ++m) {
        const size_t index = row + stencil.x[m];
        const float weight = stencil.wx[m] * stencil.wy[j] * stencil.wz[k];
#pragma unroll
        for (int f = 0; f < fields; ++f) {
          const float value = local ? grid[f * slab.elements + index].x : halo[f * plane + index];
          values[f] += weight * value;
        }
      }
    }
  }
  for (int f = 0; f < fields; ++f)
    result[static_cast<size_t>(i) * fields + f] = values[f];
}

Halo required_halo(const Partition::Step& step, const FFTLayout& layout, int p)
{
  if (!step.layout(p).num_owned())
    return {};
  const auto slab = layout.input(p);
  const int nz = layout.extent(2);
  double lo, hi;
  step.fractional_bounds(p, layout.axis(2), lo, hi);
  const double eps = 2.0 * std::numeric_limits<float>::epsilon();
  const int first = static_cast<int>(std::floor((std::max(-1.0, lo) - eps) * nz + 0.5)) - 2;
  const int end = static_cast<int>(std::floor((std::min(2.0, hi) + eps) * nz + 0.5)) + 3;
  const int remote = nz - slab.count;
  const int left = std::min(remote, std::max(0, slab.begin - first));
  const int right = std::min(remote - left, std::max(0, end - slab.begin - slab.count));
  return {left, right};
}

template <typename T>
void reserve(GPU_Vector<T>& buffer, size_t size)
{
  if (size > buffer.size())
    buffer.resize(size + size / 10);
}
} // namespace

static __global__ void reduce_fields(int devices, int count, const double* partial, double* sum)
{
  const int i = threadIdx.x;
  if (i < count) {
    double s = sum[i];
    for (int p = 0; p < devices; p++)
      s += partial[p * count + i];
    sum[i] = s;
  }
}

class PPPMReduction
{
  struct Channel {
    int device = -1;
    gpuStream_t stream = 0;
    gpuEvent_t ready = nullptr, sent = nullptr;
    void select() const { CHECK(gpuSetDevice(device)); }

    void copy(const Channel& dest, void* target, const void* source, size_t bytes) const
    {
      if (device == dest.device)
        CHECK(gpuMemcpyAsync(target, source, bytes, gpuMemcpyDeviceToDevice, stream));
      else
        CHECK(gpuMemcpyPeerAsync(target, dest.device, source, device, bytes, stream));
    }
  };
  Channel channels_[Partition::max_partitions];
  GPU_Vector<double> partial_;

public:
  ~PPPMReduction()
  {
    int current;
    CHECK(gpuGetDevice(&current));
    for (auto& c : channels_)
      if (c.ready) {
        c.select();
        CHECK(gpuEventDestroy(c.ready));
        CHECK(gpuEventDestroy(c.sent));
      }
    CHECK(gpuSetDevice(current));
  }

  template <typename Grid>
  void sum(int parts, const Grid& grid, double* const* field, int count)
  {
    if (parts < 1 || parts > Partition::max_partitions)
      PRINT_INPUT_ERROR("Invalid partition reduction group size.");
    if (parts == 1)
      return;
    if (count < 1 || count > 8)
      PRINT_INPUT_ERROR("Invalid partition reduction size.");
    for (int p = 0; p < parts; ++p) {
      auto& c = channels_[p];
      const int device = grid.device(p);
      if (c.device >= 0 && c.device != device)
        PRINT_INPUT_ERROR("Partition device changed.");
      c.device = device;
      c.stream = grid.stream(p);
      c.select();
      if (!c.ready) {
        CHECK(gpuEventCreateWithFlags(&c.ready, gpuEventDisableTiming));
        CHECK(gpuEventCreateWithFlags(&c.sent, gpuEventDisableTiming));
      }
    }
    auto& r = channels_[0];
    r.select();
    if (partial_.device_id() != r.device || partial_.size() < size_t(parts) * 8)
      partial_.resize(parts * 8);
    double* result = field[0];
    for (int p = 1; p < parts; ++p) {
      auto& c = channels_[p];
      c.select();
      c.copy(r, partial_.data() + (p - 1) * count, field[p], sizeof(double) * count);
      CHECK(gpuEventRecord(c.sent, c.stream));
    }
    r.select();
    for (int p = 1; p < parts; ++p)
      CHECK(gpuStreamWaitEvent(r.stream, channels_[p].sent, 0));
    reduce_fields<<<1, 32, 0, r.stream>>>(parts - 1, count, partial_.data(), result);
    GPU_CHECK_KERNEL
    for (int p = 1; p < parts; ++p)
      r.copy(channels_[p], field[p], result, sizeof(double) * count);
    CHECK(gpuEventRecord(r.ready, r.stream));
    for (int p = 1; p < parts; ++p) {
      auto& c = channels_[p];
      c.select();
      CHECK(gpuStreamWaitEvent(c.stream, r.ready, 0));
    }
  }
};

struct PPPMMesh::Workspace {
  int device;
  gpuEvent_t copied;
  Halo layers{};
  int owned = 0;
  float* charge = nullptr;
  GPU_Vector<Position> scaled;
  GPU_Vector<double> total;
  GPU_Vector<float> halo, inbox;
};

PPPMMesh::PPPMMesh() = default;
PPPMMesh::~PPPMMesh() { clear(); }

void PPPMMesh::clear()
{
  if (work_.empty())
    return;
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (auto& w : work_) {
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventDestroy(w.copied));
  }
  work_.clear();
  reduction_.reset();
  layout_.reset();
  faces_.clear();
  CHECK(gpuSetDevice(previous));
}

void PPPMMesh::assign(
  Partition::Step& step,
  const FFTLayout& layout,
  const Box& box,
  int fields,
  const Partition::Field& charge,
  bool neutralize)
{
  const int count = step.num_partitions();
  if (
    pending_ || count != layout.partitions() || layout.batch() != 1 ||
    (fields != 4 && fields != 10))
    PRINT_INPUT_ERROR("Invalid PPPM mesh layout, field count or unfinished exchange.");
  if (static_cast<int>(work_.size()) != count || work_.back().device != step.device(count - 1)) {
    clear();
    work_.resize(count);
    for (int p = 0; p < count; ++p) {
      auto& w = work_[p];
      w.device = step.device(p);
      CHECK(gpuSetDevice(w.device));
      CHECK(gpuEventCreateWithFlags(&w.copied, gpuEventDisableTiming));
    }
  }
  prepare_faces(step, layout, fields);
  fields_ = fields;
  deposited_ = false;
  neutralize_ = neutralize;
  Mesh mesh{};
  for (int d = 0; d < 3; ++d)
    mesh.k[layout.axis(d)] = layout.extent(d);
  double* totals[Partition::max_partitions]{};
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    w.owned = step.layout(p).num_owned();
    w.charge = nullptr;
    CHECK(gpuSetDevice(w.device));
    const auto stream = step.stream(p);
    if (neutralize) {
      reserve(w.total, 1);
      w.total.fill_async(0.0, stream);
      totals[p] = w.total.data();
    }
    if (!w.owned)
      continue;
    const auto part = step.local(p);
    auto& q = charge(p);
    if (q.size() < static_cast<size_t>(w.owned) || q.device_id() != w.device)
      PRINT_INPUT_ERROR("Invalid PPPM owned charge buffer.");
    w.charge = q.data();
    reserve(w.scaled, w.owned);
    prepare_positions<<<(w.owned - 1) / threads + 1, threads, 0, stream>>>(
      w.owned,
      part.atoms.type.size(),
      part.atoms.position.data(),
      w.charge,
      box,
      mesh,
      w.scaled.data(),
      totals[p]);
    GPU_CHECK_KERNEL
  }
  if (neutralize) {
    if (!reduction_)
      reduction_ = std::make_unique<PPPMReduction>();
    reduction_->sum(count, step, totals, 1);
  }
  pending_ = &step;
  CHECK(gpuSetDevice(0));
}

void PPPMMesh::prepare_faces(const Partition::Step& step, const FFTLayout& layout, int fields)
{
  bool changed = !layout_ || !(*layout_ == layout) || fields_ != fields;
  for (int p = 0; p < layout.partitions(); ++p) {
    const Halo h = required_halo(step, layout, p);
    auto& previous = work_[p].layers;
    if (previous.left != h.left || previous.right != h.right)
      changed = true;
    previous = h;
  }
  if (!changed)
    return;
  layout_.reset(new FFTLayout(layout));
  faces_.clear();
  const int nz = layout.extent(2);
  const size_t plane = static_cast<size_t>(layout.extent(0)) * layout.extent(1);
  int inbox[Partition::max_partitions]{};
  int send[Partition::max_partitions]{};
  for (int p = 0; p < layout.partitions(); ++p) {
    const auto slab = layout.input(p);
    const auto h = work_[p].layers;
    for (int slot = 0; slot < h.size();) {
      const bool left = slot < h.left;
      const int remaining = (left ? h.left : h.size()) - slot;
      const int global = (slab.begin + (left ? 0 : slab.count) + slot - h.left + nz) % nz;
      const int owner = plane_owner(global, nz, layout.partitions());
      const auto target = layout.input(owner);
      const int first = global - target.begin;
      const int count = std::min(remaining, target.count - first);
      faces_.push_back({p, slot, owner, first, count, inbox[owner]});
      inbox[owner] += count;
      send[owner] = std::max(send[owner], count);
      slot += count;
    }
  }
  for (int p = 0; p < layout.partitions(); ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    reserve(w.halo, w.layers.size() * plane * fields);
    reserve(w.inbox, std::max(inbox[p], send[p] * fields) * plane);
  }
}

void PPPMMesh::deposit(Partition::Step& step, DistributedFFT& fft)
{
  if (pending_ != &step || deposited_ || layout_->batch() != 1)
    PRINT_INPUT_ERROR("PPPM deposition requires a fresh single-field assignment.");
  const auto& layout = *layout_;
  fft.prepare(layout, step.is_emulated());
  const int nx = layout.extent(0), ny = layout.extent(1), nz = layout.extent(2);
  const size_t plane = static_cast<size_t>(nx) * ny;
  for (int p = 0; p < layout.partitions(); ++p) {
    const auto slab = layout.input(p);
    auto& w = work_[p];
    const size_t extra = w.layers.size() * plane;
    if (!slab.count && !extra)
      continue;
    CHECK(gpuSetDevice(w.device));
    const auto stream = step.stream(p);
    CHECK(gpuEventRecord(w.copied, fft.stream(p)));
    CHECK(gpuStreamWaitEvent(stream, w.copied, 0));
    CHECK(gpuEventRecord(w.copied, stream));
    const size_t size = std::max(slab.elements, extra);
    clear_charge_grid<<<(size - 1) / threads + 1, threads, 0, stream>>>(
      slab.elements, fft.grid(p), extra, w.halo.data());
    GPU_CHECK_KERNEL
    const int n = w.owned;
    if (n) {
      deposit_charge<<<(n - 1) / threads + 1, threads, 0, stream>>>(
        n,
        w.scaled.data(),
        w.charge,
        neutralize_ ? w.total.data() : nullptr,
        step.num_atoms(),
        w.layers,
        layout.axis(2),
        nx,
        ny,
        nz,
        slab,
        fft.grid(p),
        w.halo.data());
      GPU_CHECK_KERNEL
    }
  }

  exchange_faces(step, fft, false);
  for (int p = 0; p < layout.partitions(); ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    CHECK(gpuEventRecord(work_[p].copied, step.stream(p)));
    CHECK(gpuStreamWaitEvent(fft.stream(p), work_[p].copied, 0));
  }
  deposited_ = true;
  CHECK(gpuSetDevice(0));
}

void PPPMMesh::exchange_faces(Partition::Step& step, DistributedFFT& fft, bool reverse)
{
  const auto& layout = *layout_;
  const size_t plane = static_cast<size_t>(layout.extent(0)) * layout.extent(1);
  const size_t length = reverse ? fields_ * plane : plane;
  if (faces_.empty())
    return;
  for (const auto& face : faces_) {
    auto& owner = work_[face.owner];
    auto& source = work_[face.source];
    const int from = reverse ? face.owner : face.source;
    const int to = reverse ? face.source : face.owner;
    const int src = step.device(from);
    const int dst = step.device(to);
    CHECK(gpuSetDevice(src));
    const auto stream = step.stream(from);
    float* boundary = source.halo.data() + face.slot * length;
    float* buffer = owner.inbox.data();
    if (reverse) {
      const size_t size = face.count * plane;
      pack_planes<<<(size - 1) / threads + 1, threads, 0, stream>>>(
        size,
        plane,
        layout.input(from).elements,
        fields_,
        fft.grid(from) + face.plane * plane,
        buffer);
      GPU_CHECK_KERNEL
    } else {
      CHECK(gpuStreamWaitEvent(stream, owner.copied, 0));
      buffer += face.inbox * plane;
    }
    const float* send = reverse ? buffer : boundary;
    float* receive = reverse ? boundary : buffer;
    const size_t bytes = face.count * length * sizeof(float);
    if (src == dst)
      CHECK(gpuMemcpyAsync(receive, send, bytes, gpuMemcpyDeviceToDevice, stream));
    else
      CHECK(gpuMemcpyPeerAsync(receive, dst, send, src, bytes, stream));
  }
  for (int p = 0; p < layout.partitions(); ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    CHECK(gpuEventRecord(work_[p].copied, step.stream(p)));
  }
  for (const auto& face : faces_) {
    const int from = reverse ? face.owner : face.source;
    const int to = reverse ? face.source : face.owner;
    CHECK(gpuSetDevice(step.device(to)));
    const auto stream = step.stream(to);
    CHECK(gpuStreamWaitEvent(stream, work_[from].copied, 0));
    if (!reverse) {
      const size_t size = face.count * plane;
      add_plane<<<(size - 1) / threads + 1, threads, 0, stream>>>(
        size, work_[to].inbox.data() + face.inbox * plane, fft.grid(to) + face.plane * plane);
      GPU_CHECK_KERNEL
    }
  }
}

void PPPMMesh::interpolate(
  Partition::Step& step, DistributedFFT& fft, const Partition::Field& field)
{
  if (pending_ != &step || !deposited_ || (fields_ != 4 && fields_ != 10))
    PRINT_INPUT_ERROR("PPPM interpolation requires deposition and four or ten fields.");
  const auto& layout = *layout_;
  int mesh[3];
  for (int d = 0; d < 3; ++d)
    mesh[layout.axis(d)] = layout.extent(d);
  const int count = layout.partitions();
  const int axis = layout.axis(2);
  if (!fft.matches(FFTLayout(mesh, axis, count, fields_), step.is_emulated()))
    PRINT_INPUT_ERROR("PPPM inverse FFT layout does not match the assigned mesh.");
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    CHECK(gpuEventRecord(work_[p].copied, fft.stream(p)));
    CHECK(gpuStreamWaitEvent(step.stream(p), work_[p].copied, 0));
  }
  exchange_faces(step, fft, true);
  const int nx = layout.extent(0), ny = layout.extent(1), nz = layout.extent(2);
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    auto& w = work_[p];
    const auto stream = step.stream(p);
    const int n = w.owned;
    if (n) {
      auto& output = field(p);
      if (output.device_id() != w.device || output.size() < static_cast<size_t>(n) * fields_)
        PRINT_INPUT_ERROR("Invalid PPPM interpolation buffer.");
      const int blocks = (n - 1) / threads + 1;
      if (fields_ == 4)
        interpolate_fields<4><<<blocks, threads, 0, stream>>>(
          n,
          w.scaled.data(),
          w.layers,
          axis,
          nx,
          ny,
          nz,
          layout.input(p),
          fft.grid(p),
          w.halo.data(),
          output.data());
      else
        interpolate_fields<10><<<blocks, threads, 0, stream>>>(
          n,
          w.scaled.data(),
          w.layers,
          axis,
          nx,
          ny,
          nz,
          layout.input(p),
          fft.grid(p),
          w.halo.data(),
          output.data());
      GPU_CHECK_KERNEL
    }
    CHECK(gpuEventRecord(w.copied, stream));
    CHECK(gpuStreamWaitEvent(fft.stream(p), w.copied, 0));
  }
  pending_ = nullptr;
  CHECK(gpuSetDevice(0));
}

namespace
{
constexpr int components = 7;

__device__ void reduce_block(const double* sums, double* output)
{
  __shared__ double buffer[components][threads];
  const int t = threadIdx.x;
#pragma unroll
  for (int d = 0; d < components; ++d)
    buffer[d][t] = sums[d];
  for (int offset = threads / 2; offset; offset /= 2) {
    __syncthreads();
    if (t < offset) {
#pragma unroll
      for (int d = 0; d < components; ++d)
        buffer[d][t] += buffer[d][t + offset];
    }
  }
  if (t == 0) {
    for (int d = 0; d < components; ++d)
      output[d * gridDim.x + blockIdx.x] = buffer[d][0];
  }
}

__global__ void finish_sums(int blocks, const double* partial, double* output)
{
  double sums[components] = {};
  for (int i = threadIdx.x; i < blocks; i += threads) {
    for (int d = 0; d < components; ++d)
      sums[d] += partial[d * blocks + i];
  }
  reduce_block(sums, output);
}

__device__ inline PPPMMode
slab_mode(const PPPM::Para& para, int i, int axis, int na, int nc, int begin, DispersionMode* mode)
{
  const int c = i % nc;
  const int a = (i / nc) % na;
  const int b = begin + i / (nc * na);
  return axis == 0 ? pppm_mode(para, c, a, b, mode)
                   : (axis == 1 ? pppm_mode(para, b, c, a, mode) : pppm_mode(para, a, b, c, mode));
}

__global__ void cache_dispersion(
  PPPM::Para para, int axis, int na, int nc, int begin, int count, DispersionMode* modes)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    DispersionMode m;
    slab_mode(para, i, axis, na, nc, begin, &m);
    modes[i] = m;
  }
}

bool same_mesh(const PPPM::Para& a, const PPPM::Para& b)
{
  if (a.alpha != b.alpha || a.alpha_factor != b.alpha_factor || a.two_pi_over_V != b.two_pi_over_V)
    return false;
  for (int d = 0; d < 3; ++d)
    if (a.K[d] != b.K[d] || !std::equal(a.b[d], a.b[d] + 3, b.b[d]))
      return false;
  return true;
}

template <int fields>
__global__ void solve(
  PPPM::Para para,
  int axis,
  int na,
  int nc,
  int begin,
  int count,
  const DispersionMode* modes,
  const gpufftComplex* charge,
  gpufftComplex* output,
  double* partial)
{
  double sums[components] = {};
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    PPPMMode m;
    float h;
    if (modes) {
      const auto v = modes[i];
      m = {v.kx, v.ky, v.kz, 0.0f, v.G};
      h = v.H;
    } else {
      m = slab_mode(para, i, axis, na, nc, begin, nullptr);
      if (m.ksq == 0.0f) {
        for (int f = 0; f < fields; ++f)
          output[f * count + i] = {0.0f, 0.0f};
        continue;
      }
      h = 2.0f * para.alpha_factor + 2.0f / m.ksq;
    }
    const auto s = charge[i];
    const gpufftComplex phi = {m.G * s.x, m.G * s.y};
    output[i] = phi;
    output[count + i] = {s.y * m.kx * m.G, -s.x * m.kx * m.G};
    output[2 * count + i] = {s.y * m.ky * m.G, -s.x * m.ky * m.G};
    output[3 * count + i] = {s.y * m.kz * m.G, -s.x * m.kz * m.G};

    const float diagonal = modes ? m.G : 1.0f;
    const float tensor[6] = {
      diagonal - h * m.kx * m.kx,
      diagonal - h * m.ky * m.ky,
      diagonal - h * m.kz * m.kz,
      -h * m.kx * m.ky,
      -h * m.ky * m.kz,
      -h * m.kz * m.kx};
    if (fields == 4) {
      const float power = s.x * s.x + s.y * s.y;
      const float energy = m.G * power;
      sums[0] += energy;
#pragma unroll
      for (int d = 0; d < 6; ++d)
        sums[1 + d] += (modes ? power : energy) * tensor[d];
    } else {
      const auto source = modes ? s : phi;
#pragma unroll
      for (int d = 0; d < 6; ++d)
        output[(4 + d) * count + i] = {tensor[d] * source.x, tensor[d] * source.y};
    }
  }
  if (fields == 4)
    reduce_block(sums, partial);
}
} // namespace

struct PPPMSpectrum::Workspace {
  int device;
  gpuEvent_t ready, done;
  GPU_Vector<DispersionMode> modes;
  GPU_Vector<double> partial, result;
};

PPPMSpectrum::PPPMSpectrum() = default;
PPPMSpectrum::~PPPMSpectrum() { clear(); }

void PPPMSpectrum::clear()
{
  if (work_.empty())
    return;
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (auto& w : work_) {
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventSynchronize(w.done));
    CHECK(gpuEventDestroy(w.ready));
    CHECK(gpuEventDestroy(w.done));
  }
  reduction_.reset();
  work_.clear();
  cached_axis_ = -1;
  CHECK(gpuSetDevice(previous));
}

void PPPMSpectrum::compute(
  const PPPM::Para& para,
  const FFTLayout& field_layout,
  bool emulate,
  DistributedFFT& charge,
  DistributedFFT& fields,
  PPPMChannel channel)
{
  const int axis = field_layout.axis(2);
  const int count = field_layout.partitions();
  const int batch = field_layout.batch();
  if (
    &charge == &fields || (batch != 4 && batch != 10) ||
    !(field_layout == FFTLayout(para.K, axis, count, batch)) ||
    !charge.matches(FFTLayout(para.K, axis, count, 1), emulate))
    PRINT_INPUT_ERROR("Incompatible PPPM charge or field spectrum layout.");
  fields.prepare(field_layout, emulate);
  int previous;
  CHECK(gpuGetDevice(&previous));
  if (static_cast<int>(work_.size()) != count || work_.back().device != charge.device(count - 1)) {
    clear();
    work_.resize(count);
    for (int p = 0; p < count; ++p) {
      auto& w = work_[p];
      w.device = charge.device(p);
      CHECK(gpuSetDevice(w.device));
      CHECK(gpuEventCreateWithFlags(&w.ready, gpuEventDisableTiming));
      CHECK(gpuEventCreateWithFlags(&w.done, gpuEventDisableTiming));
    }
  }

  const bool dispersion = channel == PPPMChannel::Dispersion;
  const bool refresh = dispersion && (cached_axis_ != axis || !same_mesh(para, cached_));
  if (refresh) {
    cached_ = para;
    cached_axis_ = axis;
  }
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    const auto stream = fields.stream(p);
    const auto slab = field_layout.output(p);
    const int n = static_cast<int>(slab.elements / batch);
    const int blocks = std::min(1024, (n + threads - 1) / threads);
    const int na = field_layout.extent(0);
    const int nc = field_layout.extent(2);
    CHECK(gpuEventRecord(w.ready, charge.stream(p)));
    CHECK(gpuStreamWaitEvent(stream, w.ready, 0));
    if (refresh && blocks) {
      if (w.modes.size() < static_cast<size_t>(n))
        w.modes.resize(n);
      cache_dispersion<<<blocks, threads, 0, stream>>>(
        para, axis, na, nc, slab.begin, n, w.modes.data());
      GPU_CHECK_KERNEL
    }
    const auto* modes = dispersion ? w.modes.data() : nullptr;
    if (batch == 4) {
      if (!w.result.size())
        w.result.resize(components);
      const size_t size = static_cast<size_t>(blocks) * components;
      if (w.partial.size() < size)
        w.partial.resize(size);
      if (blocks) {
        solve<4><<<blocks, threads, 0, stream>>>(
          para,
          axis,
          na,
          nc,
          slab.begin,
          n,
          modes,
          charge.spectrum(p),
          fields.spectrum(p),
          w.partial.data());
        GPU_CHECK_KERNEL
      }
      finish_sums<<<1, threads, 0, stream>>>(blocks, w.partial.data(), w.result.data());
      GPU_CHECK_KERNEL
    } else if (blocks) {
      solve<10><<<blocks, threads, 0, stream>>>(
        para, axis, na, nc, slab.begin, n, modes, charge.spectrum(p), fields.spectrum(p), nullptr);
      GPU_CHECK_KERNEL
    }
  }
  if (batch == 4) {
    if (!reduction_)
      reduction_ = std::make_unique<PPPMReduction>();
    double* results[Partition::max_partitions];
    for (int p = 0; p < count; ++p)
      results[p] = work_[p].result.data();
    reduction_->sum(count, fields, results, components);
  }
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventRecord(w.done, fields.stream(p)));
    CHECK(gpuStreamWaitEvent(charge.stream(p), w.done, 0));
  }
  CHECK(gpuSetDevice(previous));
}

const double* PPPMSpectrum::totals(int p) const { return work_[p].result.data(); }

namespace
{
__global__ void add_reciprocal(
  int owned,
  size_t stride,
  int fields,
  const float* values,
  const float* charge,
  float prefactor,
  float self,
  const double* totals,
  float scale,
  float* derivative,
  double* potential,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned)
    return;

  const float* v = values + static_cast<size_t>(i) * fields;
  const float q = prefactor * charge[i];
  derivative[i] = 2.0f * prefactor * v[0];
  for (int d = 0; d < 3; ++d)
    force[i + d * stride] += 2.0f * q * v[1 + d];

  potential[i] += fields == 4 ? totals[0] * scale : q * v[0];
  if (self != 0.0f) {
    potential[i] += double(self) * q * q / 12.0;
    derivative[i] += self * q / 6.0f;
  }
  const int index[6] = {0, 1, 2, 3, 5, 4};
#pragma unroll
  for (int d = 0; d < 6; ++d) {
    const double value = fields == 4 ? totals[1 + d] * scale : q * v[4 + d];
    virial[i + index[d] * stride] += value;
    if (d >= 3)
      virial[i + (index[d] + 3) * stride] += value;
  }
}
} // namespace

void PPPMPartition::find_force(
  Partition::Step& step,
  const Box& box,
  int axis,
  const PPPM::Para& para,
  int fields,
  const Partition::Field& charge,
  const Partition::Field& derivative,
  bool neutralize,
  PPPMChannel channel)
{
  if (fields != 4 && fields != 10)
    PRINT_INPUT_ERROR("Partitioned PPPM requires four or ten fields.");
  const int count = step.num_partitions();
  interpolated_.resize(count);
  Partition::Field interpolated;
  for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
    const auto part = step.local(p);
    auto& q = charge(p);
    auto& d = derivative(p);
    if (
      d.device_id() != step.device(p) || d.size() < static_cast<size_t>(part.layout.num_owned()) ||
      d.data() == q.data())
      PRINT_INPUT_ERROR("Invalid PPPM owned charge derivative buffer.");
    auto& values = interpolated_[p];
    const size_t required = static_cast<size_t>(part.layout.num_owned()) * fields;
    if (values.device_id() != step.device(p) || values.size() < required) {
      const size_t current = values.device_id() == step.device(p) ? values.size() : 0;
      values.resize(
        Partition::grow_capacity(current, required, part.atoms.potential.size() * fields));
    }
    interpolated.bind(p, values);
  }

  const bool dispersion = channel == PPPMChannel::Dispersion;
  const FFTLayout grid(para.K, axis, count, 1);
  const FFTLayout batch(para.K, axis, count, fields);
  mesh_.assign(step, grid, box, fields, charge, !dispersion && neutralize);
  mesh_.deposit(step, charge_fft_);
  charge_fft_.forward();
  spectrum_.compute(para, batch, step.is_emulated(), charge_fft_, field_fft_, channel);
  field_fft_.inverse();
  mesh_.interpolate(step, field_fft_, interpolated);

  const float scale = dispersion ? 1.0f / step.num_atoms() : para.potential_factor;
  const float a2 = para.alpha * para.alpha;
  for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
    const auto part = step.local(p);
    const int owned = part.layout.num_owned();
    const auto& atoms = part.atoms;
    add_reciprocal<<<(owned - 1) / 128 + 1, 128, 0, part.stream>>>(
      owned,
      atoms.potential.size(),
      fields,
      interpolated_[p].data(),
      charge(p).data(),
      dispersion ? 1.0f : K_C_SP,
      dispersion ? a2 * a2 * a2 : 0.0f,
      fields == 4 ? spectrum_.totals(p) : nullptr,
      scale,
      derivative(p).data(),
      atoms.potential.data(),
      atoms.force.data(),
      atoms.virial.data());
    GPU_CHECK_KERNEL
  }
}
