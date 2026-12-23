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
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_stream.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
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
    float Wx[5], Wy[5], Wz[5];
    pppm_weights(sx - ix, sy - iy, sz - iz, Wx, Wy, Wz);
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
    float Wx[5], Wy[5], Wz[5];
    pppm_weights(sx - ix, sy - iy, sz - iz, Wx, Wy, Wz);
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
    float Wx[5], Wy[5], Wz[5];
    pppm_weights(sx - ix, sy - iy, sz - iz, Wx, Wy, Wz);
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

PPPM::Workspace::~Workspace() { destroy_plans(); }

void PPPM::Workspace::destroy_plans()
{
  if (!plan_initialized_)
    return;
  gpu_detail::Device_Guard guard(kx.device_id());
  if (
    gpufftDestroy(plan_) != GPUFFT_SUCCESS ||
    (plan_virial_initialized_ && gpufftDestroy(plan_virial_) != GPUFFT_SUCCESS))
    PRINT_INPUT_ERROR("Failed to release PPPM FFT plans.");
  plan_initialized_ = false;
  plan_virial_initialized_ = false;
}

bool PPPM::Workspace::prepare(
  Para& para, const Force_Domain& domain, double spacing, bool peratom_virial)
{
  if (plan_initialized_ && stream_ != domain.stream)
    PRINT_INPUT_ERROR("Each PPPM stream requires its own workspace.");
  if (!para.update_mesh(domain.box, spacing))
    return false;
  if (plan_initialized_ && stream_)
    CHECK(gpuStreamSynchronize(stream_));
  destroy_plans();
  stream_ = domain.stream;
  kernels_initialized_ = false;
  const int count = para.K0K1K2;
  kx.resize(count);
  ky.resize(count);
  kz.resize(count);
  mesh_G.resize(count);
  mesh_x.resize(count);
  mesh_y.resize(count);
  mesh_z.resize(count);
  if (
    gpufftPlan3d(&plan_, para.K[2], para.K[1], para.K[0], GPUFFT_C2C) != GPUFFT_SUCCESS ||
    (stream_ && gpufftSetStream(plan_, stream_) != GPUFFT_SUCCESS))
    PRINT_INPUT_ERROR("Failed to prepare a PPPM FFT plan.");
  plan_initialized_ = true;

  if (peratom_virial) {
    mesh_virial.resize(count * 6);
    int n[3] = {para.K[2], para.K[1], para.K[0]};
    if (
      gpufftPlanMany(&plan_virial_, 3, n, nullptr, 1, count, nullptr, 1, count, GPUFFT_C2C, 6) !=
        GPUFFT_SUCCESS ||
      (stream_ && gpufftSetStream(plan_virial_, stream_) != GPUFFT_SUCCESS))
      PRINT_INPUT_ERROR("Failed to prepare the PPPM virial FFT plan.");
    plan_virial_initialized_ = true;
  }
  return true;
}

bool PPPM::Workspace::update_kernels(const Box& box)
{
  if (kernels_initialized_ && std::equal(box.cpu_h, box.cpu_h + 18, kernel_box_))
    return false;
  std::copy(box.cpu_h, box.cpu_h + 18, kernel_box_);
  kernels_initialized_ = true;
  return true;
}

void PPPM::Workspace::forward(
  const Para& para, const GPU_Vector<float>& G, GPU_Vector<gpufftComplex>& mesh)
{
  if (gpufftExecC2C(plan_, mesh.data(), mesh.data(), GPUFFT_FORWARD) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("PPPM forward FFT failed.");
  const int blocks = (para.K0K1K2 - 1) / 64 + 1;
  ik_times_mesh_times_G<<<blocks, 64, 0, stream_>>>(
    para,
    kx.data(),
    ky.data(),
    kz.data(),
    G.data(),
    mesh.data(),
    mesh_x.data(),
    mesh_y.data(),
    mesh_z.data());
  GPU_CHECK_KERNEL
  find_mesh_G<<<blocks, 64, 0, stream_>>>(para, G.data(), mesh.data(), mesh_G.data());
  GPU_CHECK_KERNEL
}

void PPPM::Workspace::inverse()
{
  if (
    gpufftExecC2C(plan_, mesh_G.data(), mesh_G.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    gpufftExecC2C(plan_, mesh_x.data(), mesh_x.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    gpufftExecC2C(plan_, mesh_y.data(), mesh_y.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    gpufftExecC2C(plan_, mesh_z.data(), mesh_z.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    (plan_virial_initialized_ &&
     gpufftExecC2C(plan_virial_, mesh_virial.data(), mesh_virial.data(), GPUFFT_INVERSE) !=
       GPUFFT_SUCCESS))
    PRINT_INPUT_ERROR("PPPM inverse FFT failed.");
}

void PPPM::initialize(float alpha, bool need_peratom_virial, double mesh_spacing, bool verbose)
{
  work_.destroy_plans();
  para_ = {};
  mesh_spacing_ = mesh_spacing;
  need_peratom_virial_ = need_peratom_virial;
  verbose_ = verbose;
  para_.alpha = alpha;
  para_.alpha_factor = 0.25f / (para_.alpha * para_.alpha);
}

bool PPPM::Para::update_mesh(const Box& box, double mesh_spacing)
{
  const float two_pi = 6.2831853f;
  const double volume = box.get_volume();
  two_pi_over_V = two_pi / volume;
  for (int d = 0; d < 3; ++d) {
    // The reciprocal vectors inside the cutoff sphere reach |m_d| = k_max |a_d| / (2 pi) along
    // b_d, so the number of mesh points follows the length of cell vector d.
    const double required = box.get_cell_vector_length(d) / mesh_spacing;
    if (required > K[d]) {
      K[d] = get_best_K(required);
    }
    K_half[d] = K[d] / 2;
    two_pi_over_K[d] = two_pi / K[d];
  }
  const double number_of_points = double(K[0]) * K[1] * K[2];
  if (number_of_points > max_mesh_points) {
    PRINT_INPUT_ERROR("PPPM mesh is too large; increase spacing or reduce the box size.");
  }
  const bool resized = number_of_points != K0K1K2;
  K0K1 = K[0] * K[1];
  K0K1K2 = static_cast<int>(number_of_points);
  for (int d = 0; d < 3; ++d) {
    b[0][d] = two_pi * (float)box.cpu_h[9 + d];
    b[1][d] = two_pi * (float)box.cpu_h[12 + d];
    b[2][d] = two_pi * (float)box.cpu_h[15 + d];
  }
  return resized;
}

void PPPM::Para::print_mesh(const Box& box, double mesh_spacing, const char* label) const
{
  printf(
    "%s mesh: %d x %d x %d (target spacing %.17g A; actual spacing %.17g %.17g %.17g A).\n",
    label,
    K[0],
    K[1],
    K[2],
    mesh_spacing,
    box.get_cell_vector_length(0) / K[0],
    box.get_cell_vector_length(1) / K[1],
    box.get_cell_vector_length(2) / K[2]);
}

void PPPM::Para::print_force_error(
  int number_of_charges,
  const Box& box,
  const GPU_Vector<float>& charge,
  const char* label,
  gpuStream_t stream) const
{
  std::vector<float> q(number_of_charges);
  const size_t bytes = sizeof(float) * number_of_charges;
  if (stream) {
    CHECK(gpuMemcpyAsync(q.data(), charge.data(), bytes, gpuMemcpyDeviceToHost, stream));
    CHECK(gpuStreamSynchronize(stream));
  } else {
    CHECK(gpuMemcpy(q.data(), charge.data(), bytes, gpuMemcpyDeviceToHost));
  }
  double sum_of_squared_charges = 0.0;
  for (const float q_i : q) {
    sum_of_squared_charges += double(q_i) * q_i;
  }
  print_force_error(number_of_charges, box, sum_of_squared_charges, label);
}

void PPPM::Para::print_force_error(
  int number_of_charges, const Box& box, double sum_of_squared_charges, const char* label) const
{
  const double volume = box.get_volume();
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
  double squared_error = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / box.get_area(d);
    const double h_alpha = box.get_cell_vector_length(d) / K[d] * alpha;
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
  printf("%s force error estimate: %.3e eV/A.\n", label, std::sqrt(squared_error / 3.0));
}

void PPPM::find_force(
  const Force_Domain& domain, const GPU_Vector<float>& charge, GPU_Vector<float>& D_real)
{
  const int N = domain.num_owned;
  if (!N)
    return;
  const auto& box = domain.box;
  const bool first_mesh = para_.K0K1K2 == 0;
  if (work_.prepare(para_, domain, mesh_spacing_, need_peratom_virial_)) {
    G_.resize(para_.K0K1K2);
    mesh_.resize(para_.K0K1K2);
  }
  para_.potential_factor = K_C_SP / N;
  if (first_mesh && verbose_) {
    para_.print_mesh(box, mesh_spacing_, "PPPM");
    para_.print_force_error(N, box, charge, "PPPM", domain.stream);
  }

  if (work_.update_kernels(box)) {
    find_k_and_G_opt<<<(para_.K0K1K2 - 1) / 64 + 1, 64, 0, domain.stream>>>(
      para_, work_.kx.data(), work_.ky.data(), work_.kz.data(), G_.data());
    GPU_CHECK_KERNEL
  }

  set_mesh_to_zero<<<(para_.K0K1K2 - 1) / 64 + 1, 64, 0, domain.stream>>>(para_, mesh_.data());
  GPU_CHECK_KERNEL

  find_mesh<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
    N,
    para_,
    box,
    charge.data(),
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    mesh_.data());
  GPU_CHECK_KERNEL

  work_.forward(para_, G_, mesh_);
  if (need_peratom_virial_) {
    find_mesh_virial<<<(para_.K0K1K2 - 1) / 64 + 1, 64, 0, domain.stream>>>(
      para_,
      work_.kx.data(),
      work_.ky.data(),
      work_.kz.data(),
      G_.data(),
      mesh_.data(),
      work_.mesh_virial.data() + para_.K0K1K2 * 0,
      work_.mesh_virial.data() + para_.K0K1K2 * 1,
      work_.mesh_virial.data() + para_.K0K1K2 * 2,
      work_.mesh_virial.data() + para_.K0K1K2 * 3,
      work_.mesh_virial.data() + para_.K0K1K2 * 4,
      work_.mesh_virial.data() + para_.K0K1K2 * 5);
    GPU_CHECK_KERNEL
  }

  work_.inverse();
  if (need_peratom_virial_) {
    // get force, virial, and potential in single kernel
    find_force_virial_potential_from_field<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
      N,
      para_,
      box,
      charge.data(),
      domain.position,
      domain.position + domain.position_stride,
      domain.position + domain.position_stride * 2,
      work_.mesh_G.data(),
      work_.mesh_x.data(),
      work_.mesh_y.data(),
      work_.mesh_z.data(),
      work_.mesh_virial.data() + para_.K0K1K2 * 0,
      work_.mesh_virial.data() + para_.K0K1K2 * 1,
      work_.mesh_virial.data() + para_.K0K1K2 * 2,
      work_.mesh_virial.data() + para_.K0K1K2 * 3,
      work_.mesh_virial.data() + para_.K0K1K2 * 4,
      work_.mesh_virial.data() + para_.K0K1K2 * 5,
      D_real.data(),
      domain.force,
      domain.force + N,
      domain.force + N * 2,
      domain.virial,
      domain.potential);
    GPU_CHECK_KERNEL
  } else {
    // get force only
    find_force_from_field<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
      N,
      para_,
      box,
      charge.data(),
      domain.position,
      domain.position + domain.position_stride,
      domain.position + domain.position_stride * 2,
      work_.mesh_G.data(),
      work_.mesh_x.data(),
      work_.mesh_y.data(),
      work_.mesh_z.data(),
      D_real.data(),
      domain.force,
      domain.force + N,
      domain.force + N * 2);
    GPU_CHECK_KERNEL

    // then get average potential and virial
    find_potential_and_virial<<<7, 1024, 0, domain.stream>>>(
      N,
      para_,
      mesh_.data(),
      work_.kx.data(),
      work_.ky.data(),
      work_.kz.data(),
      G_.data(),
      domain.virial,
      domain.potential);
    GPU_CHECK_KERNEL
  }
}
