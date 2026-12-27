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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "pppm_kernels.cuh"
#include "pppm_vdw.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{

void __global__ find_mesh_virial(
  const PPPM_VDW::Para para,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const float* g_G_vdw_virial,
  const bool is_vdw,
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
    const float G = g_G[n];
    float H = 0.0f;
    if (is_vdw) {
      H = g_G_vdw_virial[n];
    } else if (ksq != 0.0f) {
      H = G * (2.0f * para.alpha_factor + 2.0f / ksq);
    }
    const gpufftComplex S = g_S[n];
    float B = G - H * kx * kx;
    g_mesh_virial_xx[n] = {B * S.x, B * S.y};
    B = G - H * ky * ky;
    g_mesh_virial_yy[n] = {B * S.x, B * S.y};
    B = G - H * kz * kz;
    g_mesh_virial_zz[n] = {B * S.x, B * S.y};
    B = -H * kx * ky;
    g_mesh_virial_xy[n] = {B * S.x, B * S.y};
    B = -H * ky * kz;
    g_mesh_virial_yz[n] = {B * S.x, B * S.y};
    B = -H * kz * kx;
    g_mesh_virial_zx[n] = {B * S.x, B * S.y};
  }
}

void __global__ find_potential_and_virial(
  const int N,
  const PPPM_VDW::Para para,
  const gpufftComplex* g_S,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const float* g_G_vdw_virial,
  const bool is_vdw,
  const float potential_factor,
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
      const float SS = S.x * S.x + S.y * S.y;
      const float GSS = g_G[n] * SS;
      const float kx = g_kx[n];
      const float ky = g_ky[n];
      const float kz = g_kz[n];
      const float ksq = kx * kx + ky * ky + kz * kz;
      float H = 0.0f;
      if (is_vdw) {
        H = g_G_vdw_virial[n];
      } else if (ksq != 0.0f) {
        H = g_G[n] * (2.0f * para.alpha_factor + 2.0f / ksq);
      }
      const float HSS = H * SS;
      switch (blockIdx.x) {
        case 0:
          data += GSS - HSS * kx * kx;
          break;
        case 1:
          data += GSS - HSS * ky * ky;
          break;
        case 2:
          data += GSS - HSS * kz * kz;
          break;
        case 3:
          data -= HSS * kx * ky;
          break;
        case 4:
          data -= HSS * ky * kz;
          break;
        case 5:
          data -= HSS * kz * kx;
          break;
        case 6:
          data += GSS;
          break;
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
      switch (blockIdx.x) {
        case 0:
          g_virial[n + 0 * N] += s_data[0] * potential_factor;
          break;
        case 1:
          g_virial[n + 1 * N] += s_data[0] * potential_factor;
          break;
        case 2:
          g_virial[n + 2 * N] += s_data[0] * potential_factor;
          break;
        case 3:
          g_virial[n + 3 * N] += s_data[0] * potential_factor;
          g_virial[n + 6 * N] += s_data[0] * potential_factor;
          break;
        case 4:
          g_virial[n + 5 * N] += s_data[0] * potential_factor;
          g_virial[n + 8 * N] += s_data[0] * potential_factor;
          break;
        case 5:
          g_virial[n + 4 * N] += s_data[0] * potential_factor;
          g_virial[n + 7 * N] += s_data[0] * potential_factor;
          break;
        case 6:
          g_pe[n] += s_data[0] * potential_factor;
          break;
      }
    }
  }
}

__global__ void find_vdw_self_energy(
  const int N, const float alpha, const float* g_sqrt_c6, float* g_D_sqrt_c6, double* g_pe)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const float alpha_squared = alpha * alpha;
    const float alpha_sixth = alpha_squared * alpha_squared * alpha_squared;
    const float sqrt_c6 = g_sqrt_c6[n];
    g_pe[n] += double(alpha_sixth) * sqrt_c6 * sqrt_c6 / 12.0;
    g_D_sqrt_c6[n] += alpha_sixth * sqrt_c6 / 6.0f;
  }
}

}

void PPPM_VDW::initialize(
  const float alpha_input,
  const bool has_charge_input,
  const bool need_peratom_virial_input,
  const double mesh_spacing_input)
{
  work_.destroy_plans();
  para_ = {};
  para_.has_charge = has_charge_input;
  mesh_spacing_ = mesh_spacing_input;
  need_peratom_virial_ = need_peratom_virial_input;
  para_.alpha = alpha_input;
  para_.alpha_factor = 0.25f / (para_.alpha * para_.alpha);
}

void PPPM_VDW::find_force(
  const Force_Domain& domain,
  const GPU_Vector<float>& charge,
  const GPU_Vector<float>& sqrt_c6,
  GPU_Vector<float>& D_real,
  GPU_Vector<float>& D_sqrt_c6)
{
  const int N = domain.num_owned;
  if (!N)
    return;
  const auto& box = domain.box;
  const bool first_mesh = para_.K0K1K2 == 0;
  if (work_.prepare(para_, domain, mesh_spacing_, need_peratom_virial_)) {
    if (para_.has_charge) {
      G_charge_.resize(para_.K0K1K2);
      mesh_charge_.resize(para_.K0K1K2);
    }
    G_vdw_.resize(para_.K0K1K2);
    G_vdw_virial_.resize(para_.K0K1K2);
    mesh_vdw_.resize(para_.K0K1K2);
  }
  if (first_mesh) {
    para_.print_mesh(box, mesh_spacing_, para_.has_charge ? "PPPM charge-vdW" : "PPPM vdW");
    if (para_.has_charge) {
      para_.print_force_error(N, box, charge, "PPPM charge", domain.stream);
    }
  }

  PPPM::Channel electrostatic{};
  if (para_.has_charge)
    electrostatic = {charge.data(), D_real.data(), G_charge_.data(), mesh_charge_.data()};
  const PPPM::Channel dispersion{
    sqrt_c6.data(), D_sqrt_c6.data(), G_vdw_.data(), mesh_vdw_.data(), G_vdw_virial_.data()};
  work_.assign(para_, domain, electrostatic, dispersion);

  if (para_.has_charge)
    find_force_channel(domain, electrostatic);
  find_force_channel(domain, dispersion);

  find_vdw_self_energy<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
    N, para_.alpha, sqrt_c6.data(), D_sqrt_c6.data(), domain.potential);
  GPU_CHECK_KERNEL
}

void PPPM_VDW::find_force_channel(const Force_Domain& domain, PPPM::Channel channel)
{
  const int N = domain.num_owned;
  const bool is_vdw = channel.H != nullptr;
  GPU_Vector<gpufftComplex>& mesh = is_vdw ? mesh_vdw_ : mesh_charge_;
  const GPU_Vector<float>& G = is_vdw ? G_vdw_ : G_charge_;
  const float* G_virial = is_vdw ? G_vdw_virial_.data() : nullptr;
  const float prefactor = is_vdw ? 1.0f : K_C_SP;

  work_.forward(para_, G, mesh);
  if (need_peratom_virial_) {
    find_mesh_virial<<<(para_.K0K1K2 - 1) / 64 + 1, 64, 0, domain.stream>>>(
      para_,
      work_.kx.data(),
      work_.ky.data(),
      work_.kz.data(),
      G.data(),
      G_virial,
      is_vdw,
      mesh.data(),
      work_.mesh_virial.data() + para_.K0K1K2 * 0,
      work_.mesh_virial.data() + para_.K0K1K2 * 1,
      work_.mesh_virial.data() + para_.K0K1K2 * 2,
      work_.mesh_virial.data() + para_.K0K1K2 * 3,
      work_.mesh_virial.data() + para_.K0K1K2 * 4,
      work_.mesh_virial.data() + para_.K0K1K2 * 5);
    GPU_CHECK_KERNEL
  }

  work_.inverse();
  work_.interpolate_fields(para_, domain, channel);
  if (!need_peratom_virial_) {
    find_potential_and_virial<<<7, 1024, 0, domain.stream>>>(
      N,
      para_,
      mesh.data(),
      work_.kx.data(),
      work_.ky.data(),
      work_.kz.data(),
      G.data(),
      G_virial,
      is_vdw,
      prefactor / N,
      domain.virial,
      domain.potential);
    GPU_CHECK_KERNEL
  }
}
