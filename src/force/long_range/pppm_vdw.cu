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

void __global__ find_k_and_G_opt(
  const PPPM_VDW::Para para,
  float* g_kx,
  float* g_ky,
  float* g_kz,
  float* g_G_charge,
  float* g_G_vdw,
  float* g_G_vdw_virial)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const int z = n / para.K0K1;
    const int y = (n - z * para.K0K1) / para.K[0];
    DispersionMode dispersion;
    const auto mode = pppm_mode(para, n % para.K[0], y, z, &dispersion, para.has_charge);
    g_kx[n] = mode.kx;
    g_ky[n] = mode.ky;
    g_kz[n] = mode.kz;
    if (para.has_charge) {
      g_G_charge[n] = mode.G;
    }
    g_G_vdw[n] = dispersion.G;
    g_G_vdw_virial[n] = dispersion.H;
  }
}

void __global__
set_mesh_to_zero(const PPPM_VDW::Para para, gpufftComplex* g_mesh_charge, gpufftComplex* g_mesh_vdw)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    if (para.has_charge) {
      g_mesh_charge[n] = {0.0f, 0.0f};
    }
    g_mesh_vdw[n] = {0.0f, 0.0f};
  }
}

__global__ void find_mesh(
  const int N,
  const PPPM_VDW::Para para,
  const Box box,
  const float* g_charge,
  const float* g_sqrt_c6,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  gpufftComplex* g_mesh_charge,
  gpufftComplex* g_mesh_vdw)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = para.has_charge ? g_charge[n] : 0.0f;
    const float sqrt_c6 = g_sqrt_c6[n];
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
          if (para.has_charge) {
            atomicAdd(&g_mesh_charge[neighbor012].x, q * W);
          }
          atomicAdd(&g_mesh_vdw[neighbor012].x, sqrt_c6 * W);
        }
      }
    }
  }
}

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
    // Write every mode, including k=0, because the work arrays are reused after IFFT.
    // Dispersion has a nonzero diagonal virial at k=0; charge has G=H=0 there.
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

__global__ void find_force_from_field(
  const int N,
  const PPPM_VDW::Para para,
  const Box box,
  const float prefactor,
  const float* g_source,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  float* g_D,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float source_factor = prefactor * g_source[n] * 2.0f;
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    float Wx[5], Wy[5], Wz[5];
    pppm_weights(sx - ix, sy - iy, sz - iz, Wx, Wy, Wz);
    float D = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0); // can be 0, ..., K[0]-1
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1); // can be 0, ..., K[1]-1
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2); // can be 0, ..., K[2]-1
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D += W * g_mesh_G[neighbor012].x;
          E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
        }
      }
    }
    g_D[n] = 2.0f * prefactor * D;
    g_fx[n] += source_factor * E[0];
    g_fy[n] += source_factor * E[1];
    g_fz[n] += source_factor * E[2];
  }
}

__global__ void find_force_virial_potential_from_field(
  const int N,
  const PPPM_VDW::Para para,
  const Box box,
  const float prefactor,
  const float* g_source,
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
  float* g_D,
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
    const float source_factor = prefactor * g_source[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    float Wx[5], Wy[5], Wz[5];
    pppm_weights(sx - ix, sy - iy, sz - iz, Wx, Wy, Wz);
    float D = 0.0f;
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
          D += W * g_mesh_G[neighbor012].x;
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
    g_D[n] = 2.0f * prefactor * D;
    g_fx[n] += 2.0f * source_factor * E[0];
    g_fy[n] += 2.0f * source_factor * E[1];
    g_fz[n] += 2.0f * source_factor * E[2];
    // virial order
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n + 0 * N] += source_factor * V[0]; // xx
    g_virial[n + 1 * N] += source_factor * V[1]; // yy
    g_virial[n + 2 * N] += source_factor * V[2]; // zz
    g_virial[n + 3 * N] += source_factor * V[3]; // xy
    g_virial[n + 6 * N] += source_factor * V[3]; // yx
    g_virial[n + 5 * N] += source_factor * V[4]; // yz
    g_virial[n + 8 * N] += source_factor * V[4]; // zy
    g_virial[n + 4 * N] += source_factor * V[5]; // xz
    g_virial[n + 7 * N] += source_factor * V[5]; // zx
    g_pe[n] += source_factor * D;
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
          data += GSS - HSS * kx * kx; // xx
          break;
        case 1:
          data += GSS - HSS * ky * ky; // yy
          break;
        case 2:
          data += GSS - HSS * kz * kz; // zz
          break;
        case 3:
          data -= HSS * kx * ky; // xy
          break;
        case 4:
          data -= HSS * ky * kz; // yz
          break;
        case 5:
          data -= HSS * kz * kx; // zx
          break;
        case 6:
          data += GSS; // potential, including the dispersion k=0 mode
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
      // virial order
      // xx xy xz    0 3 4
      // yx yy yz    6 1 5
      // zx zy zz    7 8 2
      switch (blockIdx.x) {
        case 0:
          g_virial[n + 0 * N] += s_data[0] * potential_factor; // xx
          break;
        case 1:
          g_virial[n + 1 * N] += s_data[0] * potential_factor; // yy
          break;
        case 2:
          g_virial[n + 2 * N] += s_data[0] * potential_factor; // zz
          break;
        case 3:
          g_virial[n + 3 * N] += s_data[0] * potential_factor; // xy
          g_virial[n + 6 * N] += s_data[0] * potential_factor; // yx
          break;
        case 4:
          g_virial[n + 5 * N] += s_data[0] * potential_factor; // yz
          g_virial[n + 8 * N] += s_data[0] * potential_factor; // zy
          break;
        case 5:
          g_virial[n + 4 * N] += s_data[0] * potential_factor; // xz
          g_virial[n + 7 * N] += s_data[0] * potential_factor; // zx
          break;
        case 6:
          g_pe[n] += s_data[0] * potential_factor;
          break;
      }
    }
  }
}

__global__ void
find_vdw_self_energy(const int N, const float alpha, const float* g_sqrt_c6, float* g_D_sqrt_c6, double* g_pe)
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

} // namespace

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

  // The influence functions depend on the box, grid and fixed alpha, not on the sources.
  if (work_.box_changed()) {
    find_k_and_G_opt<<<(para_.K0K1K2 - 1) / 64 + 1, 64, 0, domain.stream>>>(
      para_,
      work_.kx.data(),
      work_.ky.data(),
      work_.kz.data(),
      para_.has_charge ? G_charge_.data() : nullptr,
      G_vdw_.data(),
      G_vdw_virial_.data());
    GPU_CHECK_KERNEL
  }

  set_mesh_to_zero<<<(para_.K0K1K2 - 1) / 64 + 1, 64, 0, domain.stream>>>(
    para_, para_.has_charge ? mesh_charge_.data() : nullptr, mesh_vdw_.data());
  GPU_CHECK_KERNEL

  // Both sources use the same grid indices and five-point interpolation weights.
  find_mesh<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
    N,
    para_,
    box,
    para_.has_charge ? charge.data() : nullptr,
    sqrt_c6.data(),
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    para_.has_charge ? mesh_charge_.data() : nullptr,
    mesh_vdw_.data());
  GPU_CHECK_KERNEL

  if (para_.has_charge)
    find_force_channel(false, domain, charge, D_real);
  find_force_channel(true, domain, sqrt_c6, D_sqrt_c6);

  find_vdw_self_energy<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
    N, para_.alpha, sqrt_c6.data(), D_sqrt_c6.data(), domain.potential);
  GPU_CHECK_KERNEL
}

void PPPM_VDW::find_force_channel(
  bool is_vdw, const Force_Domain& domain, const GPU_Vector<float>& source, GPU_Vector<float>& D)
{
  const int N = domain.num_owned;
  const auto& box = domain.box;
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
  if (need_peratom_virial_) {
    // get force, virial, and potential in single kernel
    find_force_virial_potential_from_field<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
      N,
      para_,
      box,
      prefactor,
      source.data(),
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
      D.data(),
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
      prefactor,
      source.data(),
      domain.position,
      domain.position + domain.position_stride,
      domain.position + domain.position_stride * 2,
      work_.mesh_G.data(),
      work_.mesh_x.data(),
      work_.mesh_y.data(),
      work_.mesh_z.data(),
      D.data(),
      domain.force,
      domain.force + N,
      domain.force + N * 2);
    GPU_CHECK_KERNEL

    // then get average potential and virial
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
