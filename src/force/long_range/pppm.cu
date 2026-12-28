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
Reference for the PPPM force error estimate:
  M. Deserno and C. Holm, J. Chem. Phys. 109, 7694 (1998), Eq. (38) and Table II.

Major contributors:
  Zheyong Fan: Initial implementation.
  Yingqin Lin: Corrected zero-wavevector handling in the virial mesh.
  Paul Erhart: Electrostatic force-error estimates.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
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

template <bool has_charge, bool has_vdw>
__global__ void find_k_and_G_opt(
  PPPM::Para para, float* kx, float* ky, float* kz, float* G_charge, float* G_vdw, float* H_vdw)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= para.K0K1K2)
    return;
  const int z = n / para.K0K1;
  const int y = (n - z * para.K0K1) / para.K[0];
  DispersionMode dispersion;
  const auto mode =
    pppm_mode(para, n % para.K[0], y, z, has_vdw ? &dispersion : nullptr, has_charge);
  kx[n] = mode.kx;
  ky[n] = mode.ky;
  kz[n] = mode.kz;
  if (has_charge)
    G_charge[n] = mode.G;
  if (has_vdw) {
    G_vdw[n] = dispersion.G;
    H_vdw[n] = dispersion.H;
  }
}

template <bool has_charge, bool has_vdw>
__global__ void set_mesh_to_zero(int size, gpufftComplex* charge, gpufftComplex* vdw)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < size) {
    if (has_charge)
      charge[n] = {0.0f, 0.0f};
    if (has_vdw)
      vdw[n] = {0.0f, 0.0f};
  }
}

template <bool has_charge, bool has_vdw>
__global__ void find_mesh(
  const int N,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const float* g_sqrt_c6,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  gpufftComplex* g_mesh_charge,
  gpufftComplex* g_mesh_vdw,
  Neighbor_Error* error)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = has_charge ? g_charge[n] : 0.0f;
    const float sqrt_c6 = has_vdw ? g_sqrt_c6[n] : 0.0f;
    int ix, iy, iz;
    float Wx[5], Wy[5], Wz[5];
    if (!pppm_stencil(para, box, x, y, z, ix, iy, iz, Wx, Wy, Wz)) {
      error->record(Neighbor_Error::Mesh, n, 0, 0);
      return;
    }
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          if (has_charge) {
            atomicAdd(&g_mesh_charge[neighbor012].x, q * W);
          }
          if (has_vdw)
            atomicAdd(&g_mesh_vdw[neighbor012].x, sqrt_c6 * W);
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

template <bool charge_only>
__global__ void find_mesh_virial(
  PPPM::Para para,
  const float* kx,
  const float* ky,
  const float* kz,
  PPPM::Channel channel,
  gpufftComplex* virial)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= para.K0K1K2)
    return;
  const float x = kx[n];
  const float y = ky[n];
  const float z = kz[n];
  const float ksq = x * x + y * y + z * z;
  if (charge_only && ksq == 0.0f) {
    for (int d = 0; d < 6; ++d)
      virial[n + d * para.K0K1K2] = {0.0f, 0.0f};
    return;
  }
  const float G = channel.G[n];
  gpufftComplex S = channel.mesh[n];
  float B[6];
  if (charge_only) {
    const float A = 2.0f * para.alpha_factor + 2.0f / ksq;
    pppm_virial_components(1.0f, A, x, y, z, B);
    S = {G * S.x, G * S.y};
  } else {
    const float H = channel.vdw_H ? channel.vdw_H[n] : pppm_charge_H(para.alpha_factor, G, ksq);
    pppm_virial_components(G, H, x, y, z, B);
  }
  for (int d = 0; d < 6; ++d)
    virial[n + d * para.K0K1K2] = {B[d] * S.x, B[d] * S.y};
}

struct Mesh_Fields {
  const gpufftComplex* data[10];
};

template <bool per_atom>
__global__ void interpolate_mesh(
  int N,
  PPPM::Para para,
  Box box,
  float prefactor,
  const float* source,
  const double* position,
  size_t stride,
  Mesh_Fields fields,
  float* derivative,
  double* force,
  double* virial,
  double* potential)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N)
    return;
  int ix, iy, iz;
  float Wx[5], Wy[5], Wz[5];
  const double x = position[n];
  const double y = position[n + stride];
  const double z = position[n + 2 * stride];
  if (!pppm_stencil(para, box, x, y, z, ix, iy, iz, Wx, Wy, Wz)) {
    derivative[n] = 0.0f;
    return;
  }
  constexpr int count = per_atom ? 10 : 4;
  float values[count] = {};
  for (int n0 = -2; n0 <= 2; ++n0) {
    const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);
    for (int n1 = -2; n1 <= 2; ++n1) {
      const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);
      for (int n2 = -2; n2 <= 2; ++n2) {
        const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);
        const int node = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
        const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
        for (int d = 0; d < count; ++d)
          values[d] += W * fields.data[d][node].x;
      }
    }
  }
  pppm_add_fields<per_atom>(
    n, N, prefactor, source[n], values, derivative, force, virial, potential);
}

template <bool charge_only>
__global__ void find_potential_and_virial(
  int N,
  PPPM::Para para,
  PPPM::Channel channel,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  float potential_factor,
  double* virial,
  double* potential)
{
  const int tid = threadIdx.x;
  const int component = blockIdx.x;
  __shared__ float s_data[1024];
  float data = 0.0f;
  for (int n = tid; n < para.K0K1K2; n += blockDim.x) {
    const gpufftComplex S = channel.mesh[n];
    const float SS = S.x * S.x + S.y * S.y;
    const float G = channel.G[n];
    const float GSS = G * SS;
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    const float ksq = kx * kx + ky * ky + kz * kz;
    if (charge_only) {
      if (ksq == 0.0f)
        continue;
      const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
      switch (component) {
        case 0:
          data += GSS * (1.0f - alpha_k_factor * kx * kx);
          break;
        case 1:
          data += GSS * (1.0f - alpha_k_factor * ky * ky);
          break;
        case 2:
          data += GSS * (1.0f - alpha_k_factor * kz * kz);
          break;
        case 3:
          data -= GSS * (alpha_k_factor * kx * ky);
          break;
        case 4:
          data -= GSS * (alpha_k_factor * ky * kz);
          break;
        case 5:
          data -= GSS * (alpha_k_factor * kz * kx);
          break;
        case 6:
          data += GSS;
          break;
      }
    } else {
      const float H = channel.vdw_H ? channel.vdw_H[n] : pppm_charge_H(para.alpha_factor, G, ksq);
      const float HSS = H * SS;
      switch (component) {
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
    if (tid < offset)
      s_data[tid] += s_data[tid + offset];
    __syncthreads();
  }
  const float value = s_data[0] * potential_factor;
  for (int n = tid; n < N; n += blockDim.x) {
    if (component == 6)
      potential[n] += value;
    else
      pppm_add_virial(n, N, component, value, virial);
  }
}

}

PPPM::Workspace::~Workspace() { destroy_plans(); }

void PPPM::Workspace::destroy_plans()
{
  if (!plan_initialized_)
    return;
  gpu_detail::Device_Guard guard(kx_.device_id());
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
  const double* h = domain.box.cpu_h;
  box_changed_ = !plan_initialized_ || !std::equal(h, h + 18, kernel_box_);
  if (!box_changed_)
    return false;
  std::copy(h, h + 18, kernel_box_);
  if (!para.update_mesh(domain.box, spacing))
    return false;
  if (plan_initialized_ && stream_)
    CHECK(gpuStreamSynchronize(stream_));
  destroy_plans();
  stream_ = domain.stream;
  const int count = para.K0K1K2;
  kx_.resize(count);
  ky_.resize(count);
  kz_.resize(count);
  mesh_G_.resize(count);
  mesh_x_.resize(count);
  mesh_y_.resize(count);
  mesh_z_.resize(count);
  if (
    gpufftPlan3d(&plan_, para.K[2], para.K[1], para.K[0], GPUFFT_C2C) != GPUFFT_SUCCESS ||
    (stream_ && gpufftSetStream(plan_, stream_) != GPUFFT_SUCCESS))
    PRINT_INPUT_ERROR("Failed to prepare a PPPM FFT plan.");
  plan_initialized_ = true;

  if (peratom_virial) {
    mesh_virial_.resize(count * 6);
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

void PPPM::Workspace::compute(
  const Para& para, const Force_Domain& domain, Channel charge, Channel vdw)
{
  if (!vdw.mesh) {
    assign_mesh<true, false>(para, domain, charge, vdw);
    solve_channel<true>(para, domain, charge);
    return;
  }
  if (charge.mesh) {
    assign_mesh<true, true>(para, domain, charge, vdw);
    solve_channel<false>(para, domain, charge);
  } else {
    assign_mesh<false, true>(para, domain, charge, vdw);
  }
  solve_channel<false>(para, domain, vdw);
}

template <bool has_charge, bool has_vdw>
void PPPM::Workspace::assign_mesh(
  const Para& para, const Force_Domain& domain, Channel charge, Channel vdw)
{
  const int blocks = (para.K0K1K2 - 1) / 64 + 1;
  if (box_changed_) {
    find_k_and_G_opt<has_charge, has_vdw><<<blocks, 64, 0, domain.stream>>>(
      para, kx_.data(), ky_.data(), kz_.data(), charge.G, vdw.G, vdw.vdw_H);
    GPU_CHECK_KERNEL
  }
  set_mesh_to_zero<has_charge, has_vdw>
    <<<blocks, 64, 0, domain.stream>>>(para.K0K1K2, charge.mesh, vdw.mesh);
  GPU_CHECK_KERNEL
  find_mesh<has_charge, has_vdw><<<(domain.num_owned - 1) / 64 + 1, 64, 0, domain.stream>>>(
    domain.num_owned,
    para,
    domain.box,
    charge.source,
    vdw.source,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    charge.mesh,
    vdw.mesh,
    neighbor_error_buffer(domain));
  GPU_CHECK_KERNEL
}

template <bool charge_only>
void PPPM::Workspace::solve_channel(const Para& para, const Force_Domain& domain, Channel channel)
{
  forward(para, channel);
  if (plan_virial_initialized_) {
    find_mesh_virial<charge_only><<<(para.K0K1K2 - 1) / 64 + 1, 64, 0, stream_>>>(
      para, kx_.data(), ky_.data(), kz_.data(), channel, mesh_virial_.data());
    GPU_CHECK_KERNEL
  }
  inverse();
  if (plan_virial_initialized_) {
    interpolate<true>(para, domain, channel);
  } else {
    interpolate<false>(para, domain, channel);
    const int N = domain.num_owned;
    const float prefactor = channel.vdw_H ? 1.0f : K_C_SP;
    find_potential_and_virial<charge_only><<<7, 1024, 0, stream_>>>(
      N,
      para,
      channel,
      kx_.data(),
      ky_.data(),
      kz_.data(),
      prefactor / N,
      domain.virial,
      domain.potential);
    GPU_CHECK_KERNEL
  }
}

template <bool per_atom>
void PPPM::Workspace::interpolate(const Para& para, const Force_Domain& domain, Channel channel)
{
  const int N = domain.num_owned;
  Mesh_Fields fields = {{mesh_G_.data(), mesh_x_.data(), mesh_y_.data(), mesh_z_.data()}};
  if (per_atom) {
    for (int d = 0; d < 6; ++d)
      fields.data[d + 4] = mesh_virial_.data() + d * para.K0K1K2;
  }
  interpolate_mesh<per_atom><<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
    N,
    para,
    domain.box,
    channel.vdw_H ? 1.0f : K_C_SP,
    channel.source,
    domain.position,
    domain.position_stride,
    fields,
    channel.derivative,
    domain.force,
    domain.virial,
    domain.potential);
  GPU_CHECK_KERNEL
}

void PPPM::Workspace::forward(const Para& para, Channel channel)
{
  if (gpufftExecC2C(plan_, channel.mesh, channel.mesh, GPUFFT_FORWARD) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("PPPM forward FFT failed.");
  const int blocks = (para.K0K1K2 - 1) / 64 + 1;
  ik_times_mesh_times_G<<<blocks, 64, 0, stream_>>>(
    para,
    kx_.data(),
    ky_.data(),
    kz_.data(),
    channel.G,
    channel.mesh,
    mesh_x_.data(),
    mesh_y_.data(),
    mesh_z_.data());
  GPU_CHECK_KERNEL
  find_mesh_G<<<blocks, 64, 0, stream_>>>(para, channel.G, channel.mesh, mesh_G_.data());
  GPU_CHECK_KERNEL
}

void PPPM::Workspace::inverse()
{
  if (
    gpufftExecC2C(plan_, mesh_G_.data(), mesh_G_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    gpufftExecC2C(plan_, mesh_x_.data(), mesh_x_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    gpufftExecC2C(plan_, mesh_y_.data(), mesh_y_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    gpufftExecC2C(plan_, mesh_z_.data(), mesh_z_.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS ||
    (plan_virial_initialized_ &&
     gpufftExecC2C(plan_virial_, mesh_virial_.data(), mesh_virial_.data(), GPUFFT_INVERSE) !=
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
  check_gpu_errors();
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
  if (first_mesh && verbose_) {
    para_.print_mesh(box, mesh_spacing_, "PPPM");
    para_.print_force_error(N, box, charge, "PPPM", domain.stream);
  }

  const Channel channel{charge.data(), D_real.data(), G_.data(), mesh_.data()};
  work_.compute(para_, domain, channel, {});
}
