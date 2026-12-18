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
The k-space part of the Ewald summation

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ewald.cuh"
#include "ewald_partition.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

Ewald::Ewald(Channel channel) : channel_(channel) {}

Ewald::~Ewald() = default;

void Ewald::initialize(const float alpha_input)
{
  alpha_ = alpha_input;
  alpha_factor_ = 0.25f / (alpha_ * alpha_);
  num_kpoints_ = 0;
}

struct EwaldKPoints {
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
  float c[3];
  cross_product(a, b, c);
  return sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
}

static void add_dispersion_coefficients(
  EwaldKPoints& table, float ksq, float two_pi_over_det, float alpha, float alpha_factor)
{
  const float sqrt_pi = 1.77245385f;
  if (ksq == 0.0f) {
    // k=0 occurs once, unlike each nonzero +/-k pair.
    table.g.emplace_back(-std::abs(two_pi_over_det) * sqrt_pi * alpha * alpha * alpha / 12.0f);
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

static EwaldKPoints
make_kpoints(const double* box, float alpha, float alpha_factor, Ewald::Channel channel)
{
  const bool dispersion = channel == Ewald::Channel::Dispersion;
  float h[9];
  std::copy(box, box + 9, h);
  float det;
  if (dispersion) {
    det = h[0] * (h[4] * h[8] - h[5] * h[7]) + h[1] * (h[5] * h[6] - h[3] * h[8]) +
          h[2] * (h[3] * h[7] - h[4] * h[6]);
  } else {
    det = box[0] * (box[4] * box[8] - box[5] * box[7]) +
          box[1] * (box[5] * box[6] - box[3] * box[8]) +
          box[2] * (box[3] * box[7] - box[4] * box[6]);
  }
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

  const float volume_k = two_pi * two_pi * two_pi / std::abs(det);
  const int n1_max = alpha * two_pi * get_area(b2, b3) / volume_k;
  const int n2_max = alpha * two_pi * get_area(b3, b1) / volume_k;
  const int n3_max = alpha * two_pi * get_area(b1, b2) / volume_k;
  const float ksq_max = two_pi * two_pi * alpha * alpha;

  EwaldKPoints table;
  for (int n1 = 0; n1 <= n1_max; ++n1) {
    for (int n2 = -n2_max; n2 <= n2_max; ++n2) {
      for (int n3 = -n3_max; n3 <= n3_max; ++n3) {
        if (n1 == 0 && (n2 < 0 || (n2 == 0 && n3 < 0))) {
          continue;
        }
        if (!dispersion && n1 == 0 && n2 == 0 && n3 == 0) {
          continue;
        }
        const float kx = n1 * b1[0] + n2 * b2[0] + n3 * b3[0];
        const float ky = n1 * b1[1] + n2 * b2[1] + n3 * b3[1];
        const float kz = n1 * b1[2] + n2 * b2[2] + n3 * b3[2];
        const float ksq = kx * kx + ky * ky + kz * kz;
        if (ksq < ksq_max) {
          table.x.emplace_back(kx);
          table.y.emplace_back(ky);
          table.z.emplace_back(kz);
          if (dispersion) {
            add_dispersion_coefficients(table, ksq, two_pi_over_det, alpha, alpha_factor);
          } else {
            const float G = std::abs(two_pi_over_det) / ksq * exp(-ksq * alpha_factor);
            table.g.emplace_back(2.0f * G);
          }
        }
      }
    }
  }

  return table;
}

void Ewald::find_k_and_G(const double* box)
{
  const bool dispersion = channel_ == Channel::Dispersion;
  if (dispersion && num_kpoints_ > 0 && std::equal(box, box + 9, kpoint_box_)) {
    return;
  }
  const auto table = make_kpoints(box, alpha_, alpha_factor_, channel_);
  num_kpoints_ = static_cast<int>(table.x.size());
  if (table.x.size() > kx_.size()) {
    kx_.resize(num_kpoints_);
    ky_.resize(num_kpoints_);
    kz_.resize(num_kpoints_);
    G_.resize(num_kpoints_);
    if (dispersion) {
      H_.resize(num_kpoints_);
    }
    S_real_.resize(num_kpoints_);
    S_imag_.resize(num_kpoints_);
  }
  kx_.copy_from_host(table.x.data(), num_kpoints_);
  ky_.copy_from_host(table.y.data(), num_kpoints_);
  kz_.copy_from_host(table.z.data(), num_kpoints_);
  G_.copy_from_host(table.g.data(), num_kpoints_);
  if (dispersion) {
    H_.copy_from_host(table.h.data(), num_kpoints_);
    std::copy(box, box + 9, kpoint_box_);
  }
}

static __global__ void find_structure_factor(
  const int num_kpoints,
  const int N,
  const float* g_source,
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
      const float source = g_source[n];
      float sin_kr = sin(kr);
      float cos_kr = cos(kr);
      S_real += source * cos_kr;
      S_imag -= source * sin_kr;
    }
    g_S_real[nk] = S_real;
    g_S_imag[nk] = S_imag;
  }
}

template <bool split>
static __global__ void find_force_charge_reciprocal_space(
  const int N,
  const int num_kpoints,
  const float alpha_factor,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const float* g_S_real,
  const float* g_S_imag,
  EwaldOutput out,
  double* partial)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const float q = g_charge[n];
    using Sum = typename std::conditional<split, double, float>::type;
    Sum temp_energy_sum = 0;
    float temp_virial_sum[6] = {0.0f};
    float temp_force_sum[3] = {0.0f};
    Sum temp_D_real_sum = 0;
    for (int nk = 0; nk < num_kpoints; ++nk) {
      const float kx = g_kx[nk];
      const float ky = g_ky[nk];
      const float kz = g_kz[nk];
      const float kr = kx * g_x[n] + ky * g_y[n] + kz * g_z[n];
      const float G = g_G[nk];
      const float S_real = g_S_real[nk];
      const float S_imag = g_S_imag[nk];
      float sin_kr = sin(kr);
      float cos_kr = cos(kr);
      const float imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
      const float GSE = G * (S_real * cos_kr - S_imag * sin_kr);
      const float qGSE = q * GSE;
      temp_energy_sum += qGSE;
      const float alpha_k_factor = 2.0f * alpha_factor + 2.0f / (kx * kx + ky * ky + kz * kz);
      temp_virial_sum[0] += qGSE * (1.0f - alpha_k_factor * kx * kx); // xx
      temp_virial_sum[1] += qGSE * (1.0f - alpha_k_factor * ky * ky); // yy
      temp_virial_sum[2] += qGSE * (1.0f - alpha_k_factor * kz * kz); // zz
      temp_virial_sum[3] -= qGSE * (alpha_k_factor * kx * ky);        // xy
      temp_virial_sum[4] -= qGSE * (alpha_k_factor * ky * kz);        // yz
      temp_virial_sum[5] -= qGSE * (alpha_k_factor * kz * kx);        // zx
      temp_D_real_sum += GSE;
      temp_force_sum[0] += kx * imag_term;
      temp_force_sum[1] += ky * imag_term;
      temp_force_sum[2] += kz * imag_term;
    }
    if (split) {
      const size_t stride = N;
      partial[n] = K_C_SP * temp_energy_sum;
      const float factor = 2.0f * K_C_SP * q;
      for (int d = 0; d < 3; ++d)
        partial[n + (1 + d) * stride] = factor * temp_force_sum[d];
      for (int d = 0; d < 6; ++d)
        partial[n + (4 + d) * stride] = K_C_SP * temp_virial_sum[d];
      partial[n + 10 * stride] = 2.0f * K_C_SP * temp_D_real_sum;
      return;
    }
    out.energy[n] += K_C_SP * temp_energy_sum;
    out.virial[n + 0 * N] += K_C_SP * temp_virial_sum[0];
    out.virial[n + 1 * N] += K_C_SP * temp_virial_sum[1];
    out.virial[n + 2 * N] += K_C_SP * temp_virial_sum[2];
    out.virial[n + 3 * N] += K_C_SP * temp_virial_sum[3];
    out.virial[n + 4 * N] += K_C_SP * temp_virial_sum[5];
    out.virial[n + 5 * N] += K_C_SP * temp_virial_sum[4];
    out.virial[n + 6 * N] += K_C_SP * temp_virial_sum[3];
    out.virial[n + 7 * N] += K_C_SP * temp_virial_sum[5];
    out.virial[n + 8 * N] += K_C_SP * temp_virial_sum[4];
    out.derivative[n] = 2.0f * K_C_SP * temp_D_real_sum;
    const float charge_factor = K_C_SP * 2.0f * q;
    out.force[n] += charge_factor * temp_force_sum[0];
    out.force[n + N] += charge_factor * temp_force_sum[1];
    out.force[n + 2 * N] += charge_factor * temp_force_sum[2];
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

void Ewald::find_force(
  const int N,
  const double* box,
  const GPU_Vector<float>& source,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<float>& derivative,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& potential_per_atom)
{
  find_k_and_G(box);
  find_structure_factor<<<(num_kpoints_ - 1) / 64 + 1, 64>>>(
    num_kpoints_,
    N,
    source.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx_.data(),
    ky_.data(),
    kz_.data(),
    S_real_.data(),
    S_imag_.data());
  GPU_CHECK_KERNEL

  const EwaldOutput out{
    derivative.data(), force_per_atom.data(), virial_per_atom.data(), potential_per_atom.data()};
  if (channel_ == Channel::Charge) {
    find_force_charge_reciprocal_space<false><<<(N - 1) / 64 + 1, 64>>>(
      N,
      num_kpoints_,
      alpha_factor_,
      source.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      kx_.data(),
      ky_.data(),
      kz_.data(),
      G_.data(),
      S_real_.data(),
      S_imag_.data(),
      out,
      nullptr);
  } else {
    find_force_vdw_reciprocal_space<false><<<(N - 1) / 64 + 1, 64>>>(
      N,
      num_kpoints_,
      alpha_,
      source.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      kx_.data(),
      ky_.data(),
      kz_.data(),
      G_.data(),
      H_.data(),
      S_real_.data(),
      S_imag_.data(),
      out,
      nullptr,
      false);
  }
  GPU_CHECK_KERNEL
}

namespace
{
struct Slice {
  int size = 0;
  GPU_Vector<float> x, y, z, g, h;

  float* host = nullptr;

  ~Slice()
  {
    if (host)
      CHECK(gpuFreeHost(host));
  }

  void upload(const EwaldKPoints& table, int p, int count, gpuStream_t stream)
  {
    const size_t begin = table.x.size() * p / count;
    const size_t end = table.x.size() * (p + 1) / count;
    if (end - begin > static_cast<size_t>(std::numeric_limits<int>::max()))
      PRINT_INPUT_ERROR("Too many Ewald wave vectors per device.");
    size = static_cast<int>(end - begin);
    if (!size)
      return;
    if (x.size() < end - begin) {
      x.resize(size);
      y.resize(size);
      z.resize(size);
      g.resize(size);
      if (!table.h.empty())
        h.resize(size);
      if (host)
        CHECK(gpuFreeHost(host));
      const size_t bytes = (table.h.empty() ? 4 : 5) * sizeof(float) * size;
      CHECK(gpuHostAlloc(reinterpret_cast<void**>(&host), bytes, gpuHostAllocDefault));
    }
    const float* src[] = {
      table.x.data(), table.y.data(), table.z.data(), table.g.data(), table.h.data()};
    GPU_Vector<float>* dst[] = {&x, &y, &z, &g, &h};
    for (size_t i = 0; i < (table.h.empty() ? 4 : 5); ++i) {
      float* ptr = host + i * size;
      std::copy_n(src[i] + begin, size, ptr);
      dst[i]->copy_from_host_async(ptr, size, stream);
    }
  }
};

void transfer(void* dst, int to, const void* src, int from, size_t bytes, gpuStream_t stream)
{
  if (to == from) {
    CHECK(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToDevice, stream));
  } else {
    CHECK(gpuMemcpyPeerAsync(dst, to, src, from, bytes, stream));
  }
}

__global__ void add_slice(const size_t length, const double* input, double* output)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < length)
    output[i] += input[i];
}

__global__ void collect_ewald(
  size_t n,
  const double* result,
  float* derivative,
  double* force,
  double* virial,
  double* energy,
  const float* c,
  float* dc,
  float alpha)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  energy[i] += result[i];
  for (int d = 0; d < 3; ++d)
    force[i + d * n] += result[i + (1 + d) * n];
  const int index[6] = {0, 1, 2, 3, 5, 4};
  for (int d = 0; d < 6; ++d) {
    double value = result[i + (4 + d) * n];
    virial[i + index[d] * n] += value;
    if (d >= 3)
      virial[i + (index[d] + 3) * n] += value;
  }
  if (derivative)
    derivative[i] = static_cast<float>(result[i + 10 * n]);
  if (c) {
    const float a2 = alpha * alpha;
    const float a6 = a2 * a2 * a2;
    energy[i] += double(a6) * c[i] * c[i] / 12.0;
    dc[i] = static_cast<float>(result[i + (derivative ? 11 : 10) * n]) + a6 * c[i] / 6.0f;
  }
}
} // namespace

struct EwaldPartition::Worker {
  int device = 0;
  gpuStream_t stream{}, send{};
  gpuEvent_t done{}, sent{};
  Slice charge, dispersion;
  GPU_Vector<double> position, result;
  GPU_Vector<float> q, c, real, imag;

  void structure(int n, const double* r, const float* source, const Slice& k)
  {
    if (k.size) {
      find_structure_factor<<<(k.size - 1) / 64 + 1, 64, 0, stream>>>(
        k.size,
        n,
        source,
        r,
        r + n,
        r + 2 * n,
        k.x.data(),
        k.y.data(),
        k.z.data(),
        real.data(),
        imag.data());
      GPU_CHECK_KERNEL
    }
  }

  void evaluate(int n, float alpha, const double* r, const float* source, const float* amplitude)
  {
    if (source) {
      const auto& k = charge;
      structure(n, r, source, k);
      find_force_charge_reciprocal_space<true><<<(n - 1) / 64 + 1, 64, 0, stream>>>(
        n,
        k.size,
        0.25f / (alpha * alpha),
        source,
        r,
        r + n,
        r + 2 * n,
        k.x.data(),
        k.y.data(),
        k.z.data(),
        k.g.data(),
        real.data(),
        imag.data(),
        EwaldOutput{},
        result.data());
      GPU_CHECK_KERNEL
    }
    if (amplitude) {
      const auto& k = dispersion;
      structure(n, r, amplitude, k);
      find_force_vdw_reciprocal_space<true><<<(n - 1) / 64 + 1, 64, 0, stream>>>(
        n,
        k.size,
        alpha,
        amplitude,
        r,
        r + n,
        r + 2 * n,
        k.x.data(),
        k.y.data(),
        k.z.data(),
        k.g.data(),
        k.h.data(),
        real.data(),
        imag.data(),
        EwaldOutput{},
        result.data(),
        source != nullptr);
      GPU_CHECK_KERNEL
    }
  }
};

EwaldPartition::EwaldPartition(float alpha, int count, bool emulate, Channels channels)
  : alpha_(alpha), count_(count), channels_(channels)
{
  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  if (count < 1 || (!emulate && count > devices) || !(alpha > 0) || !std::isfinite(alpha))
    PRINT_INPUT_ERROR("Invalid Ewald partition count or screening parameter.");
  workers_.reset(new Worker[count]);
  CHECK(gpuSetDevice(0));
  CHECK(gpuEventCreateWithFlags(&ready_, gpuEventDisableTiming));
  CHECK(gpuEventCreateWithFlags(&uploaded_, gpuEventDisableTiming));
  for (int p = 1; p < count_; ++p) {
    Worker& w = workers_[p];
    w.device = emulate ? 0 : p;
    CHECK(gpuSetDevice(0));
    CHECK(gpuStreamCreateWithFlags(&w.send, gpuStreamNonBlocking));
    CHECK(gpuEventCreateWithFlags(&w.sent, gpuEventDisableTiming));
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuStreamCreateWithFlags(&w.stream, gpuStreamNonBlocking));
    CHECK(gpuEventCreateWithFlags(&w.done, gpuEventDisableTiming));
  }
  CHECK(gpuSetDevice(0));
}

EwaldPartition::~EwaldPartition()
{
  CHECK(gpuSetDevice(0));
  CHECK(gpuStreamSynchronize(0));
  CHECK(gpuEventDestroy(ready_));
  CHECK(gpuEventDestroy(uploaded_));
  for (int p = 1; p < count_; ++p) {
    Worker& w = workers_[p];
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventDestroy(w.done));
    CHECK(gpuStreamDestroy(w.stream));
    CHECK(gpuSetDevice(0));
    CHECK(gpuEventDestroy(w.sent));
    CHECK(gpuStreamDestroy(w.send));
  }
  CHECK(gpuSetDevice(0));
}

void EwaldPartition::prepare(int n, const double* box)
{
  const bool refresh = !valid_ || !std::equal(box, box + 9, box_);
  const size_t length = static_cast<size_t>(n) * components();
  const bool grow = workers_[0].result.size() < length;
  if (!refresh && !grow)
    return;
  EwaldKPoints table, dispersion;
  if (refresh) {
    if (channels_ != Channels::Dispersion)
      table = make_kpoints(box, alpha_, 0.25f / (alpha_ * alpha_), Ewald::Channel::Charge);
    if (channels_ != Channels::Charge)
      dispersion = make_kpoints(box, alpha_, 0.25f / (alpha_ * alpha_), Ewald::Channel::Dispersion);
    if (valid_)
      CHECK(gpuEventSynchronize(uploaded_));
  }
  if (grow && count_ > 1)
    incoming_[0].resize(length);
  if (grow && count_ > 2)
    incoming_[1].resize(length);
  for (int p = 0; p < count_; ++p) {
    Worker& w = workers_[p];
    CHECK(gpuSetDevice(w.device));
    if (grow) {
      w.result.resize(length);
      if (p) {
        w.position.resize(3ull * n);
        if (channels_ != Channels::Dispersion)
          w.q.resize(n);
        if (channels_ != Channels::Charge)
          w.c.resize(n);
      }
    }
    if (refresh) {
      w.charge.upload(table, p, count_, w.stream);
      w.dispersion.upload(dispersion, p, count_, w.stream);
      const size_t k = std::max(w.charge.size, w.dispersion.size);
      if (w.real.size() < k) {
        w.real.resize(k);
        w.imag.resize(k);
      }
      if (p)
        CHECK(gpuEventRecord(w.done, w.stream));
    }
  }
  CHECK(gpuSetDevice(0));
  if (refresh) {
    for (int p = 1; p < count_; ++p)
      CHECK(gpuStreamWaitEvent(0, workers_[p].done, 0));
    CHECK(gpuEventRecord(uploaded_, 0));
  }
  std::copy(box, box + 9, box_);
  valid_ = true;
}

void EwaldPartition::find_force(
  const int N,
  const double* box,
  const GPU_Vector<float>& charge,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<float>& D_real,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<float>* amplitude,
  GPU_Vector<float>* dc)
{
  const size_t n = N;
  const bool charged = channels_ != Channels::Dispersion;
  const bool dispersion = channels_ != Channels::Charge;
  if (
    N < 1 || !box || position_per_atom.size() < 3 * n || force_per_atom.size() < 3 * n ||
    virial_per_atom.size() < 9 * n || potential_per_atom.size() < n ||
    position_per_atom.device_id() != 0 || force_per_atom.device_id() != 0 ||
    virial_per_atom.device_id() != 0 || potential_per_atom.device_id() != 0 ||
    (charged && (charge.size() < n || D_real.size() < n || charge.device_id() != 0 ||
                 D_real.device_id() != 0)) ||
    (dispersion && (!amplitude || !dc || amplitude->size() < n || dc->size() < n ||
                    amplitude->device_id() != 0 || dc->device_id() != 0)) ||
    (!dispersion && (amplitude || dc)))
    PRINT_INPUT_ERROR("Ewald requires complete input and output arrays on GPU 0.");
  CHECK(gpuSetDevice(0));
  prepare(N, box);
  const size_t length = components() * n;
  CHECK(gpuEventRecord(ready_, 0));
  for (int p = 1; p < count_; ++p) {
    Worker& w = workers_[p];
    CHECK(gpuStreamWaitEvent(w.send, ready_, 0));
    transfer(
      w.position.data(), w.device, position_per_atom.data(), 0, 3 * n * sizeof(double), w.send);
    if (charged)
      transfer(w.q.data(), w.device, charge.data(), 0, n * sizeof(float), w.send);
    if (dispersion)
      transfer(w.c.data(), w.device, amplitude->data(), 0, n * sizeof(float), w.send);
    CHECK(gpuEventRecord(w.sent, w.send));
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuStreamWaitEvent(w.stream, w.sent, 0));
    w.evaluate(N, alpha_, w.position.data(), w.q.data(), w.c.data());
    CHECK(gpuSetDevice(0));
  }
  workers_[0].evaluate(
    N,
    alpha_,
    position_per_atom.data(),
    charged ? charge.data() : nullptr,
    dispersion ? amplitude->data() : nullptr);
  double* result = workers_[0].result.data();
  for (int p = 1; p < count_ + 2; ++p) {
    auto* buffer = incoming_[(p - 1) % 2].data();
    if (p > 2) {
      CHECK(gpuStreamWaitEvent(0, workers_[p - 2].done, 0));
      add_slice<<<(length - 1) / 128 + 1, 128>>>(length, buffer, result);
      GPU_CHECK_KERNEL
    }
    if (p < count_) {
      Worker& w = workers_[p];
      if (p > 2)
        CHECK(gpuEventRecord(ready_, 0));
      CHECK(gpuSetDevice(w.device));
      if (p > 2)
        CHECK(gpuStreamWaitEvent(w.stream, ready_, 0));
      transfer(buffer, 0, w.result.data(), w.device, length * sizeof(double), w.stream);
      CHECK(gpuEventRecord(w.done, w.stream));
      CHECK(gpuSetDevice(0));
    }
  }
  collect_ewald<<<(N - 1) / 128 + 1, 128>>>(
    n,
    result,
    charged ? D_real.data() : nullptr,
    force_per_atom.data(),
    virial_per_atom.data(),
    potential_per_atom.data(),
    dispersion ? amplitude->data() : nullptr,
    dispersion ? dc->data() : nullptr,
    alpha_);
  GPU_CHECK_KERNEL
}
