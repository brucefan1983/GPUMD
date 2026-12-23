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
#include "model/box.cuh"
#include "multigpu/multigpu.cuh"
#include "reciprocal.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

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
  for (int i = 0; i < 9; ++i) {
    h[i] = static_cast<float>(box[i]);
  }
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
  EwaldOutput out)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const float q = g_charge[n];
    float temp_energy_sum = 0.0f;
    float temp_virial_sum[6] = {0.0f};
    float temp_force_sum[3] = {0.0f};
    float temp_D_real_sum = 0.0f;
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
  EwaldOutput out)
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

struct Ewald::Workspace {
  GPU_Vector<float> kx, ky, kz, G, H;
  GPU_Vector<float> structure, incoming;

  static void copy_coefficients(
    GPU_Vector<float>& destination, const std::vector<float>& source, gpuStream_t stream)
  {
    if (stream)
      destination.copy_from_host_async(source.data(), source.size(), stream);
    else
      destination.copy_from_host(source.data(), source.size());
  }

  void upload(const EwaldKPoints& table, gpuStream_t stream)
  {
    const size_t count = table.x.size();
    if (count > kx.size()) {
      kx.resize(count);
      ky.resize(count);
      kz.resize(count);
      G.resize(count);
      if (!table.h.empty()) {
        H.resize(count);
      }
      structure.resize(2 * count);
    }
    copy_coefficients(kx, table.x, stream);
    copy_coefficients(ky, table.y, stream);
    copy_coefficients(kz, table.z, stream);
    copy_coefficients(G, table.g, stream);
    if (!table.h.empty())
      copy_coefficients(H, table.h, stream);
  }

  void find_structure(
    int count,
    int N,
    const float* source,
    const double* position,
    size_t stride,
    gpuStream_t stream)
  {
    if (count == 0) {
      return;
    }
    find_structure_factor<<<(count - 1) / 64 + 1, 64, 0, stream>>>(
      count,
      N,
      source,
      position,
      position + stride,
      position + 2 * stride,
      kx.data(),
      ky.data(),
      kz.data(),
      structure.data(),
      structure.data() + count);
    GPU_CHECK_KERNEL
  }

  void add_force(
    const Ewald& ewald,
    int N,
    const float* source,
    const double* position,
    size_t stride,
    EwaldOutput out,
    gpuStream_t stream)
  {
    const int count = ewald.num_kpoints_;
    const float* real = structure.data();
    const float* imag = count ? real + count : nullptr;
    if (ewald.channel_ == Channel::Charge) {
      find_force_charge_reciprocal_space<<<(N - 1) / 64 + 1, 64, 0, stream>>>(
        N,
        count,
        ewald.alpha_factor_,
        source,
        position,
        position + stride,
        position + 2 * stride,
        kx.data(),
        ky.data(),
        kz.data(),
        G.data(),
        real,
        imag,
        out);
    } else {
      find_force_vdw_reciprocal_space<<<(N - 1) / 64 + 1, 64, 0, stream>>>(
        N,
        count,
        ewald.alpha_,
        source,
        position,
        position + stride,
        position + 2 * stride,
        kx.data(),
        ky.data(),
        kz.data(),
        G.data(),
        H.data(),
        real,
        imag,
        out);
    }
    GPU_CHECK_KERNEL
  }
};

Ewald::Ewald(Channel channel) : channel_(channel) {}

Ewald::~Ewald() = default;

void Ewald::initialize(const float alpha_input)
{
  alpha_ = alpha_input;
  alpha_factor_ = 0.25f / (alpha_ * alpha_);
  num_kpoints_ = -1;
}

void Ewald::find_k_and_G(const double* box, MultiGPU* devices, gpuStream_t stream)
{
  const int count = devices ? devices->number_of_partitions() : 1;
  if (partitions_ != count) {
    partitions_ = count;
    work_ = std::make_unique<Workspace[]>(count);
  } else if (num_kpoints_ >= 0 && std::equal(box, box + 9, kpoint_box_)) {
    return;
  }
  const auto table = make_kpoints(box, alpha_, alpha_factor_, channel_);
  if (table.x.size() > std::numeric_limits<int>::max()) {
    PRINT_INPUT_ERROR("Too many k-points for Ewald summation.");
  }
  num_kpoints_ = static_cast<int>(table.x.size());
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(devices ? devices->device_id(p) : 0, devices != nullptr);
    work_[p].upload(table, devices ? devices->stream(p) : stream);
  }
  if (devices) {
    for (int p = 0; p < count; ++p)
      devices->partition(p).stream.synchronize();
  } else if (stream && num_kpoints_) {
    CHECK(gpuStreamSynchronize(stream));
  }
  std::copy(box, box + 9, kpoint_box_);
}

void Ewald::find_force(
  const Force_Domain& domain, const GPU_Vector<float>& source, GPU_Vector<float>& derivative)
{
  const int N = domain.num_owned;
  if (!N)
    return;
  find_k_and_G(domain.box.cpu_h, nullptr, domain.stream);
  work_[0].find_structure(
    num_kpoints_, N, source.data(), domain.position, domain.position_stride, domain.stream);
  const EwaldOutput out{derivative.data(), domain.force, domain.virial, domain.potential};
  work_[0].add_force(
    *this, N, source.data(), domain.position, domain.position_stride, out, domain.stream);
}

static __global__ void add_structure_factor(int count, const float* incoming, float* structure)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) {
    structure[k] += incoming[k];
    structure[k + size_t(count)] += incoming[k + size_t(count)];
  }
}

void Ewald::reduce_structure_factor(MultiGPU& devices)
{
  const int count = num_kpoints_;
  if (count == 0) {
    return;
  }
  const size_t bytes = 2 * sizeof(float) * count;
  int step = 1;
  for (; step < partitions_; step *= 2) {
    devices.order_partition_streams();
    for (int p = 0; p + step < partitions_; p += 2 * step) {
      auto& local = work_[p];
      gpu_detail::Device_Guard guard(devices.device_id(p));
      if (local.incoming.size() < local.structure.size()) {
        local.incoming.resize(local.structure.size());
      }
      devices.transfer(p + step, p, work_[p + step].structure.data(), local.incoming.data(), bytes);
      add_structure_factor<<<(count - 1) / 128 + 1, 128, 0, devices.stream(p)>>>(
        count, local.incoming.data(), local.structure.data());
      GPU_CHECK_KERNEL
    }
  }
  for (step /= 2; step; step /= 2) {
    devices.order_partition_streams();
    for (int p = 0; p + step < partitions_; p += 2 * step) {
      devices.transfer(
        p, p + step, work_[p].structure.data(), work_[p + step].structure.data(), bytes);
    }
  }
}

void Ewald::compute(MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms)
{
  find_k_and_G(box.cpu_h, &devices, nullptr);
  const bool dispersion = channel_ == Channel::Dispersion;
  for (int p = 0; p < partitions_; ++p) {
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const auto& atom = devices.local_atom(p);
    if (!atom.number_of_atoms) {
      work_[p].structure.fill_async(0.0f, devices.stream(p));
      continue;
    }
    work_[p].find_structure(
      num_kpoints_,
      atom.number_of_atoms,
      dispersion ? atoms[p].C6 : atoms[p].charge,
      atom.position_per_atom.data(),
      atom.number_of_atoms,
      devices.stream(p));
  }
  reduce_structure_factor(devices);
  for (int p = 0; p < partitions_; ++p) {
    const auto& atom = devices.local_atom(p);
    if (!atom.number_of_atoms) {
      continue;
    }
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const auto& local = atoms[p];
    const EwaldOutput out{
      dispersion ? local.D_C6 : local.D_real, local.force, local.virial, local.potential};
    work_[p].add_force(
      *this,
      atom.number_of_atoms,
      dispersion ? local.C6 : local.charge,
      atom.position_per_atom.data(),
      atom.number_of_atoms,
      out,
      devices.stream(p));
  }
  devices.synchronize();
}
