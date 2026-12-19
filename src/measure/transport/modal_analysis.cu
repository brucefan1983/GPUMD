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
Green-Kubo Modal Analysis (GKMA) and
Homogeneous Nonequilibrium Modal Analysis (HNEMA) implementations.

Original GMKA method is detailed in:
H.R. Seyf, K. Gordiz, F. DeAngelis, and A. Henry, "Using Green-Kubo modal
analysis (GKMA) and interface conductance modal analysis (ICMA) to study
phonon transport with molecular dynamics," J. Appl. Phys., 125, 081101 (2019).

The code here is inspired by the LAMMPS implementation provided by the Henry
group at MIT. This code can be found:
https://drive.google.com/open?id=1IHJ7x-bLZISX3I090dW_Y_y-Mqkn07zg

Major contributors:
  Alexander J. Gabourie: Initial implementation.
  Zheyong Fan: Corrected modal velocities and participating-atom ranges.
------------------------------------------------------------------------------*/

#include "hnemd_force.cuh"
#include "integrate/integrate.cuh"
#include "modal_analysis.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#define NUM_OF_HEAT_COMPONENTS 5
#define BLOCK_SIZE 128
#define BIN_BLOCK 128
#define ACCUMULATE 0
#define SET 1

static __global__ void gpu_reset_data(int num_elements, float* data)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < num_elements) {
    data[n] = 0.0f;
  }
}

static __global__ void gpu_scale_jm(int num_elements, float factor, float* jm)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < num_elements) {
    jm[n] *= factor;
  }
}

static __device__ void gpu_bin_reduce(
  int num_modes,
  int bin_size,
  int shift,
  int num_bins,
  int tid,
  int bid,
  int number_of_batches,
  const int* __restrict__ indices,
  const float* __restrict__ jm,
  float* bin_out)
{
  __shared__ float s_data_xin[BIN_BLOCK];
  __shared__ float s_data_xout[BIN_BLOCK];
  __shared__ float s_data_yin[BIN_BLOCK];
  __shared__ float s_data_yout[BIN_BLOCK];
  __shared__ float s_data_z[BIN_BLOCK];
  s_data_xin[tid] = 0.0f;
  s_data_xout[tid] = 0.0f;
  s_data_yin[tid] = 0.0f;
  s_data_yout[tid] = 0.0f;
  s_data_z[tid] = 0.0f;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * BIN_BLOCK;
    if (n < bin_size) {
      const int mode = indices ? indices[n + shift] : n + shift;
      s_data_xin[tid] += jm[mode];
      s_data_xout[tid] += jm[mode + num_modes];
      s_data_yin[tid] += jm[mode + 2 * num_modes];
      s_data_yout[tid] += jm[mode + 3 * num_modes];
      s_data_z[tid] += jm[mode + 4 * num_modes];
    }
  }

  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data_xin[tid] += s_data_xin[tid + offset];
      s_data_xout[tid] += s_data_xout[tid + offset];
      s_data_yin[tid] += s_data_yin[tid + offset];
      s_data_yout[tid] += s_data_yout[tid + offset];
      s_data_z[tid] += s_data_z[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    bin_out[bid] = s_data_xin[0];
    bin_out[bid + num_bins] = s_data_xout[0];
    bin_out[bid + 2 * num_bins] = s_data_yin[0];
    bin_out[bid + 3 * num_bins] = s_data_yout[0];
    bin_out[bid + 4 * num_bins] = s_data_z[0];
  }
}

static __global__ void gpu_bin_modes(
  int num_modes,
  const int* __restrict__ bin_count,
  const int* __restrict__ bin_sum,
  const int* __restrict__ indices,
  int num_bins,
  const float* __restrict__ jm,
  float* bin_out)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int bin_size = bin_count[bid];
  int shift = bin_sum[bid];
  int number_of_batches = (bin_size - 1) / BIN_BLOCK + 1;

  gpu_bin_reduce(
    num_modes, bin_size, shift, num_bins, tid, bid, number_of_batches, indices, jm, bin_out);
}

static __global__ void elemwise_mass_scale(
  int num_participating,
  const int* __restrict__ participating_atoms,
  const float* __restrict__ g_sqrtmass,
  const double* __restrict__ g_vx,
  const double* __restrict__ g_vy,
  const double* __restrict__ g_vz,
  float* mvx,
  float* mvy,
  float* mvz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_participating) {
    const int nglobal = participating_atoms ? participating_atoms[i] : i;
    float sqrtmass = g_sqrtmass[i];
    float vx, vy, vz;
    vx = __double2float_rn(g_vx[nglobal]);
    vy = __double2float_rn(g_vy[nglobal]);
    vz = __double2float_rn(g_vz[nglobal]);
    mvx[i] = sqrtmass * vx;
    mvy[i] = sqrtmass * vy;
    mvz[i] = sqrtmass * vz;
  }
}

static __global__ void gpu_set_mass_terms(
  int num_participating,
  const int* __restrict__ participating_atoms,
  const double* __restrict__ g_mass,
  float* sqrtmass,
  float* rsqrtmass)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_participating) {
    const int nglobal = participating_atoms ? participating_atoms[i] : i;
    float mass = __double2float_rn(g_mass[nglobal]);
    sqrtmass[i] = sqrt(mass);
    rsqrtmass[i] = rsqrt(mass);
  }
}

static __global__ void prepare_sm(
  int num_participating,
  const int* __restrict__ participating_atoms,
  const double* __restrict__ sxx,
  const double* __restrict__ sxy,
  const double* __restrict__ sxz,
  const double* __restrict__ syx,
  const double* __restrict__ syy,
  const double* __restrict__ syz,
  const double* __restrict__ szx,
  const double* __restrict__ szy,
  const double* __restrict__ szz,
  const float* __restrict__ rsqrtmass,
  float* smx,
  float* smy,
  float* smz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_participating) {
    const int nglobal = participating_atoms ? participating_atoms[i] : i;
    float invmass = rsqrtmass[i];
    // x's
    smx[i] = __double2float_rn(sxx[nglobal]) * invmass;
    smx[i + num_participating] = __double2float_rn(syx[nglobal]) * invmass;
    smx[i + 2 * num_participating] = __double2float_rn(szx[nglobal]) * invmass;

    // y's
    smy[i] = __double2float_rn(sxy[nglobal]) * invmass;
    smy[i + num_participating] = __double2float_rn(syy[nglobal]) * invmass;
    smy[i + 2 * num_participating] = __double2float_rn(szy[nglobal]) * invmass;

    // z's
    smz[i] = __double2float_rn(sxz[nglobal]) * invmass;
    smz[i + num_participating] = __double2float_rn(syz[nglobal]) * invmass;
    smz[i + 2 * num_participating] = __double2float_rn(szz[nglobal]) * invmass;
  }
}

template <int operate>
static __global__ void gpu_update_jm(
  int num_modes,
  const float* __restrict__ jmx,
  const float* __restrict__ jmy,
  const float* __restrict__ jmz,
  float* jm)
{
  int mode = blockIdx.x * blockDim.x + threadIdx.x;
  if (mode < num_modes) {
    int yidx = mode + num_modes;
    int zidx = mode + 2 * num_modes;

    if (operate == SET) {
      jm[mode] = jmx[mode] + jmy[mode];                             // jxi
      jm[mode + num_modes] = jmz[mode];                             // jxo
      jm[mode + 2 * num_modes] = jmx[yidx] + jmy[yidx];             // jyi
      jm[mode + 3 * num_modes] = jmz[yidx];                         // jyo
      jm[mode + 4 * num_modes] = jmx[zidx] + jmy[zidx] + jmz[zidx]; // jz
    }
    if (operate == ACCUMULATE) {
      jm[mode] += jmx[mode] + jmy[mode];                             // jxi
      jm[mode + num_modes] += jmz[mode];                             // jxo
      jm[mode + 2 * num_modes] += jmx[yidx] + jmy[yidx];             // jyi
      jm[mode + 3 * num_modes] += jmz[yidx];                         // jyo
      jm[mode + 4 * num_modes] += jmx[zidx] + jmy[zidx] + jmz[zidx]; // jz
    }
  }
}

void MODAL_ANALYSIS::Projection::project(
  int num_modes,
  const int* participating_atoms,
  const GPU_Vector<double>& velocity_per_atom,
  const GPU_Vector<double>& virial_per_atom)
{
  const size_t number_of_atoms = velocity_per_atom.size() / 3;

  int grid_size = (count - 1) / BLOCK_SIZE + 1;
  // precalculate velocity*sqrt(mass)
  elemwise_mass_scale<<<grid_size, BLOCK_SIZE>>>(
    count,
    participating_atoms,
    sqrtmass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    mvx_.data(),
    mvy_.data(),
    mvz_.data());
  GPU_CHECK_KERNEL

  // Scale stress tensor by inv(sqrt(mass))
  prepare_sm<<<grid_size, BLOCK_SIZE>>>(
    count,
    participating_atoms,
    virial_per_atom.data(),
    virial_per_atom.data() + number_of_atoms * 3,
    virial_per_atom.data() + number_of_atoms * 4,
    virial_per_atom.data() + number_of_atoms * 6,
    virial_per_atom.data() + number_of_atoms * 1,
    virial_per_atom.data() + number_of_atoms * 5,
    virial_per_atom.data() + number_of_atoms * 7,
    virial_per_atom.data() + number_of_atoms * 8,
    virial_per_atom.data() + number_of_atoms * 2,
    rsqrtmass.data(),
    smx_.data(),
    smy_.data(),
    smz_.data());
  GPU_CHECK_KERNEL

  const float alpha = 1.0;
  const float beta = 0.0;
  int stride = 1;

  // Calculate modal velocities
  CHECK_BLAS(gpublasSgemv(
    handle,
    GPUBLAS_OP_N,
    num_modes,
    count,
    &alpha,
    eigx.data(),
    num_modes,
    mvx_.data(),
    stride,
    &beta,
    xdot.data(),
    stride));
  CHECK_BLAS(gpublasSgemv(
    handle,
    GPUBLAS_OP_N,
    num_modes,
    count,
    &alpha,
    eigy.data(),
    num_modes,
    mvy_.data(),
    stride,
    &alpha,
    xdot.data(),
    stride));
  CHECK_BLAS(gpublasSgemv(
    handle,
    GPUBLAS_OP_N,
    num_modes,
    count,
    &alpha,
    eigz.data(),
    num_modes,
    mvz_.data(),
    stride,
    &alpha,
    xdot.data(),
    stride));

  // Calculate intermediate value
  // (i.e. heat current without modal velocities)
  CHECK_BLAS(gpublasSgemm(
    handle,
    GPUBLAS_OP_N,
    GPUBLAS_OP_N,
    num_modes,
    3,
    count,
    &alpha,
    eigx.data(),
    num_modes,
    smx_.data(),
    count,
    &beta,
    jmx.data(),
    num_modes));
  CHECK_BLAS(gpublasSgemm(
    handle,
    GPUBLAS_OP_N,
    GPUBLAS_OP_N,
    num_modes,
    3,
    count,
    &alpha,
    eigy.data(),
    num_modes,
    smy_.data(),
    count,
    &beta,
    jmy.data(),
    num_modes));
  CHECK_BLAS(gpublasSgemm(
    handle,
    GPUBLAS_OP_N,
    GPUBLAS_OP_N,
    num_modes,
    3,
    count,
    &alpha,
    eigz.data(),
    num_modes,
    smz_.data(),
    count,
    &beta,
    jmz.data(),
    num_modes));
}

void MODAL_ANALYSIS::merge_projection(GPU_Vector<float> Projection::* field)
{
  auto& result = projections_.front().*field;
  std::vector<float> total(result.size()), partial(result.size());
  result.copy_to_host(total.data());
  for (size_t p = 1; p < projections_.size(); ++p) {
    auto& block = projections_[p];
    gpu_detail::Device_Guard guard(block.device);
    (block.*field).copy_to_host(partial.data());
    for (size_t i = 0; i < total.size(); ++i) {
      total[i] += partial[i];
    }
  }
  result.copy_from_host(total.data());
}

void MODAL_ANALYSIS::compute_heat(Atom& atom)
{
  auto& first = projections_.front();
  if (multigpu_) {
    std::vector<double> velocity, virial;
    multigpu_->gather(&Atom::velocity_per_atom, velocity);
    multigpu_->gather(&Atom::virial_per_atom, virial);
    for (auto& block : projections_) {
      gpu_detail::Device_Guard guard(block.device);
      copy_atom_data(block, 3, velocity, block.velocity);
      copy_atom_data(block, 9, virial, block.virial);
      block.project(num_modes, nullptr, block.velocity, block.virial);
    }
    merge_projection(&Projection::xdot);
    merge_projection(&Projection::jmx);
    merge_projection(&Projection::jmy);
    merge_projection(&Projection::jmz);
  } else {
    first.project(
      num_modes, participating_atoms_.data(), atom.velocity_per_atom, atom.virial_per_atom);
  }
  auto& xdot = first.xdot;
  auto& jmx = first.jmx;
  auto& jmy = first.jmy;
  auto& jmz = first.jmz;
  const int stride = 1;

  // calculate modal heat current
  CHECK_BLAS(gpublasSdgmm(
    first.handle,
    GPUBLAS_SIDE_LEFT,
    num_modes,
    3,
    jmx.data(),
    num_modes,
    xdot.data(),
    stride,
    jmx.data(),
    num_modes));
  CHECK_BLAS(gpublasSdgmm(
    first.handle,
    GPUBLAS_SIDE_LEFT,
    num_modes,
    3,
    jmy.data(),
    num_modes,
    xdot.data(),
    stride,
    jmy.data(),
    num_modes));
  CHECK_BLAS(gpublasSdgmm(
    first.handle,
    GPUBLAS_SIDE_LEFT,
    num_modes,
    3,
    jmz.data(),
    num_modes,
    xdot.data(),
    stride,
    jmz.data(),
    num_modes));

  // Prepare modal heat current for jxi, jxo, jyi, jyo, jz format
  const int grid_size = (num_modes - 1) / BLOCK_SIZE + 1;
  if (method == GKMA_METHOD) {
    gpu_update_jm<SET>
      <<<grid_size, BLOCK_SIZE>>>(num_modes, jmx.data(), jmy.data(), jmz.data(), jm.data());
  } else if (method == HNEMA_METHOD) {
    gpu_update_jm<ACCUMULATE>
      <<<grid_size, BLOCK_SIZE>>>(num_modes, jmx.data(), jmy.data(), jmz.data(), jm.data());
  }
  GPU_CHECK_KERNEL
}

void MODAL_ANALYSIS::set_participating_atoms(const Atom& atom)
{
  if (atom_begin == 0 && atom_end + 1 == static_cast<int>(atom.cpu_type_size.size())) {
    num_participating_ = atom.number_of_atoms;
    return;
  }

  std::vector<int> indices;
  for (int i = 0; i < atom.number_of_atoms; ++i) {
    if (atom.cpu_type[i] >= atom_begin && atom.cpu_type[i] <= atom_end) {
      indices.push_back(i);
    }
  }
  num_participating_ = indices.size();
  if (multigpu_) {
    cpu_participating_atoms_.swap(indices);
  } else if (num_participating_) {
    participating_atoms_.resize(num_participating_);
    participating_atoms_.copy_from_host(indices.data());
  }
}

void MODAL_ANALYSIS::copy_atom_data(
  const Projection& block,
  int components,
  const std::vector<double>& source,
  GPU_Vector<double>& target) const
{
  const size_t number_of_atoms = source.size() / components;
  if (cpu_participating_atoms_.empty()) {
    for (int d = 0; d < components; ++d) {
      target.copy_from_host(
        source.data() + d * number_of_atoms + block.begin,
        block.count,
        static_cast<size_t>(d) * block.count);
    }
    return;
  }
  std::vector<double> selected(target.size());
  for (int d = 0; d < components; ++d) {
    for (int i = 0; i < block.count; ++i) {
      const int id = cpu_participating_atoms_[block.begin + i];
      selected[static_cast<size_t>(d) * block.count + i] = source[d * number_of_atoms + id];
    }
  }
  target.copy_from_host(selected.data());
}

// Transpose a block of mode-major file data into the column-major BLAS layout.
static __global__ void gpu_store_eigenvectors(
  const int num_participating,
  const int num_modes,
  const int mode_begin,
  const int chunk_modes,
  const float* modes,
  float* eigx,
  float* eigy,
  float* eigz)
{
  __shared__ float tile[32][33];
  const int atom = blockIdx.x * 32 + threadIdx.x;
  const int mode = blockIdx.y * 32 + threadIdx.y;
  const size_t row_size = static_cast<size_t>(num_participating) * 3;
  const size_t component_offset = static_cast<size_t>(blockIdx.z) * num_participating;
  for (int j = 0; j < 32; j += 8) {
    if (atom < num_participating && mode + j < chunk_modes) {
      tile[threadIdx.y + j][threadIdx.x] =
        modes[static_cast<size_t>(mode + j) * row_size + component_offset + atom];
    }
  }
  __syncthreads();

  const int mode_out = blockIdx.y * 32 + threadIdx.x;
  const int atom_out = blockIdx.x * 32 + threadIdx.y;
  float* eig = blockIdx.z == 0 ? eigx : (blockIdx.z == 1 ? eigy : eigz);
  for (int j = 0; j < 32; j += 8) {
    if (mode_out < chunk_modes && atom_out + j < num_participating) {
      eig[static_cast<size_t>(atom_out + j) * num_modes + mode_begin + mode_out] =
        tile[threadIdx.x][threadIdx.y + j];
    }
  }
}

void MODAL_ANALYSIS::read_eigenvectors(std::ifstream& eigfile)
{
  const size_t values_per_mode = static_cast<size_t>(num_participating_) * 3;
  const size_t bytes_per_mode = values_per_mode * sizeof(float);
  if (
    static_cast<size_t>(first_mode) >
    static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) / bytes_per_mode) {
    PRINT_INPUT_ERROR("Eigenvector file offset is too large.");
  }
  eigfile.seekg(static_cast<std::streamoff>(bytes_per_mode * first_mode));
  if (!eigfile) {
    PRINT_INPUT_ERROR("Cannot seek to the requested mode in eigenvector.in.");
  }

  // Limit staging to 8 MiB, or one complete mode if it is larger.
  const size_t staging_bytes = 8 * 1024 * 1024;
  const int modes_per_chunk = static_cast<int>(
    std::min(static_cast<size_t>(num_modes), std::max(size_t{1}, staging_bytes / bytes_per_mode)));
  std::vector<float> cpu_modes(values_per_mode * modes_per_chunk);
  std::vector<GPU_Vector<float>> gpu_modes(projections_.size());
  for (size_t p = 0; p < projections_.size(); ++p) {
    const auto& block = projections_[p];
    gpu_detail::Device_Guard guard(block.device);
    gpu_modes[p].resize(static_cast<size_t>(block.count) * 3 * modes_per_chunk);
  }
  std::vector<float> subset;
  for (int begin = 0; begin < num_modes;) {
    const int count = std::min(modes_per_chunk, num_modes - begin);
    const size_t values = values_per_mode * count;
    if (!eigfile.read(
          reinterpret_cast<char*>(cpu_modes.data()),
          static_cast<std::streamsize>(values * sizeof(float)))) {
      PRINT_INPUT_ERROR("Cannot read requested eigenvectors from eigenvector.in.");
    }
    for (size_t p = 0; p < projections_.size(); ++p) {
      auto& block = projections_[p];
      gpu_detail::Device_Guard guard(block.device);
      if (multigpu_) {
        subset.resize(static_cast<size_t>(block.count) * 3 * count);
        for (size_t row = 0; row < 3 * static_cast<size_t>(count); ++row) {
          std::copy_n(
            cpu_modes.data() + row * num_participating_ + block.begin,
            block.count,
            subset.data() + row * block.count);
        }
        gpu_modes[p].copy_from_host(subset.data(), subset.size());
      } else {
        gpu_modes[p].copy_from_host(cpu_modes.data(), values);
      }
      const dim3 threads(32, 8);
      const dim3 blocks((block.count - 1) / 32 + 1, (count - 1) / 32 + 1, 3);
      gpu_store_eigenvectors<<<blocks, threads>>>(
        block.count,
        num_modes,
        begin,
        count,
        gpu_modes[p].data(),
        block.eigx.data(),
        block.eigy.data(),
        block.eigz.data());
      GPU_CHECK_KERNEL
    }
    begin += count;
  }
}

void MODAL_ANALYSIS::pre_run(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  if (!compute)
    return;
  num_modes = last_mode - first_mode + 1;
  set_participating_atoms(atom);

  if (method == GKMA_METHOD) {
    samples_per_output_ = 1;
    strcpy(output_file_position, "heatmode.out");
  } else if (method == HNEMA_METHOD) {
    samples_per_output_ = output_interval / sample_interval;
    strcpy(output_file_position, "kappamode.out");
    force_sum_.initialize(multigpu_, 3);
  }

  if (num_participating_ <= 0) {
    PRINT_INPUT_ERROR("Modal analysis requires at least one participating atom.");
  }
  const int max_count = std::numeric_limits<int>::max() / NUM_OF_HEAT_COMPONENTS;
  if (last_mode > 3LL * num_participating_ || num_modes > max_count) {
    PRINT_INPUT_ERROR("Invalid mode range for the participating atoms.");
  }
  const int parts = multigpu_ ? std::min(multigpu_->number_of_partitions(), num_participating_) : 1;
  projections_.resize(parts);
  for (int p = 0; p < parts; ++p) {
    auto& block = projections_[p];
    block.device = multigpu_ ? multigpu_->device_id(p) : atom.mass.device_id();
    gpu_detail::Device_Guard guard(block.device);
    block.begin = static_cast<size_t>(num_participating_) * p / parts;
    block.count = static_cast<size_t>(num_participating_) * (p + 1) / parts - block.begin;
    const size_t n = block.count;
    const size_t eig_size = n * num_modes;
    block.eigx.resize(eig_size);
    block.eigy.resize(eig_size);
    block.eigz.resize(eig_size);
    block.mvx_.resize(n);
    block.mvy_.resize(n);
    block.mvz_.resize(n);
    block.smx_.resize(3 * n);
    block.smy_.resize(3 * n);
    block.smz_.resize(3 * n);
    block.xdot.resize(num_modes);
    const size_t jmxyz_size = static_cast<size_t>(num_modes) * 3;
    block.jmx.resize(jmxyz_size);
    block.jmy.resize(jmxyz_size);
    block.jmz.resize(jmxyz_size);
    block.sqrtmass.resize(n);
    block.rsqrtmass.resize(n);
    GPU_Vector<double> mass;
    if (multigpu_) {
      block.velocity.resize(3 * n);
      block.virial.resize(9 * n);
      mass.resize(n);
      copy_atom_data(block, 1, atom.cpu_mass, mass);
    }
    gpu_set_mass_terms<<<(block.count - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
      block.count,
      participating_atoms_.data(),
      multigpu_ ? mass.data() : atom.mass.data(),
      block.sqrtmass.data(),
      block.rsqrtmass.data());
    GPU_CHECK_KERNEL
    CHECK_BLAS(gpublasCreate(&block.handle));
  }

  // initialize eigenvector data structures
  strcpy(eig_file_position, "eigenvector.in");
  std::ifstream eigfile;
  eigfile.open(eig_file_position, std::ios::in | std::ios::binary);
  if (!eigfile) {
    PRINT_INPUT_ERROR("Cannot open eigenvector.in file.");
  }

  // Setup binning
  std::vector<int> cpu_bin_count, bins;
  if (f_flag) {
    bins.resize(num_modes);
    eigfile.seekg((first_mode - 1) * sizeof(float));
    float om2;
    for (int i = 0; i < num_modes; i++) {
      if (!eigfile.read(reinterpret_cast<char*>(&om2), sizeof(float))) {
        PRINT_INPUT_ERROR("Cannot read frequencies from eigenvector.in.");
      }
      const double frequency = sqrt(std::abs(om2)) / (2.0 * PI);
      const double bin = floor(frequency / f_bin_size);
      if (!std::isfinite(bin) || bin > std::numeric_limits<int>::max()) {
        PRINT_INPUT_ERROR("Invalid frequency bin for modal analysis.");
      }
      bins[i] = static_cast<int>(bin);
    }
    const auto bounds = std::minmax_element(bins.begin(), bins.end());
    const int first = *bounds.first;
    if (*bounds.second - first >= max_count) {
      PRINT_INPUT_ERROR("Too many frequency bins for modal analysis.");
    }
    num_bins_ = *bounds.second - first + 1;
    cpu_bin_count.resize(num_bins_, 0);
    for (int& bin : bins) {
      bin -= first;
      ++cpu_bin_count[bin];
    }
  } else {
    num_bins_ = (int)ceil((double)num_modes / (double)bin_size);
    cpu_bin_count.assign(num_bins_, bin_size);
    if (num_modes % bin_size != 0) {
      cpu_bin_count[num_bins_ - 1] = num_modes % bin_size;
    }
  }

  std::vector<int> cpu_bin_sum(num_bins_, 0);
  for (int i = 1; i < num_bins_; i++)
    cpu_bin_sum[i] = cpu_bin_sum[i - 1] + cpu_bin_count[i - 1];
  if (!std::is_sorted(bins.begin(), bins.end())) {
    std::vector<int> indices(num_modes);
    auto next = cpu_bin_sum;
    for (int i = 0; i < num_modes; ++i)
      indices[next[bins[i]]++] = i;
    bin_indices_.resize(num_modes);
    bin_indices_.copy_from_host(indices.data());
  }
  bin_count.resize(num_bins_);
  bin_sum.resize(num_bins_);
  bin_count.copy_from_host(cpu_bin_count.data());
  bin_sum.copy_from_host(cpu_bin_sum.data());

  read_eigenvectors(eigfile);
  eigfile.close();

  num_heat_stored_ = num_modes * NUM_OF_HEAT_COMPONENTS;
  jm.resize(num_heat_stored_, 0.0f);

  size_t bin_out_size = num_bins_ * NUM_OF_HEAT_COMPONENTS;
  bin_out.resize(bin_out_size);
  cpu_bin_out_.resize(bin_out_size);
}

void MODAL_ANALYSIS::post_force(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  if (!compute || method != HNEMA_METHOD)
    return;

  if (multigpu_) {
    apply_hnemd_force(*multigpu_, fe_x_, fe_y_, fe_z_, force_sum_);
    return;
  }
  apply_hnemd_force(
    atom.number_of_atoms,
    fe_x_,
    fe_y_,
    fe_z_,
    atom.virial_per_atom,
    atom.force_per_atom,
    force_sum_[0]);
}

void MODAL_ANALYSIS::end_of_step(
  const int,
  const int step,
  const double,
  Integrate& integrate,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force&)
{
  if (!compute)
    return;
  if (!((step + 1) % sample_interval == 0))
    return;

  compute_heat(atom);

  if (method == HNEMA_METHOD && !((step + 1) % output_interval == 0))
    return;

  gpu_bin_modes<<<num_bins_, BIN_BLOCK>>>(
    num_modes,
    bin_count.data(),
    bin_sum.data(),
    bin_indices_.data(),
    num_bins_,
    jm.data(),
    bin_out.data());
  GPU_CHECK_KERNEL

  if (method == HNEMA_METHOD) {
    const double temperature = integrate.get_temperature2();
    float factor =
      KAPPA_UNIT_CONVERSION / (box.get_volume() * temperature * fe_ * (float)samples_per_output_);
    int num_bins_stored = num_bins_ * NUM_OF_HEAT_COMPONENTS;
    gpu_scale_jm<<<(num_bins_stored - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
      num_bins_stored, factor, bin_out.data());
    GPU_CHECK_KERNEL
  }

  // Compute thermal conductivity and output
  bin_out.copy_to_host(cpu_bin_out_.data());
  FILE* fid = fopen(output_file_position, "a");
  for (int i = 0; i < num_bins_; i++) {
    fprintf(
      fid,
      "%g %g %g %g %g\n",
      cpu_bin_out_[i],
      cpu_bin_out_[i + num_bins_],
      cpu_bin_out_[i + 2 * num_bins_],
      cpu_bin_out_[i + 3 * num_bins_],
      cpu_bin_out_[i + 4 * num_bins_]);
  }
  fflush(fid);
  fclose(fid);

  if (method == HNEMA_METHOD) {
    int grid_size = (num_heat_stored_ - 1) / BLOCK_SIZE + 1;
    gpu_reset_data<<<grid_size, BLOCK_SIZE>>>(num_heat_stored_, jm.data());
    GPU_CHECK_KERNEL
  }
}

void MODAL_ANALYSIS::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (!compute)
    return;
  for (auto& block : projections_) {
    gpu_detail::Device_Guard guard(block.device);
    CHECK_BLAS(gpublasDestroy(block.handle));
  }
  compute = 0;
  method = NO_METHOD;
}

MODAL_ANALYSIS::MODAL_ANALYSIS(
  const std::vector<std::string>& tokens, const int number_of_types, int method_input)
{
  if (method_input == 0) {
    parse_compute_gkma(tokens, number_of_types);
    action_name = "compute_gkma";
  } else {
    parse_compute_hnema(tokens, number_of_types);
    action_name = "compute_hnema";
  }
}

void MODAL_ANALYSIS::parse_compute_gkma(
  const std::vector<std::string>& tokens, const int number_of_types)
{
  const int num_param = tokens.size();
  compute = 1;
  method = GKMA_METHOD;

  printf("Compute modal heat current using GKMA method.\n");

  /*
   * There is a hidden feature that allows for specification of atom
   * types to included (must be contiguously defined like potentials)
   * -- Works for types only, not groups --
   */

  if (num_param != 6 && num_param != 9) {
    PRINT_INPUT_ERROR("compute_gkma should have 5 parameters.\n");
  }
  if (
    !is_valid_int(tokens[1], &sample_interval) || !is_valid_int(tokens[2], &first_mode) ||
    !is_valid_int(tokens[3], &last_mode)) {
    PRINT_INPUT_ERROR("A parameter for GKMA should be an integer.\n");
  }

  output_interval = sample_interval;
  if (tokens[4] == "bin_size") {
    f_flag = 0;
    if (!is_valid_int(tokens[5], &bin_size)) {
      PRINT_INPUT_ERROR("GKMA bin_size must be an integer.\n");
    }
  } else if (tokens[4] == "f_bin_size") {
    f_flag = 1;
    if (!is_valid_real(tokens[5], &f_bin_size)) {
      PRINT_INPUT_ERROR("GKMA f_bin_size must be a real number.\n");
    }
  } else {
    PRINT_INPUT_ERROR("Invalid binning keyword for compute_gkma.\n");
  }

  // Parameter checking
  if (sample_interval < 1 || first_mode < 1 || last_mode < 1)
    PRINT_INPUT_ERROR("compute_gkma parameters must be positive integers.\n");
  if (first_mode > last_mode)
    PRINT_INPUT_ERROR("first_mode <= last_mode required.\n");

  printf(
    "    sample_interval is %d.\n"
    "    first_mode is %d.\n"
    "    last_mode is %d.\n",
    sample_interval,
    first_mode,
    last_mode);

  if (f_flag) {
    if (!std::isfinite(f_bin_size) || f_bin_size <= 0.0) {
      PRINT_INPUT_ERROR("bin_size must be greater than zero.\n");
    }
    printf(
      "    Bin by frequency.\n"
      "    f_bin_size is %f THz.\n",
      f_bin_size);
  } else {
    if (bin_size < 1) {
      PRINT_INPUT_ERROR("compute_gkma parameters must be positive integers.\n");
    }
    printf(
      "    Bin by modes.\n"
      "    bin_size is %d bins.\n",
      bin_size);
  }

  // Hidden feature implementation
  if (num_param == 9) {
    if (tokens[6] == "atom_range") {
      if (!is_valid_int(tokens[7], &atom_begin) || !is_valid_int(tokens[8], &atom_end)) {
        PRINT_INPUT_ERROR("GKMA atom_begin & atom_end must be integers.\n");
      }
      if (atom_begin > atom_end) {
        PRINT_INPUT_ERROR("atom_begin must be less than atom_end.\n");
      }
      if (atom_begin < 0) {
        PRINT_INPUT_ERROR("atom_begin must be greater than 0.\n");
      }
      if (atom_end >= number_of_types) {
        PRINT_INPUT_ERROR("atom_end must be greater than 0.\n");
      }
    } else {
      PRINT_INPUT_ERROR("Invalid GKMA keyword.\n");
    }
    printf(
      "    Use select atom range.\n"
      "    Atom types %d to %d.\n",
      atom_begin,
      atom_end);
  } else // default behavior
  {
    atom_begin = 0;
    atom_end = number_of_types - 1;
  }
}

void MODAL_ANALYSIS::parse_compute_hnema(
  const std::vector<std::string>& tokens, const int number_of_types)
{
  const int num_param = tokens.size();
  compute = 1;
  method = HNEMA_METHOD;

  printf("Compute modal thermal conductivity using HNEMA method.\n");

  /*
   * There is a hidden feature that allows for specification of atom
   * types to included (must be contiguously defined like potentials)
   * -- Works for types only, not groups --
   */

  if (num_param != 10 && num_param != 13) {
    PRINT_INPUT_ERROR("compute_hnema should have 9 parameters.\n");
  }
  if (
    !is_valid_int(tokens[1], &sample_interval) || !is_valid_int(tokens[2], &output_interval) ||
    !is_valid_int(tokens[6], &first_mode) || !is_valid_int(tokens[7], &last_mode)) {
    PRINT_INPUT_ERROR("A parameter for HNEMA should be an integer.\n");
  }

  // HNEMD driving force parameters
  if (!is_valid_real(tokens[3], &fe_x_)) {
    PRINT_INPUT_ERROR("fe_x for HNEMD should be a real number.\n");
  }
  printf("    fe_x = %g /A\n", fe_x_);
  if (!is_valid_real(tokens[4], &fe_y_)) {
    PRINT_INPUT_ERROR("fe_y for HNEMD should be a real number.\n");
  }
  printf("    fe_y = %g /A\n", fe_y_);
  if (!is_valid_real(tokens[5], &fe_z_)) {
    PRINT_INPUT_ERROR("fe_z for HNEMD should be a real number.\n");
  }
  printf("    fe_z = %g /A\n", fe_z_);
  fe_ = get_hnemd_field_magnitude(fe_x_, fe_y_, fe_z_);

  if (tokens[8] == "bin_size") {
    f_flag = 0;
    if (!is_valid_int(tokens[9], &bin_size)) {
      PRINT_INPUT_ERROR("HNEMA bin_size must be an integer.\n");
    }
  } else if (tokens[8] == "f_bin_size") {
    f_flag = 1;
    if (!is_valid_real(tokens[9], &f_bin_size)) {
      PRINT_INPUT_ERROR("HNEMA f_bin_size must be a real number.\n");
    }
  } else {
    PRINT_INPUT_ERROR("Invalid binning keyword for compute_hnema.\n");
  }

  // Parameter checking
  if (sample_interval < 1 || output_interval < 1 || first_mode < 1 || last_mode < 1)
    PRINT_INPUT_ERROR("compute_hnema parameters must be positive integers.\n");
  if (first_mode > last_mode)
    PRINT_INPUT_ERROR("first_mode <= last_mode required.\n");
  if (output_interval % sample_interval != 0)
    PRINT_INPUT_ERROR("sample_interval must divide output_interval an integer\n"
                      " number of times.\n");

  printf(
    "    sample_interval is %d.\n"
    "    output_interval is %d.\n"
    "    first_mode is %d.\n"
    "    last_mode is %d.\n",
    sample_interval,
    output_interval,
    first_mode,
    last_mode);

  if (f_flag) {
    if (!std::isfinite(f_bin_size) || f_bin_size <= 0.0) {
      PRINT_INPUT_ERROR("bin_size must be greater than zero.\n");
    }
    printf(
      "    Bin by frequency.\n"
      "    f_bin_size is %f THz.\n",
      f_bin_size);
  } else {
    if (bin_size < 1) {
      PRINT_INPUT_ERROR("compute_hnema parameters must be positive integers.\n");
    }
    printf(
      "    Bin by modes.\n"
      "    bin_size is %d modes.\n",
      bin_size);
  }

  // Hidden feature implementation
  if (num_param == 13) {
    if (tokens[10] == "atom_range") {
      if (!is_valid_int(tokens[11], &atom_begin) || !is_valid_int(tokens[12], &atom_end)) {
        PRINT_INPUT_ERROR("HNEMA atom_begin & atom_end must be integers.\n");
      }
      if (atom_begin > atom_end) {
        PRINT_INPUT_ERROR("atom_begin must be less than atom_end.\n");
      }
      if (atom_begin < 0) {
        PRINT_INPUT_ERROR("atom_begin must be greater than 0.\n");
      }
      if (atom_end >= number_of_types) {
        PRINT_INPUT_ERROR("atom_end must be greater than 0.\n");
      }
    } else {
      PRINT_INPUT_ERROR("Invalid HNEMA keyword.\n");
    }
    printf(
      "    Use select atom range.\n"
      "    Atom types %d to %d.\n",
      atom_begin,
      atom_end);
  } else // default behavior
  {
    atom_begin = 0;
    atom_end = number_of_types - 1;
  }
}
