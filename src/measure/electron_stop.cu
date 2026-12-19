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
Apply electron stopping.

Major contributors:
  Zheyong Fan: Initial implementation.
  Jiahui Liu: Cumulative energy loss from electronic stopping.
  Yixin Deng: Corrected energy-loss accumulation outside the stopping range.
------------------------------------------------------------------------------*/

#include "electron_stop.cuh"
#include "model/atom.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include <fstream>
#include <vector>

static void __global__ find_stopping_force(
  const int num_atoms,
  const int num_points,
  const double time_step,
  const double energy_min,
  const double energy_max,
  const double energy_interval_inverse,
  const double* g_stopping_power,
  const int* g_type,
  const double* g_mass,
  const double* g_velocity,
  double* g_force,
  double* g_power_loss)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_atoms) {
    int type = g_type[i];
    double mass = g_mass[i];
    double vx = g_velocity[0 * num_atoms + i];
    double vy = g_velocity[1 * num_atoms + i];
    double vz = g_velocity[2 * num_atoms + i];
    double v2 = vx * vx + vy * vy + vz * vz;
    double energy = 0.5 * mass * v2;

    if (energy < energy_min + 1.0e-6 || energy > energy_max - 1.0e-6) {
      g_force[0 * num_atoms + i] = 0.0;
      g_force[1 * num_atoms + i] = 0.0;
      g_force[2 * num_atoms + i] = 0.0;
      g_power_loss[i] = 0.0;
      return;
    }

    double fractional_energy = (energy - energy_min) * energy_interval_inverse;
    int index_left = static_cast<int>(fractional_energy);
    int index_right = index_left + 1;
    double weight_right = fractional_energy - index_left;
    double weight_left = 1.0 - weight_right;
    double stopping_power = g_stopping_power[type * num_points + index_left] * weight_left +
                            g_stopping_power[type * num_points + index_right] * weight_right;

    double factor = -stopping_power / sqrt(v2);

    g_force[0 * num_atoms + i] = vx * factor;
    g_force[1 * num_atoms + i] = vy * factor;
    g_force[2 * num_atoms + i] = vz * factor;

    g_power_loss[i] = stopping_power * sqrt(v2) * time_step;
  }
}

static __global__ void find_stopping_force_sum(int num_atoms, const double* g_force, double* g_sum)
{
  //<<<3, 1024>>>
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_batches = (num_atoms - 1) / 1024 + 1;
  __shared__ double s_f[1024];
  double f = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < num_atoms) {
      f += g_force[n + bid * num_atoms];
    }
  }

  s_f[tid] = f;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_f[tid] += s_f[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_sum[bid] = s_f[0];
  }
}

static void __global__ apply_electron_stopping(
  const int num_atoms,
  const double* g_stopping_force,
  double* g_force,
  const int total_atoms,
  const double* g_sum)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_atoms) {
    for (int d = 0; d < 3; ++d) {
      g_force[d * num_atoms + i] +=
        g_stopping_force[d * num_atoms + i] - static_cast<float>(g_sum[d] / total_atoms);
    }
  }
}

static __global__ void find_power_loss(int num_atoms, const double* g_power_loss, double* g_sum)
{
  //<<<1, 1024>>>
  int tid = threadIdx.x;
  int block_size = blockDim.x;

  int number_of_batches = (num_atoms + block_size - 1) / block_size;
  __shared__ double s_f[1024];
  double f = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int idx = tid + batch * block_size;
    if (idx < num_atoms) {
      f += g_power_loss[idx];
    }
  }

  s_f[tid] = f;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_f[tid] += s_f[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_sum[0] = s_f[0];
  }
}

void Electron_Stop::compute_stopping_force(
  const double time_step, Atom& atom, Workspace& work, gpuStream_t stream)
{
  const int n = atom.number_of_atoms;
  if (work.power.size() == 0) {
    work.power.resize(stopping_power_cpu_.size());
    work.power.copy_from_host_async(stopping_power_cpu_.data(), stream);
    work.sum.resize(3);
  }
  if (work.loss.size() < static_cast<size_t>(n)) {
    work.force.resize(n * 3);
    work.loss.resize(n);
  }
  find_stopping_force<<<(n - 1) / 64 + 1, 64, 0, stream>>>(
    n,
    num_points_,
    time_step,
    energy_min_,
    energy_max_,
    1.0 / energy_interval_,
    work.power.data(),
    atom.type.data(),
    atom.mass.data(),
    atom.velocity_per_atom.data(),
    work.force.data(),
    work.loss.data());
  GPU_CHECK_KERNEL
  find_stopping_force_sum<<<3, 1024, 0, stream>>>(n, work.force.data(), work.sum.data());
  GPU_CHECK_KERNEL
}

void Electron_Stop::apply_stopping_force(const double time_step, Atom& atom)
{
  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  work_.resize(count);
  if (!multigpu_) {
    compute_stopping_force(time_step, atom, work_[0], nullptr);
    apply_electron_stopping<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
      atom.number_of_atoms,
      work_[0].force.data(),
      atom.force_per_atom.data(),
      atom.number_of_atoms,
      work_[0].sum.data());
    GPU_CHECK_KERNEL
    return;
  }
  double total[3] = {};
  for (int p = 0; p < count; ++p) {
    auto& part = multigpu_->partition(p);
    if (!part.atom.number_of_atoms) {
      continue;
    }
    gpu_detail::Device_Guard guard(part.device_id);
    compute_stopping_force(time_step, part.atom, work_[p], part.stream.get());
    double partial[3];
    work_[p].sum.copy_to_host_async(partial, part.stream.get());
    part.stream.synchronize();
    for (int d = 0; d < 3; ++d) {
      total[d] += partial[d];
    }
  }
  for (int p = 0; p < count; ++p) {
    auto& part = multigpu_->partition(p);
    const int n = part.atom.number_of_atoms;
    if (!n) {
      continue;
    }
    gpu_detail::Device_Guard guard(part.device_id);
    const auto stream = part.stream.get();
    work_[p].sum.copy_from_host_async(total, stream);
    apply_electron_stopping<<<(n - 1) / 64 + 1, 64, 0, stream>>>(
      n,
      work_[p].force.data(),
      part.atom.force_per_atom.data(),
      atom.number_of_atoms,
      work_[p].sum.data());
    GPU_CHECK_KERNEL
    part.stream.synchronize();
  }
}

void Electron_Stop::accumulate_stopping_loss(Atom& atom)
{
  for (size_t p = 0; p < work_.size(); ++p) {
    const int n = multigpu_ ? multigpu_->local_atom(p).number_of_atoms : atom.number_of_atoms;
    if (!n) {
      continue;
    }
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    const auto stream = multigpu_ ? multigpu_->stream(p) : nullptr;
    auto& work = work_[p];
    find_power_loss<<<1, 1024, 0, stream>>>(n, work.loss.data(), work.sum.data());
    GPU_CHECK_KERNEL
    double power_loss_host;
    work.sum.copy_to_host_async(&power_loss_host, 1, stream);
    CHECK(gpuStreamSynchronize(stream));
    stopping_power_loss_ += power_loss_host;
  }
}

void Electron_Stop::setup_force(
  const double time_step, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  apply_stopping_force(time_step, atom);
}

void Electron_Stop::post_force(
  const int, const double time_step, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  apply_stopping_force(time_step, atom);
}

void Electron_Stop::end_of_step(
  const int,
  const int,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  GPU_Vector<double>&,
  Force&)
{
  accumulate_stopping_loss(atom);
}

Electron_Stop::Electron_Stop(const std::vector<std::string>& tokens, const int, const int num_types)
{
  const int num_param = tokens.size();
  action_name = "electron_stop";
  printf("Apply electron stopping.\n");
  if (num_param != 2) {
    PRINT_INPUT_ERROR("electron_stop should have 1 parameter.\n");
  }
  printf("    using the stopping power data in %s.\n", tokens[1].c_str());

  std::ifstream input(tokens[1]);
  if (!input.is_open()) {
    printf("Failed to open %s.\n", tokens[1].c_str());
    exit(1);
  }

  std::vector<std::string> header_tokens = get_tokens(input);
  if (header_tokens.size() != 3) {
    PRINT_INPUT_ERROR("The first line of the stopping power file should have 3 values.");
  }
  num_points_ = get_int_from_token(header_tokens[0], __FILE__, __LINE__);
  if (num_points_ < 2) {
    PRINT_INPUT_ERROR("Number of energy values should >= 2.\n");
  } else {
    printf("    number of energy values = %d.\n", num_points_);
  }

  energy_min_ = get_double_from_token(header_tokens[1], __FILE__, __LINE__);
  if (energy_min_ <= 0) {
    PRINT_INPUT_ERROR("energy_min should > 0.\n");
  } else {
    printf("    energy_min = %g eV.\n", energy_min_);
  }

  energy_max_ = get_double_from_token(header_tokens[2], __FILE__, __LINE__);
  if (energy_max_ <= energy_min_) {
    PRINT_INPUT_ERROR("energy_max should > energy_min.\n");
  } else {
    printf("    energy_max = %g eV.\n", energy_max_);
  }

  energy_interval_ = (energy_max_ - energy_min_) / (num_points_ - 1);
  printf("    energy interval = %g eV.\n", energy_interval_);

  stopping_power_cpu_.resize(num_points_ * num_types);
  for (int n = 0; n < num_points_; ++n) {
    std::vector<std::string> line_tokens = get_tokens(input);
    if (line_tokens.size() != static_cast<size_t>(num_types)) {
      PRINT_INPUT_ERROR("Number of values does not match with the number of elements.");
    }
    for (int t = 0; t < num_types; ++t) {
      stopping_power_cpu_[t * num_points_ + n] =
        get_double_from_token(line_tokens[t], __FILE__, __LINE__);
    }
  }
}

void Electron_Stop::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  printf("Total electron stopping power loss = %g eV.\n", stopping_power_loss_);
}
