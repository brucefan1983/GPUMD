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
  Zhixin Liang: Group-resolved momentum.
  Vivekkumar Panneerselvam: Energy-transfer output for multiple heat reservoirs.
------------------------------------------------------------------------------*/

#include "compute.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <vector>

#define DIM 3

void Compute::pre_run(
  const int steps,
  const double,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box&,
  Force&)
{
  sample_every(sample_interval, Sample::Local);
  if (compute_temperature && steps / sample_interval >= output_interval)
    integrate.request_energy_transfer(atom);
  number_of_scalars_ = compute_temperature + compute_potential + 9 * compute_virial +
                       3 * (compute_force + compute_jp + compute_jk + compute_momentum);
  if (number_of_scalars_ == 0)
    return;

  const auto& selected = group[grouping_method];
  if (compute_temperature && integrate.get_fixed_group() >= 0) {
    const auto fixed = integrate.cpu_fixed_components(group);
    temperature_dof_.assign(selected.number, 0);
    for (size_t i = 0; i < selected.cpu_label.size(); ++i)
      temperature_dof_[selected.cpu_label[i]] += DIM - fixed_dimensions(fixed(i));
  }
  const int columns = selected.number * number_of_scalars_;
  cpu_group_sum_ave_.resize(columns, 0.0);
  sums_.resize(local_count());
  work_.resize(local_count());

  fid_ = my_fopen("compute.out", "a");
}

void Compute::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (number_of_scalars_ == 0)
    return;
  fclose(fid_);

  compute_temperature = 0;
  compute_potential = 0;
  compute_force = 0;
  compute_virial = 0;
  compute_jp = 0;
  compute_jk = 0;
  compute_momentum = 0;
}

static __global__ void find_per_atom_temperature(
  const int N,
  const double* g_mass,
  const double* g_vx,
  const double* g_vy,
  const double* g_vz,
  double* g_temperature)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    double vx = g_vx[n];
    double vy = g_vy[n];
    double vz = g_vz[n];
    double ek2 = g_mass[n] * (vx * vx + vy * vy + vz * vz);
    g_temperature[n] = ek2 / (DIM * K_B);
  }
}

static __global__ void find_per_atom_jp(
  const int N,
  const double* sxx,
  const double* sxy,
  const double* sxz,
  const double* syx,
  const double* syy,
  const double* syz,
  const double* szx,
  const double* szy,
  const double* szz,
  const double* vx,
  const double* vy,
  const double* vz,
  double* jx,
  double* jy,
  double* jz)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < N) {
    jx[n] = sxx[n] * vx[n] + sxy[n] * vy[n] + sxz[n] * vz[n];
    jy[n] = syx[n] * vx[n] + syy[n] * vy[n] + syz[n] * vz[n];
    jz[n] = szx[n] * vx[n] + szy[n] * vy[n] + szz[n] * vz[n];
  }
}

static __global__ void find_per_atom_jk(
  const int N,
  const double* g_potential,
  const double* g_mass,
  const double* g_vx,
  const double* g_vy,
  const double* g_vz,
  double* g_jx,
  double* g_jy,
  double* g_jz)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    double potential = g_potential[n];
    double mass = g_mass[n];
    double vx = g_vx[n];
    double vy = g_vy[n];
    double vz = g_vz[n];
    double energy = mass * (vx * vx + vy * vy + vz * vz) * 0.5 + potential;
    g_jx[n] = vx * energy;
    g_jy[n] = vy * energy;
    g_jz[n] = vz * energy;
  }
}

static __global__ void find_per_atom_momentum(
  const int N,
  const double* g_mass,
  const double* g_vx,
  const double* g_vy,
  const double* g_vz,
  double* g_momentumx,
  double* g_momentumy,
  double* g_momentumz)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    double mass = g_mass[n];
    g_momentumx[n] = g_vx[n] * mass;
    g_momentumy[n] = g_vy[n] * mass;
    g_momentumz[n] = g_vz[n] * mass;
  }
}

template <int components>
static __global__ void find_group_sum(
  const int* size,
  const int* offsets,
  const int* contents,
  int n,
  const double* values,
  double* sums)
{
  const int tid = threadIdx.x;
  const int group = blockIdx.x;
  const int count = size[group];
  const int start = offsets[group];
  double total[components] = {};
  for (int i = tid; i < count; i += blockDim.x) {
    const int atom = contents[start + i];
    for (int d = 0; d < components; ++d)
      total[d] += values[d * n + atom];
  }

  __shared__ double partial[components][components == 9 ? 128 : 256];
  for (int d = 0; d < components; ++d)
    partial[d][tid] = total[d];
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      for (int d = 0; d < components; ++d)
        partial[d][tid] += partial[d][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int d = 0; d < components; ++d)
      sums[d * gridDim.x + group] = partial[d][0];
  }
}

void Compute::sample(
  const Atom& atom,
  const Group& group,
  GPU_Vector<double>& work,
  GPU_Vector<double>& sums,
  gpuStream_t stream)
{
  const int Ng = group.number;
  const int N = atom.number_of_atoms;
  const int* size = group.size.data();
  const int* offset_in_group = group.size_sum.data();
  const int* contents = group.contents.data();
  if (!sums.size())
    sums.resize(cpu_group_sum_ave_.size());
  size_t count = compute_temperature ? N : 0;
  if (compute_jp || compute_jk || compute_momentum)
    count = 3 * size_t(N);
  if (work.size() < count)
    work.resize(count);
  double* values = work.data();
  double* sum = sums.data();
  if (compute_temperature) {
    find_per_atom_temperature<<<(N - 1) / 256 + 1, 256, 0, stream>>>(
      N,
      atom.mass.data(),
      atom.velocity_per_atom.data(),
      atom.velocity_per_atom.data() + N,
      atom.velocity_per_atom.data() + 2 * N,
      values);
    GPU_CHECK_KERNEL
    find_group_sum<1><<<Ng, 256, 0, stream>>>(size, offset_in_group, contents, N, values, sum);
    GPU_CHECK_KERNEL
    sum += Ng;
  }
  if (compute_potential) {
    find_group_sum<1><<<Ng, 256, 0, stream>>>(
      size, offset_in_group, contents, N, atom.potential_per_atom.data(), sum);
    GPU_CHECK_KERNEL
    sum += Ng;
  }
  if (compute_force) {
    find_group_sum<3>
      <<<Ng, 256, 0, stream>>>(size, offset_in_group, contents, N, atom.force_per_atom.data(), sum);
    GPU_CHECK_KERNEL
    sum += Ng * 3;
  }
  if (compute_virial) {
    find_group_sum<9><<<Ng, 128, 0, stream>>>(
      size, offset_in_group, contents, N, atom.virial_per_atom.data(), sum);
    GPU_CHECK_KERNEL
    sum += Ng * 9;
  }
  if (compute_jp) {
    find_per_atom_jp<<<(N - 1) / 128 + 1, 128, 0, stream>>>(
      N,
      atom.virial_per_atom.data(),
      atom.virial_per_atom.data() + N * 3,
      atom.virial_per_atom.data() + N * 4,
      atom.virial_per_atom.data() + N * 6,
      atom.virial_per_atom.data() + N * 1,
      atom.virial_per_atom.data() + N * 5,
      atom.virial_per_atom.data() + N * 7,
      atom.virial_per_atom.data() + N * 8,
      atom.virial_per_atom.data() + N * 2,
      atom.velocity_per_atom.data(),
      atom.velocity_per_atom.data() + N,
      atom.velocity_per_atom.data() + 2 * N,
      values,
      values + N,
      values + N * 2);
    GPU_CHECK_KERNEL

    find_group_sum<3><<<Ng, 256, 0, stream>>>(size, offset_in_group, contents, N, values, sum);
    GPU_CHECK_KERNEL
    sum += Ng * 3;
  }
  if (compute_jk) {
    find_per_atom_jk<<<(N - 1) / 256 + 1, 256, 0, stream>>>(
      N,
      atom.potential_per_atom.data(),
      atom.mass.data(),
      atom.velocity_per_atom.data(),
      atom.velocity_per_atom.data() + N,
      atom.velocity_per_atom.data() + 2 * N,
      values,
      values + N,
      values + N * 2);
    GPU_CHECK_KERNEL

    find_group_sum<3><<<Ng, 256, 0, stream>>>(size, offset_in_group, contents, N, values, sum);
    GPU_CHECK_KERNEL
    sum += Ng * 3;
  }
  if (compute_momentum) {
    find_per_atom_momentum<<<(N - 1) / 256 + 1, 256, 0, stream>>>(
      N,
      atom.mass.data(),
      atom.velocity_per_atom.data(),
      atom.velocity_per_atom.data() + N,
      atom.velocity_per_atom.data() + 2 * N,
      values,
      values + N,
      values + N * 2);
    GPU_CHECK_KERNEL

    find_group_sum<3><<<Ng, 256, 0, stream>>>(size, offset_in_group, contents, N, values, sum);
    GPU_CHECK_KERNEL
  }
}

void Compute::end_of_step(
  const int,
  const int step,
  const double,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box&,
  GPU_Vector<double>&,
  Force&)
{
  if (number_of_scalars_ == 0)
    return;

  const Group& selected = group[grouping_method];
  for (auto local_atoms : get_local_atoms(atom))
    if (local_atoms.atom.number_of_atoms)
      sample(
        local_atoms.atom,
        local_atoms.group(group, grouping_method),
        work_[local_atoms.index],
        sums_[local_atoms.index],
        local_atoms.stream);
  accumulate_locals(sums_, cpu_group_sum_ave_.data(), selected.number * number_of_scalars_);

  if (((step + 1) / sample_interval) % output_interval == 0) {
    if (integrate.get_type() == EnsembleType::HEAT_HYBRID) {
      const auto& energy = integrate.get_energy_transferred_n();
      output_results(selected, energy.data(), energy.size());
    } else {
      output_results(selected, integrate.read_energy_transferred(atom), 2);
    }
    std::fill(cpu_group_sum_ave_.begin(), cpu_group_sum_ave_.end(), 0.0);
  }
}

void Compute::output_results(const Group& group, const double* energy, int num_thermostats)
{
  const int Ng = group.number;
  const int virial_start = compute_temperature + compute_potential + 3 * compute_force;
  for (int n = 0; n < number_of_scalars_; ++n) {
    int column = n;
    if (compute_virial && n >= virial_start && n < virial_start + 9)
      column = virial_start + VIRIAL_ROW_MAJOR[n - virial_start];
    const int offset = column * Ng;
    for (int k = 0; k < Ng; k++) {
      double tmp = cpu_group_sum_ave_[k + offset] / output_interval;
      if (compute_temperature && n == 0) {
        if (temperature_dof_.empty())
          tmp /= group.cpu_size[k];
        else
          tmp = temperature_dof_[k] ? tmp * DIM / temperature_dof_[k] : 0.0;
      }
      fprintf(fid_, "%15.6e", tmp);
    }
  }

  if (compute_temperature) {
    for (int i = 0; i < num_thermostats; i++) {
      fprintf(fid_, "%15.6e", energy[i]);
    }
  }

  fprintf(fid_, "\n");
  fflush(fid_);
}

Compute::Compute(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  parse(tokens, group);
  action_name = "compute";
}

void Compute::parse(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  printf("Compute space and/or time average of:\n");
  const int num_param = tokens.size();
  if (num_param < 5) {
    PRINT_INPUT_ERROR("compute should have at least 4 parameters.");
  }

  if (!is_valid_int(tokens[1], &grouping_method)) {
    PRINT_INPUT_ERROR("grouping method of compute should be integer.");
  }
  if (grouping_method < 0) {
    PRINT_INPUT_ERROR("grouping method should >= 0.");
  }
  if (static_cast<size_t>(grouping_method) >= group.size()) {
    PRINT_INPUT_ERROR("grouping method exceeds the bound.");
  }

  if (!is_valid_int(tokens[2], &sample_interval)) {
    PRINT_INPUT_ERROR("sampling interval of compute should be integer.");
  }
  if (sample_interval <= 0) {
    PRINT_INPUT_ERROR("sampling interval of compute should > 0.");
  }

  if (!is_valid_int(tokens[3], &output_interval)) {
    PRINT_INPUT_ERROR("output interval of compute should be integer.");
  }
  if (output_interval <= 0) {
    PRINT_INPUT_ERROR("output interval of compute should > 0.");
  }

  for (int k = 0; k < num_param - 4; ++k) {
    if (tokens[k + 4] == "temperature") {
      compute_temperature = 1;
      printf("    temperature\n");
    } else if (tokens[k + 4] == "potential") {
      compute_potential = 1;
      printf("    potential energy\n");
    } else if (tokens[k + 4] == "force") {
      compute_force = 1;
      printf("    force\n");
    } else if (tokens[k + 4] == "virial") {
      compute_virial = 1;
      printf("    virial\n");
    } else if (tokens[k + 4] == "jp") {
      compute_jp = 1;
      printf("    potential part of heat current\n");
    } else if (tokens[k + 4] == "jk") {
      compute_jk = 1;
      printf("    kinetic part of heat current\n");
    } else if (tokens[k + 4] == "momentum") {
      compute_momentum = 1;
      printf("    momentum\n");
    } else {
      PRINT_INPUT_ERROR("Invalid property for compute.");
    }
  }

  printf("    using grouping method %d.\n", grouping_method);
  printf("    with sampling interval %d.\n", sample_interval);
  printf("    and output interval %d.\n", output_interval);
}
