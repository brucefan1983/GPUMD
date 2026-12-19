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
Calculate the stress autocorrelation function and viscosity.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "viscosity.cuh"
#include <vector>

#define NUM_OF_COMPONENTS 9

void Viscosity::pre_run(
  const int number_of_steps, const double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&)
{
  if (compute) {
    int number_of_frames = number_of_steps / sample_interval;
    if (Nc > number_of_frames) {
      PRINT_INPUT_ERROR("The number of viscosity correlation steps should not exceed the number of "
                        "sampled frames.\n");
    }
    stress_all_.initialize(multigpu_, NUM_OF_COMPONENTS * number_of_frames);
  }
}

static __global__ void gpu_sum_stress(
  const int N,
  const int Nd,
  const int nd,
  const double* g_mass,
  const double* g_velocity,
  const double* g_virial,
  double* g_stress_all)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int number_of_rounds = (N - 1) / 1024 + 1;

  __shared__ double s_data[1024];
  s_data[tid] = 0.0;

  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = tid + round * 1024;
    if (n < N) {
      // the virial tensor:
      // xx xy xz    0 3 4
      // yx yy yz    6 1 5
      // zx zy zz    7 8 2
      int a[NUM_OF_COMPONENTS] = {0, 1, 2, 0, 0, 1, 1, 2, 2};
      int b[NUM_OF_COMPONENTS] = {0, 1, 2, 1, 2, 2, 0, 0, 1};
      s_data[tid] += g_mass[n] * g_velocity[n + N * a[bid]] * g_velocity[n + N * b[bid]] +
                     g_virial[n + N * blockIdx.x];
    }
  }

  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    g_stress_all[nd + Nd * blockIdx.x] = s_data[0];
  }
}

void Viscosity::end_of_step(
  const int number_of_steps,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  GPU_Vector<double>&,
  Force&)
{
  if (!compute)
    return;
  if ((step + 1) % sample_interval != 0)
    return;

  int nd = (step + 1) / sample_interval - 1;
  int Nd = number_of_steps / sample_interval;
  for (int p = 0; p < stress_all_.count(); ++p) {
    gpu_detail::Device_Guard guard(stress_all_[p].device_id(), multigpu_ != nullptr);
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    gpu_sum_stress<<<NUM_OF_COMPONENTS, 1024>>>(
      local.number_of_atoms,
      Nd,
      nd,
      local.mass.data(),
      local.velocity_per_atom.data(),
      local.virial_per_atom.data(),
      stress_all_[p].data());
    GPU_CHECK_KERNEL
  }
}

static __global__ void gpu_correct_stress(const int Nd, double* g_stress_all)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int number_of_rounds = (Nd - 1) / 1024 + 1;

  __shared__ double s_data[1024];
  s_data[tid] = 0.0;

  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = tid + round * 1024;
    if (n < Nd) {
      s_data[tid] += g_stress_all[n + bid * Nd];
    }
  }

  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }

  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = tid + round * 1024;
    if (n < Nd) {
      g_stress_all[n + bid * Nd] -= s_data[0] / Nd;
    }
  }
}

static __global__ void
gpu_find_correlation(const int Nc, const int Nd, const double* g_stress, double* g_correlation)
{
  __shared__ double s_correlation[NUM_OF_COMPONENTS][128];

  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_rounds = (Nd - 1) / 128 + 1;
  int number_of_data = Nd - bid;

  for (int k = 0; k < NUM_OF_COMPONENTS; ++k) {
    s_correlation[k][tid] = 0.0;
  }

  for (int round = 0; round < number_of_rounds; ++round) {
    int index = tid + round * 128;
    if (index + bid < Nd) {
      for (int k = 0; k < NUM_OF_COMPONENTS; ++k) {
        s_correlation[k][tid] += g_stress[index + Nd * k] * g_stress[index + bid + Nd * k];
      }
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int k = 0; k < NUM_OF_COMPONENTS; ++k) {
        s_correlation[k][tid] += s_correlation[k][tid + offset];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    for (int k = 0; k < NUM_OF_COMPONENTS; ++k) {
      g_correlation[bid + Nc * k] = s_correlation[k][0] / number_of_data;
    }
  }
}

static void
find_viscosity(const int Nc, const double factor, const double* correlation, double* viscosity)
{
  for (int k = 0; k < NUM_OF_COMPONENTS; k++) {
    for (int nc = 1; nc < Nc; nc++) {
      const int index = Nc * k + nc;
      viscosity[index] =
        viscosity[index - 1] + (correlation[index - 1] + correlation[index]) * factor;
    }
  }
}

void Viscosity::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box)
{
  if (!compute)
    return;
  print_line_1();
  printf("Start to calculate viscosity.\n");

  const int Nd = number_of_steps / sample_interval;
  const double dt = time_step * sample_interval;
  const double dt_in_ps = dt * TIME_UNIT_CONVERSION / 1000.0; // ps

  std::vector<double> viscosity(Nc * NUM_OF_COMPONENTS, 0.0);
  GPU_Vector<double> correlation_gpu(Nc * NUM_OF_COMPONENTS);
  std::vector<double> correlation_cpu(Nc * NUM_OF_COMPONENTS);

  double* stress = stress_all_.merge();
  gpu_correct_stress<<<NUM_OF_COMPONENTS, 1024>>>(Nd, stress);
  GPU_CHECK_KERNEL
  gpu_find_correlation<<<Nc, 128>>>(Nc, Nd, stress, correlation_gpu.data());
  GPU_CHECK_KERNEL

  correlation_gpu.copy_to_host(correlation_cpu.data());

  double factor = dt * 0.5 / (K_B * integrate.get_temperature2() * box.get_volume());
  factor *= PRESSURE_UNIT_CONVERSION * TIME_UNIT_CONVERSION * 1.0e-6; // Pa s

  find_viscosity(Nc, factor, correlation_cpu.data(), viscosity.data());

  FILE* fid = fopen("viscosity.out", "a");
  fprintf(fid, "# compute_viscosity %d %d\n", sample_interval, Nc);
  fprintf(fid, "# format_version 1\n");
  fprintf(fid, "# num_atoms %d\n", atom.number_of_atoms);
  fprintf(
    fid,
    "# cell %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e\n",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);
  fprintf(fid, "# dt_output %.10e ps\n", dt_in_ps);
  fprintf(
    fid,
    "# columns time_ps"
    " sacf_xx sacf_yy sacf_zz sacf_xy sacf_xz sacf_yz sacf_yx sacf_zx sacf_zy"
    " visc_xx visc_yy visc_zz visc_xy visc_xz visc_yz visc_yx visc_zx visc_zy\n");
  for (int nc = 0; nc < Nc; nc++) {
    fprintf(fid, "%25.15e", nc * dt_in_ps);
    for (int m = 0; m < NUM_OF_COMPONENTS; m++) {
      fprintf(fid, "%25.15e", correlation_cpu[Nc * m + nc]);
    }
    for (int m = 0; m < NUM_OF_COMPONENTS; m++) {
      fprintf(fid, "%25.15e", viscosity[Nc * m + nc]);
    }
    fprintf(fid, "\n");
  }
  fflush(fid);
  fclose(fid);

  printf("Viscosity is calculated.\n");
  print_line_2();

  compute = 0;
}

Viscosity::Viscosity(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "compute_viscosity";
}

void Viscosity::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  compute = 1;

  printf("Compute Viscosity.\n");

  if (num_param != 3) {
    PRINT_INPUT_ERROR("compute_viscosity should have 2 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &sample_interval)) {
    PRINT_INPUT_ERROR("sample interval for viscosity should be an integer number.\n");
  }
  if (sample_interval <= 0) {
    PRINT_INPUT_ERROR("sample interval for viscosity should be positive.\n");
  }
  printf("    sample interval is %d.\n", sample_interval);

  if (!is_valid_int(tokens[2], &Nc)) {
    PRINT_INPUT_ERROR("Nc for viscosity should be an integer number.\n");
  }
  if (Nc <= 0) {
    PRINT_INPUT_ERROR("Nc for viscosity should be positive.\n");
  }
  printf("    Nc is %d\n", Nc);
}
