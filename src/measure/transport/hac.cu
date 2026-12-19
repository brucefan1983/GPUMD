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
Calculate the heat current autocorrelation (HAC) function.

Major contributors:
  Zheyong Fan: Initial implementation.
  Alexander J. Gabourie: Averaging over all available time origins.
------------------------------------------------------------------------------*/

#include "compute_heat.cuh"
#include "hac.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <vector>

#define NUM_OF_HEAT_COMPONENTS 5
#define DIM 3

// Allocate memory for recording heat current data
void HAC::pre_run(
  const int number_of_steps,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  Force&)
{
  if (compute) {
    int number_of_frames = number_of_steps / sample_interval;
    if (Nc > number_of_frames) {
      PRINT_INPUT_ERROR(
        "The number of HAC correlation steps should not exceed the number of sampled frames.\n");
    }
    heat_all_.initialize(multigpu_, NUM_OF_HEAT_COMPONENTS * number_of_frames);
    if (!multigpu_) {
      atom.heat_per_atom.resize(atom.number_of_atoms * 5);
    }
  }
}

// sum up the per-atom heat current to get the total heat current
static __global__ void
gpu_sum_heat(const int N, const int Nd, const int nd, const double* g_heat, double* g_heat_all)
{
  // <<<NUM_OF_HEAT_COMPONENTS, 1024>>>
  const int tid = threadIdx.x;
  const int number_of_batches = (N - 1) / 1024 + 1;

  __shared__ double s_data[1024];
  s_data[tid] = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < N) {
      s_data[tid] += g_heat[n + N * blockIdx.x];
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
    g_heat_all[nd + Nd * blockIdx.x] = s_data[0];
  }
}

// sample heat current data for HAC calculations.
void HAC::end_of_step(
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
  for (int p = 0; p < heat_all_.count(); ++p) {
    gpu_detail::Device_Guard guard(heat_all_[p].device_id(), multigpu_ != nullptr);
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    if (local.number_of_atoms > 0) {
      compute_heat(local.virial_per_atom, local.velocity_per_atom, local.heat_per_atom);
    }
    gpu_sum_heat<<<NUM_OF_HEAT_COMPONENTS, 1024>>>(
      local.number_of_atoms, Nd, nd, local.heat_per_atom.data(), heat_all_[p].data());
    GPU_CHECK_KERNEL
  }
}

// Calculate the Heat current Auto-Correlation function (HAC)
static __global__ void gpu_find_hac(const int Nc, const int Nd, const double* g_heat, double* g_hac)
{
  //<<<Nc, 128>>>

  __shared__ double s_hac_xi[128];
  __shared__ double s_hac_xo[128];
  __shared__ double s_hac_yi[128];
  __shared__ double s_hac_yo[128];
  __shared__ double s_hac_z[128];

  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_batches = (Nd - 1) / 128 + 1;
  int number_of_data = Nd - bid;

  s_hac_xi[tid] = 0.0;
  s_hac_xo[tid] = 0.0;
  s_hac_yi[tid] = 0.0;
  s_hac_yo[tid] = 0.0;
  s_hac_z[tid] = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int index = tid + batch * 128;
    if (index + bid < Nd) {
      s_hac_xi[tid] += g_heat[index + Nd * 0] * g_heat[index + bid + Nd * 0] +
                       g_heat[index + Nd * 0] * g_heat[index + bid + Nd * 1];
      s_hac_xo[tid] += g_heat[index + Nd * 1] * g_heat[index + bid + Nd * 1] +
                       g_heat[index + Nd * 1] * g_heat[index + bid + Nd * 0];
      s_hac_yi[tid] += g_heat[index + Nd * 2] * g_heat[index + bid + Nd * 2] +
                       g_heat[index + Nd * 2] * g_heat[index + bid + Nd * 3];
      s_hac_yo[tid] += g_heat[index + Nd * 3] * g_heat[index + bid + Nd * 3] +
                       g_heat[index + Nd * 3] * g_heat[index + bid + Nd * 2];
      s_hac_z[tid] += g_heat[index + Nd * 4] * g_heat[index + bid + Nd * 4];
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_hac_xi[tid] += s_hac_xi[tid + offset];
      s_hac_xo[tid] += s_hac_xo[tid + offset];
      s_hac_yi[tid] += s_hac_yi[tid + offset];
      s_hac_yo[tid] += s_hac_yo[tid + offset];
      s_hac_z[tid] += s_hac_z[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_hac[bid + Nc * 0] = s_hac_xi[0] / number_of_data;
    g_hac[bid + Nc * 1] = s_hac_xo[0] / number_of_data;
    g_hac[bid + Nc * 2] = s_hac_yi[0] / number_of_data;
    g_hac[bid + Nc * 3] = s_hac_yo[0] / number_of_data;
    g_hac[bid + Nc * 4] = s_hac_z[0] / number_of_data;
  }
}

// Calculate the Running Thermal Conductivity (RTC) from the HAC
static void find_rtc(const int Nc, const double factor, const double* hac, double* rtc)
{
  for (int k = 0; k < NUM_OF_HEAT_COMPONENTS; k++) {
    for (int nc = 1; nc < Nc; nc++) {
      const int index = Nc * k + nc;
      rtc[index] = rtc[index - 1] + (hac[index - 1] + hac[index]) * factor;
    }
  }
}

// Calculate HAC (heat current auto-correlation function)
// and RTC (running thermal conductivity)
void HAC::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom&, Box& box)
{
  if (!compute)
    return;
  print_line_1();
  printf("Start to calculate HAC and related quantities.\n");

  const int Nd = number_of_steps / sample_interval;
  const double dt = time_step * sample_interval;
  const double dt_in_ps = dt * TIME_UNIT_CONVERSION / 1000.0; // ps

  // major data
  std::vector<double> rtc(Nc * NUM_OF_HEAT_COMPONENTS, 0.0);
  GPU_Vector<double> hac_gpu(Nc * NUM_OF_HEAT_COMPONENTS);
  std::vector<double> hac_cpu(Nc * NUM_OF_HEAT_COMPONENTS);

  double* heat = heat_all_.merge();
  // Here, the block size is fixed to 128, which is a good choice
  gpu_find_hac<<<Nc, 128>>>(Nc, Nd, heat, hac_gpu.data());
  GPU_CHECK_KERNEL

  hac_gpu.copy_to_host(hac_cpu.data());

  const double temperature = integrate.get_temperature2();
  double factor = dt * 0.5 / (K_B * temperature * temperature * box.get_volume());
  factor *= KAPPA_UNIT_CONVERSION;

  find_rtc(Nc, factor, hac_cpu.data(), rtc.data());

  FILE* fid = fopen("hac.out", "a");
  const int number_of_output_data = Nc / output_interval;
  for (int nd = 0; nd < number_of_output_data; nd++) {
    const int nc = nd * output_interval;
    double hac_ave[NUM_OF_HEAT_COMPONENTS] = {0.0};
    double rtc_ave[NUM_OF_HEAT_COMPONENTS] = {0.0};
    for (int k = 0; k < NUM_OF_HEAT_COMPONENTS; k++) {
      for (int m = 0; m < output_interval; m++) {
        const int count = Nc * k + nc + m;
        hac_ave[k] += hac_cpu[count];
        rtc_ave[k] += rtc[count];
      }
    }
    for (int m = 0; m < NUM_OF_HEAT_COMPONENTS; m++) {
      hac_ave[m] /= output_interval;
      rtc_ave[m] /= output_interval;
    }
    fprintf(fid, "%25.15e", (nc + output_interval * 0.5) * dt_in_ps);
    for (int m = 0; m < NUM_OF_HEAT_COMPONENTS; m++) {
      fprintf(fid, "%25.15e", hac_ave[m]);
    }
    for (int m = 0; m < NUM_OF_HEAT_COMPONENTS; m++) {
      fprintf(fid, "%25.15e", rtc_ave[m]);
    }
    fprintf(fid, "\n");
  }
  fflush(fid);
  fclose(fid);

  printf("HAC and related quantities are calculated.\n");
  print_line_2();

  compute = 0;
}

void HAC::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  compute = 1;

  printf("Compute HAC.\n");

  if (num_param != 4) {
    PRINT_INPUT_ERROR("compute_hac should have 3 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &sample_interval)) {
    PRINT_INPUT_ERROR("sample interval for HAC should be an integer number.\n");
  }
  if (sample_interval <= 0) {
    PRINT_INPUT_ERROR("sample interval for HAC should be positive.\n");
  }
  printf("    sample interval is %d.\n", sample_interval);

  if (!is_valid_int(tokens[2], &Nc)) {
    PRINT_INPUT_ERROR("Nc for HAC should be an integer number.\n");
  }
  if (Nc <= 0) {
    PRINT_INPUT_ERROR("Nc for HAC should be positive.\n");
  }
  printf("    Nc is %d\n", Nc);

  if (!is_valid_int(tokens[3], &output_interval)) {
    PRINT_INPUT_ERROR("output_interval for HAC should be an integer number.\n");
  }
  if (output_interval <= 0) {
    PRINT_INPUT_ERROR("output_interval for HAC should be positive.\n");
  }
  printf("    output_interval is %d\n", output_interval);
}

HAC::HAC(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "compute_hac";
}
