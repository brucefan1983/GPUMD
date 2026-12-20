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

/*-----------------------------------------------------------------------------------------------100
Calculate the time derivative of the polarization of the system and output to dpdt.out

Major contributors:
  Zheyong Fan: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "compute_dpdt.cuh"
#include "force/force.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <vector>

namespace
{

void __global__ gpu_compute_dpdt(
  const int num_atoms,
  const float* g_bec,
  const double* g_vx,
  const double* g_vy,
  const double* g_vz,
  float* g_dpdt_x,
  float* g_dpdt_y,
  float* g_dpdt_z)
{
  const int atom_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom_id < num_atoms) {
    float bec[9] = {0.0f};
    for (int d = 0; d < 9; ++d) {
      bec[d] = g_bec[atom_id + d * num_atoms];
    }
    const float vx = g_vx[atom_id];
    const float vy = g_vy[atom_id];
    const float vz = g_vz[atom_id];
    g_dpdt_x[atom_id] = bec[0] * vx + bec[1] * vy + bec[2] * vz;
    g_dpdt_y[atom_id] = bec[3] * vx + bec[4] * vy + bec[5] * vz;
    g_dpdt_z[atom_id] = bec[6] * vx + bec[7] * vy + bec[8] * vz;
  }
}

void __global__ gpu_sum_dpdt(const int N, const float* g_dpdt_per_atom, float* g_dpdt)
{
  const int tid = threadIdx.x;
  const int number_of_batches = (N - 1) / 1024 + 1;

  __shared__ float s_data[1024];
  s_data[tid] = 0.0f;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < N) {
      s_data[tid] += g_dpdt_per_atom[n + N * blockIdx.x];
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
    g_dpdt[blockIdx.x] = s_data[0];
  }
}

} // namespace

void Compute_dpdt::pre_run(
  const int, const double time_step, Integrate&, std::vector<Group>&, Atom& atom, Box& box, Force&)
{
  fid_ = fopen("dpdt.out", "a");
  fprintf(fid_, "# compute_dpdt %d\n", sample_interval);
  fprintf(fid_, "# format_version 1\n");
  fprintf(fid_, "# num_atoms %d\n", atom.number_of_atoms);
  fprintf(
    fid_,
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
  fprintf(fid_, "# dt_output %.10e fs\n", time_step * sample_interval * TIME_UNIT_CONVERSION);
  fprintf(fid_, "# columns time_fs dpdt_x dpdt_y dpdt_z P_x P_y P_z\n");
  workspace_.resize(multigpu_ ? multigpu_->number_of_partitions() : 1);
  cpu_dpdt_total_.resize(3);
  p_integral_[0] = 0.0;
  p_integral_[1] = 0.0;
  p_integral_[2] = 0.0;
  p_integral_time_ = 0.0;
  p_integral_dt_ = time_step * sample_interval;
}

void Compute_dpdt::end_of_step(
  const int,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  GPU_Vector<double>&,
  Force& force)
{
  if ((step + 1) % sample_interval != 0)
    return;

  cpu_dpdt_total_.assign(3, 0.0f);
  for (size_t p = 0; p < workspace_.size(); ++p) {
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    const int N = local.number_of_atoms;
    if (!N)
      continue;
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    const auto stream = multigpu_ ? multigpu_->stream(p) : nullptr;
    auto& work = workspace_[p];
    if (work.per_atom.size() < 3 * size_t(N))
      work.per_atom.resize(3 * size_t(N));
    if (!work.total.size())
      work.total.resize(3);
    const auto& bec = multigpu_ ? local.model_bec : force.get_potential(0).get_bec_reference();
    gpu_compute_dpdt<<<(N - 1) / 64 + 1, 64, 0, stream>>>(
      N,
      bec.data(),
      local.velocity_per_atom.data(),
      local.velocity_per_atom.data() + N,
      local.velocity_per_atom.data() + N * 2,
      work.per_atom.data(),
      work.per_atom.data() + N,
      work.per_atom.data() + N * 2);
    GPU_CHECK_KERNEL

    gpu_sum_dpdt<<<3, 1024, 0, stream>>>(N, work.per_atom.data(), work.total.data());
    GPU_CHECK_KERNEL
    if (multigpu_)
      CHECK(gpuStreamSynchronize(stream));
    float total[3];
    work.total.copy_to_host(total);
    for (int d = 0; d < 3; ++d)
      cpu_dpdt_total_[d] += total[d];
  }

  p_integral_time_ += p_integral_dt_ * TIME_UNIT_CONVERSION;
  for (int d = 0; d < 3; ++d) {
    p_integral_[d] += cpu_dpdt_total_[d] * p_integral_dt_; //  e A
    cpu_dpdt_total_[d] /= TIME_UNIT_CONVERSION;            // e A / fs
  }
  fprintf(
    fid_,
    "%15.8e %g %g %g %g %g %g\n",
    p_integral_time_,
    cpu_dpdt_total_[0],
    cpu_dpdt_total_[1],
    cpu_dpdt_total_[2],
    p_integral_[0],
    p_integral_[1],
    p_integral_[2]);
  fflush(fid_);
}

void Compute_dpdt::post_run(const int, const double, Integrate&, Atom&, Box&) { fclose(fid_); }

void Compute_dpdt::parse(const std::vector<std::string>& tokens, bool is_nep_charge)
{
  const int num_param = tokens.size();
  printf("Compute dp/dt.\n");

  if (!is_nep_charge) {
    PRINT_INPUT_ERROR("cannot use compute_dpdt for a non-NEP-Charge model.\n");
  }

  if (num_param != 2) {
    PRINT_INPUT_ERROR("compute_dpdt should have 1 parameter.\n");
  }

  if (!is_valid_int(tokens[1], &sample_interval)) {
    PRINT_INPUT_ERROR("sample interval for compute_dpdt should be an integer number.\n");
  }
  if (sample_interval <= 0) {
    PRINT_INPUT_ERROR("sample interval for compute_dpdt should be positive.\n");
  }
  printf("    sample interval is %d.\n", sample_interval);
}

Compute_dpdt::Compute_dpdt(const std::vector<std::string>& tokens, bool is_nep_charge)
{
  parse(tokens, is_nep_charge);
  action_name = "compute_dpdt";
}
