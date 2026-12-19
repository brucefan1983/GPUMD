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
  Shuning Pan: Initial implementation.
  Zheyong Fan: Corrected shock profiles for noninteger bin widths.
------------------------------------------------------------------------------*/

#include "dump_shock_nemd.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{
static __global__ void gpu_com(
  int N,
  int bins,
  double bin_size,
  double* g_mass,
  double* g_x,
  double* g_vx,
  double* g_vy,
  double* g_vz,
  double* com_vx_data,
  double* com_vy_data,
  double* com_vz_data,
  double* density_data)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double mass, vx, vy, vz;
  if (i < N) {
    const int bin = static_cast<int>(g_x[i] / bin_size);
    if (bin < 0 || bin >= bins)
      return;
    mass = g_mass[i];
    vx = g_vx[i];
    vy = g_vy[i];
    vz = g_vz[i];
    atomicAdd(&com_vx_data[bin], vx * mass);
    atomicAdd(&com_vy_data[bin], vy * mass);
    atomicAdd(&com_vz_data[bin], vz * mass);
    atomicAdd(&density_data[bin], mass);
  }
}

static __global__ void gpu_calc1(
  int bins, double* com_vx_data, double* com_vy_data, double* com_vz_data, double* density_data)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if ((i < bins) && (density_data[i] > 1e-5)) {
    com_vx_data[i] /= density_data[i];
    com_vy_data[i] /= density_data[i];
    com_vz_data[i] /= density_data[i];
  }
}

static __global__ void gpu_thermo(
  int N,
  int bins,
  double bin_size,
  double* g_x,
  double* g_mass,
  double* g_vx,
  double* g_vy,
  double* g_vz,
  double* g_pxx,
  double* g_pyy,
  double* g_pzz,
  double* temp_data,
  double* com_vx_data,
  double* com_vy_data,
  double* com_vz_data,
  double* pxx_data,
  double* pyy_data,
  double* pzz_data,
  double* number_data)
{
  double mass, vx, vy, vz;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const int bin = static_cast<int>(g_x[i] / bin_size);
    if (bin < 0 || bin >= bins)
      return;
    mass = g_mass[i];
    vx = g_vx[i] - com_vx_data[bin];
    vy = g_vy[i] - com_vy_data[bin];
    vz = g_vz[i] - com_vz_data[bin];
    atomicAdd(&temp_data[bin], (vx * vx + vy * vy + vz * vz) * mass);
    atomicAdd(&pxx_data[bin], g_pxx[i] + vx * vx * mass);
    atomicAdd(&pyy_data[bin], g_pyy[i] + vy * vy * mass);
    atomicAdd(&pzz_data[bin], g_pzz[i] + vz * vz * mass);
    atomicAdd(&number_data[bin], 1);
  }
}

static __global__ void gpu_calc2(
  int bins,
  double slice_volume,
  double* temp_data,
  double* pxx_data,
  double* pyy_data,
  double* pzz_data,
  double* density_data,
  double* number_data)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < bins) {
    // if there are too few atoms, stop calculating temperature
    if (number_data[i] >= 20)
      temp_data[i] /= 3 * number_data[i] * K_B;
    pxx_data[i] = pxx_data[i] / slice_volume * 1.602177e+2;
    pyy_data[i] = pyy_data[i] / slice_volume * 1.602177e+2;
    pzz_data[i] = pzz_data[i] / slice_volume * 1.602177e+2;
    density_data[i] /= slice_volume;
  }
}

void write_to_file(FILE* file, const double* array, int n)
{
  for (int i = 0; i < n; i++)
    fprintf(file, "%f ", array[i]);
  fprintf(file, "\n");
  fflush(file);
}

} // namespace

Dump_Shock_NEMD::Dump_Shock_NEMD(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "dump_shock_nemd";
}

void Dump_Shock_NEMD::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  dump_ = true;

  printf("Dump spatial histogram thermo information for piston shock wave simulation, ");
  bool interval_seen = false;
  bool bin_size_seen = false;
  int i = 1;
  while (i < num_param) {
    if (tokens[i] == "interval") {
      if (interval_seen) {
        PRINT_INPUT_ERROR("Option 'interval' is specified more than once in dump_shock_nemd.\n");
      }
      if (i + 1 >= num_param) {
        PRINT_INPUT_ERROR("A value is required for option 'interval' in dump_shock_nemd.\n");
      }
      if (!is_valid_int(tokens[i + 1], &dump_interval_)) {
        PRINT_INPUT_ERROR("Dump interval should be an integer.\n");
      }
      if (dump_interval_ <= 0) {
        PRINT_INPUT_ERROR("Dump interval should be positive.\n");
      }
      interval_seen = true;
      i += 2;
    } else if (tokens[i] == "bin_size") {
      if (bin_size_seen) {
        PRINT_INPUT_ERROR("Option 'bin_size' is specified more than once in dump_shock_nemd.\n");
      }
      if (i + 1 >= num_param) {
        PRINT_INPUT_ERROR("A value is required for option 'bin_size' in dump_shock_nemd.\n");
      }
      if (!is_valid_real(tokens[i + 1], &bin_size_)) {
        PRINT_INPUT_ERROR("Bin size should be a real number.\n");
      }
      if (bin_size_ <= 0.0) {
        PRINT_INPUT_ERROR("Bin size should be positive.\n");
      }
      bin_size_seen = true;
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Unknown keyword in dump_shock_nemd.\n");
    }
  }
  if (!interval_seen) {
    PRINT_INPUT_ERROR("dump_shock_nemd requires option 'interval'.\n");
  }
  printf("every %d steps with a bin size of %g A.\n", dump_interval_, bin_size_);
}

void Dump_Shock_NEMD::pre_run(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box& box, Force&)
{
  if (!dump_)
    return;

  n_ = atom.number_of_atoms;
  bins_ = static_cast<int>(box.cpu_h[direction_ * 4] / bin_size_) + 1;
  if (n_ < bins_)
    PRINT_INPUT_ERROR("Too few atoms!");
  for (int i = 0; i < 3; i++)
    if (i != direction_)
      slice_vol_ *= box.cpu_h[i * 4]; // create vectors to store hist
  slice_vol_ *= bin_size_;

  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  momentum_.resize(count);
  properties_.resize(count);
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : atom.mass.device_id());
    momentum_[p].resize(size_t(bins_) * 4);
    properties_[p].resize(size_t(bins_) * 5);
  }
  cpu_temp_.resize(bins_);
  cpu_pxx_.resize(bins_);
  cpu_pyy_.resize(bins_);
  cpu_pzz_.resize(bins_);
  cpu_density_.resize(bins_);
  cpu_com_vx_.resize(bins_);

  temp_file_ = my_fopen("temperature_hist.txt", "w");
  pxx_file_ = my_fopen("pxx_hist.txt", "w");
  pyy_file_ = my_fopen("pyy_hist.txt", "w");
  pzz_file_ = my_fopen("pzz_hist.txt", "w");
  density_file_ = my_fopen("density_hist.txt", "w");
  com_vx_file_ = my_fopen("vp_hist.txt", "w");
}

void Dump_Shock_NEMD::reduce_profile(std::vector<GPU_Vector<double>>& profile, bool broadcast)
{
  if (!multigpu_)
    return;

  std::vector<double> sum(profile[0].size(), 0.0);
  std::vector<double> local(sum.size());
  for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
    gpu_detail::Device_Guard guard(multigpu_->device_id(p));
    CHECK(gpuStreamSynchronize(multigpu_->stream(p)));
    profile[p].copy_to_host(local.data());
    for (size_t i = 0; i < sum.size(); ++i)
      sum[i] += local[i];
  }
  const int count = broadcast ? multigpu_->number_of_partitions() : 1;
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(multigpu_->device_id(p));
    profile[p].copy_from_host(sum.data());
    CHECK(gpuStreamSynchronize(nullptr));
  }
}

void Dump_Shock_NEMD::end_of_step(
  const int,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  GPU_Vector<double>&,
  Force&)
{
  if (!dump_ || (step + 1) % dump_interval_ != 0)
    return;

  const int count = momentum_.size();
  const size_t bins = bins_;
  for (int p = 0; p < count; ++p) {
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    gpu_detail::Device_Guard guard(momentum_[p].device_id());
    gpuStream_t stream = multigpu_ ? multigpu_->stream(p) : nullptr;
    momentum_[p].fill_async(0.0, stream);
    const int n = local.number_of_atoms;
    if (n == 0)
      continue;
    double* data = momentum_[p].data();
    gpu_com<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
      n,
      bins_,
      bin_size_,
      local.mass.data(),
      local.position_per_atom.data() + direction_ * n,
      local.velocity_per_atom.data(),
      local.velocity_per_atom.data() + n,
      local.velocity_per_atom.data() + 2 * n,
      data,
      data + bins,
      data + 2 * bins,
      data + 3 * bins);
    GPU_CHECK_KERNEL
  }
  reduce_profile(momentum_, true);
  for (int p = 0; p < count; ++p) {
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    gpu_detail::Device_Guard guard(properties_[p].device_id());
    gpuStream_t stream = multigpu_ ? multigpu_->stream(p) : nullptr;
    double* com = momentum_[p].data();
    gpu_calc1<<<(bins_ - 1) / 128 + 1, 128, 0, stream>>>(
      bins_, com, com + bins, com + 2 * bins, com + 3 * bins);
    GPU_CHECK_KERNEL
    properties_[p].fill_async(0.0, stream);
    const int n = local.number_of_atoms;
    if (n == 0)
      continue;
    double* data = properties_[p].data();
    gpu_thermo<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
      n,
      bins_,
      bin_size_,
      local.position_per_atom.data() + direction_ * n,
      local.mass.data(),
      local.velocity_per_atom.data(),
      local.velocity_per_atom.data() + n,
      local.velocity_per_atom.data() + 2 * n,
      local.virial_per_atom.data(),
      local.virial_per_atom.data() + n,
      local.virial_per_atom.data() + 2 * n,
      data,
      com,
      com + bins,
      com + 2 * bins,
      data + bins,
      data + 2 * bins,
      data + 3 * bins,
      data + 4 * bins);
    GPU_CHECK_KERNEL
  }
  reduce_profile(properties_, false);
  gpu_detail::Device_Guard guard(properties_[0].device_id());
  double* data = properties_[0].data();
  gpu_calc2<<<(bins_ - 1) / 128 + 1, 128>>>(
    bins_,
    slice_vol_,
    data,
    data + bins,
    data + 2 * bins,
    data + 3 * bins,
    momentum_[0].data() + 3 * bins,
    data + 4 * bins);
  GPU_CHECK_KERNEL
  properties_[0].copy_to_host(cpu_temp_.data(), bins);
  properties_[0].copy_to_host(cpu_pxx_.data(), bins, bins);
  properties_[0].copy_to_host(cpu_pyy_.data(), bins, 2 * bins);
  properties_[0].copy_to_host(cpu_pzz_.data(), bins, 3 * bins);
  momentum_[0].copy_to_host(cpu_density_.data(), bins, 3 * bins);
  momentum_[0].copy_to_host(cpu_com_vx_.data(), bins);
  // write to file
  for (int i = 0; i < bins_; i++) {
    cpu_com_vx_[i] /= 0.01 * TIME_UNIT_CONVERSION; // to km/s
    cpu_density_[i] *= 1.660538921;                // to g/cm3
  }
  write_to_file(temp_file_, cpu_temp_.data(), bins_);
  write_to_file(pxx_file_, cpu_pxx_.data(), bins_);
  write_to_file(pyy_file_, cpu_pyy_.data(), bins_);
  write_to_file(pzz_file_, cpu_pzz_.data(), bins_);
  write_to_file(density_file_, cpu_density_.data(), bins_);
  write_to_file(com_vx_file_, cpu_com_vx_.data(), bins_);
}

void Dump_Shock_NEMD::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (!dump_)
    return;
  printf("Closing files ...\n");
  fclose(temp_file_);
  fclose(pxx_file_);
  fclose(pyy_file_);
  fclose(pzz_file_);
  fclose(density_file_);
  fclose(com_vx_file_);
  dump_ = false;
}
