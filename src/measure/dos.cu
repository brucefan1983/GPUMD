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
Calculate:
    Mass-weighted Velocity AutoCorrelation (MVAC)
    Density Of States (DOS)

Reference for DOS:
    J. M. Dickey and A. Paskin,
    Computer Simulation of the Lattice Dynamics of Solids,
    Phys. Rev. 188, 1407 (1969).

Major contributors:
  Zheyong Fan: Initial implementation.
  Alexander J. Gabourie: Corrected DOS accumulation across successive runs.
--------------------------------------------------------------------------------------------------*/

#include "dos.cuh"
#include "model/group.cuh"
#include "parse_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

namespace
{

__global__ void gpu_copy_mass(
  const int num_atoms, const int* g_group_contents, const double* g_mass_i, double* g_mass_o)
{
  const int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < num_atoms) {
    g_mass_o[n] = g_mass_i[g_group_contents[n]];
  }
}

} // namespace

DOS::DOS(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  parse(tokens, groups);
  action_name = "compute_dos";
}

void DOS::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  printf("Compute phonon DOS.\n");
  compute_ = true;
  const int num_param = tokens.size();

  if (num_param < 4) {
    PRINT_INPUT_ERROR("compute_dos should have at least 3 parameters.\n");
  }
  if (num_param > 9) {
    PRINT_INPUT_ERROR("compute_dos has too many parameters.\n");
  }

  if (!is_valid_int(tokens[1], &sample_interval_)) {
    PRINT_INPUT_ERROR("sample interval should be an integer.\n");
  }
  if (sample_interval_ <= 0) {
    PRINT_INPUT_ERROR("sample interval should be positive.\n");
  }
  printf("    sample interval is %d.\n", sample_interval_);

  if (!is_valid_int(tokens[2], &num_correlation_steps_)) {
    PRINT_INPUT_ERROR("number of correlation steps should be an integer.\n");
  }
  if (num_correlation_steps_ <= 0) {
    PRINT_INPUT_ERROR("number of correlation steps should be positive.\n");
  }
  printf("    number of correlation steps is %d.\n", num_correlation_steps_);

  if (!is_valid_real(tokens[3], &omega_max_)) {
    PRINT_INPUT_ERROR("maximal angular frequency should be a number.\n");
  }
  if (omega_max_ <= 0) {
    PRINT_INPUT_ERROR("maximal angular frequency should be positive.\n");
  }
  printf("    maximal angular frequency is %g THz.\n", omega_max_);

  for (int k = 4; k < num_param; k++) {
    if (tokens[k] == "group") {
      parse_group(tokens, true, groups, k, grouping_method_, group_id_);
    } else if (tokens[k] == "num_dos_points") {
      if (k + 2 > num_param) {
        PRINT_INPUT_ERROR("Not enough arguments for option 'num_dos_points'.\n");
      }
      parse_num_dos_points(tokens, k);
      printf("    num_dos_points is %d.\n", num_dos_points_);
    } else {
      PRINT_INPUT_ERROR("Unrecognized argument in compute_dos.\n");
    }
  }
}

void DOS::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate&,
  std::vector<Group>& group,
  Atom& atom,
  Box&,
  Force&)
{
  if (!compute_)
    return;
  if (num_correlation_steps_ > number_of_steps / sample_interval_) {
    PRINT_INPUT_ERROR(
      "The number of DOS correlation steps should not exceed the number of sampled frames.\n");
  }
  initialize_parameters(time_step, group, atom.number_of_atoms);
  allocate_memory();
  if (multigpu_) {
    history_.initialize(
      *multigpu_, num_correlation_steps_, group, grouping_method_, group_id_, &atom.cpu_mass);
  } else {
    copy_mass(atom.mass);
  }
}

void DOS::end_of_step(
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
  if (!compute_)
    return;
  if (!is_sampling_step(step, sample_interval_))
    return;

  const int sample_step = step / sample_interval_;
  const int correlation_step = sample_step % num_correlation_steps_;
  if (multigpu_) {
    history_.sample_velocity(*multigpu_, sample_step);
    return;
  }
  const bool all = grouping_method_ >= 0 && group_id_ < 0;
  for (int g = 0; g < num_groups_; ++g) {
    const int n = all ? group_->cpu_size[g] : num_atoms_;
    if (!n)
      continue;
    const int start = all ? group_->cpu_size_sum[g] : 0;
    const size_t offset = static_cast<size_t>(start) * num_correlation_steps_;
    const size_t result = static_cast<size_t>(g) * num_correlation_steps_;
    Correlation_Series series{
      n,
      vx_.data() + offset,
      vy_.data() + offset,
      vz_.data() + offset,
      vacx_.data() + result,
      vacy_.data() + result,
      vacz_.data() + result};
    const int* ids = nullptr;
    if (grouping_method_ >= 0)
      ids = group_->contents.data() + group_->cpu_size_sum[all ? g : group_id_];
    series.store(correlation_step, atom.velocity_per_atom, ids);
    if (sample_step >= num_correlation_steps_ - 1)
      series.find_vac(num_correlation_steps_, correlation_step, mass_.data() + start);
  }
}

void DOS::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (!compute_)
    return;

  std::vector<double> cpu_vacx(vacx_.size());
  std::vector<double> cpu_vacy(vacy_.size());
  std::vector<double> cpu_vacz(vacz_.size());
  history_.read(0, vacx_, cpu_vacx);
  history_.read(1, vacy_, cpu_vacy);
  history_.read(2, vacz_, cpu_vacz);

  normalize_vac(cpu_vacx, cpu_vacy, cpu_vacz);
  output_vac(cpu_vacx, cpu_vacy, cpu_vacz);
  find_dos(cpu_vacx, cpu_vacy, cpu_vacz);
  output_dos();

  compute_ = false;
  grouping_method_ = -1;
  num_dos_points_ = -1;
}

void DOS::parse_num_dos_points(const std::vector<std::string>& tokens, int& k)
{
  if (!is_valid_int(tokens[k + 1], &num_dos_points_)) {
    PRINT_INPUT_ERROR("number of DOS points should be an integer.\n");
  }
  if (num_dos_points_ < 1) {
    PRINT_INPUT_ERROR("number of DOS points must be > 0.\n");
  }
  k += 1;
}

void DOS::initialize_parameters(const double time_step, const std::vector<Group>& groups, int n)
{
  dt_in_natural_units_ = time_step * sample_interval_;
  dt_in_ps_ = dt_in_natural_units_ * TIME_UNIT_CONVERSION / 1000.0;
  if (1.0 / dt_in_ps_ < omega_max_ / PI) {
    PRINT_INPUT_ERROR("Velocity sampling rate < Nyquist frequency.");
  }

  if (grouping_method_ < 0) {
    num_atoms_ = n;
    num_groups_ = 1;
  } else {
    group_ = &groups[grouping_method_];
    if (group_id_ < 0) {
      num_atoms_ = n;
      num_groups_ = group_->number;
    } else {
      num_atoms_ = group_->cpu_size[group_id_];
      num_groups_ = 1;
    }
  }

  if (num_dos_points_ < 0) {
    num_dos_points_ = num_correlation_steps_;
  }
}

void DOS::allocate_memory()
{
  dosx_.assign(num_groups_ * num_dos_points_, 0.0);
  dosy_.assign(num_groups_ * num_dos_points_, 0.0);
  dosz_.assign(num_groups_ * num_dos_points_, 0.0);
  if (multigpu_)
    return;
  vx_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
  vy_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
  vz_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
  vacx_.resize(num_groups_ * num_correlation_steps_, 0.0);
  vacy_.resize(num_groups_ * num_correlation_steps_, 0.0);
  vacz_.resize(num_groups_ * num_correlation_steps_, 0.0);
  mass_.resize(num_atoms_);
}

void DOS::copy_mass(const GPU_Vector<double>& mass)
{
  if (grouping_method_ < 0) {
    mass_.copy_from_device(mass.data());
  } else {
    const int offset = (group_id_ < 0) ? 0 : group_->cpu_size_sum[group_id_];
    gpu_copy_mass<<<(num_atoms_ - 1) / 128 + 1, 128>>>(
      num_atoms_, group_->contents.data() + offset, mass.data(), mass_.data());
    GPU_CHECK_KERNEL
  }
}

void DOS::normalize_vac(
  std::vector<double>& vacx, std::vector<double>& vacy, std::vector<double>& vacz)
{
  for (int n = 0; n < num_groups_; ++n) {
    const int vac_offset = num_correlation_steps_ * n;
    const double vacx_0 = vacx[vac_offset];
    const double vacy_0 = vacy[vac_offset];
    const double vacz_0 = vacz[vac_offset];
    for (int nc = 0; nc < num_correlation_steps_; nc++) {
      vacx[nc + vac_offset] /= vacx_0;
      vacy[nc + vac_offset] /= vacy_0;
      vacz[nc + vac_offset] /= vacz_0;
    }
  }
}

void DOS::output_vac(
  const std::vector<double>& vacx, const std::vector<double>& vacy, const std::vector<double>& vacz)
{
  FILE* fid = fopen("mvac.out", "a");

  for (int n = 0; n < num_groups_; ++n) {
    const int offset = num_correlation_steps_ * n;
    for (int nc = 0; nc < num_correlation_steps_; nc++) {
      fprintf(
        fid,
        "%g %g %g %g\n",
        nc * dt_in_ps_,
        vacx[nc + offset],
        vacy[nc + offset],
        vacz[nc + offset]);
    }
  }

  fflush(fid);
  fclose(fid);
}

void DOS::find_dos(std::vector<double>& vacx, std::vector<double>& vacy, std::vector<double>& vacz)
{
  const double d_omega = omega_max_ / num_dos_points_;

  for (int n = 0; n < num_groups_; ++n) {

    for (int nc = 0; nc < num_correlation_steps_; nc++) {
      const double hann_window = (cos((PI * nc) / num_correlation_steps_) + 1.0) * 0.5;
      const double multiply_factor = (nc == 0) ? hann_window : 2.0 * hann_window;
      vacx[nc + num_correlation_steps_ * n] *= multiply_factor;
      vacy[nc + num_correlation_steps_ * n] *= multiply_factor;
      vacz[nc + num_correlation_steps_ * n] *= multiply_factor;
    }

    for (int nw = 0; nw < num_dos_points_; nw++) {
      const double omega = d_omega + nw * d_omega;

      for (int nc = 0; nc < num_correlation_steps_; nc++) {
        const double cos_factor = cos(omega * nc * dt_in_ps_);
        dosx_[nw + num_dos_points_ * n] += vacx[nc + num_correlation_steps_ * n] * cos_factor;
        dosy_[nw + num_dos_points_ * n] += vacy[nc + num_correlation_steps_ * n] * cos_factor;
        dosz_[nw + num_dos_points_ * n] += vacz[nc + num_correlation_steps_ * n] * cos_factor;
      }

      const int group_size = (num_groups_ == 1) ? num_atoms_ : group_->cpu_size[n];

      dosx_[nw + num_dos_points_ * n] *= dt_in_ps_ * 2.0 * group_size;
      dosy_[nw + num_dos_points_ * n] *= dt_in_ps_ * 2.0 * group_size;
      dosz_[nw + num_dos_points_ * n] *= dt_in_ps_ * 2.0 * group_size;
    }
  }
}

void DOS::output_dos()
{
  FILE* fid_dos = fopen("dos.out", "a");

  const double d_omega = omega_max_ / num_dos_points_;
  for (int ng = 0; ng < num_groups_; ++ng) {
    const int offset = num_dos_points_ * ng;
    for (int nw = 0; nw < num_dos_points_; nw++) {
      fprintf(
        fid_dos,
        "%g %g %g %g\n",
        d_omega + d_omega * nw,
        dosx_[nw + offset],
        dosy_[nw + offset],
        dosz_[nw + offset]);
    }
  }

  fflush(fid_dos);
  fclose(fid_dos);
}
