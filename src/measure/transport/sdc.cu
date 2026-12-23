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
    Velocity AutoCorrelation (VAC) function
    Self Diffusion Coefficient (SDC)

Major contributors:
  Zheyong Fan: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "measure/parse_utilities.cuh"
#include "model/group.cuh"
#include "sdc.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

void SDC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate&,
  std::vector<Group>& groups,
  Atom& atom,
  Box&,
  Force&)
{
  if (!compute_)
    return;

  if (num_correlation_steps_ > number_of_steps / sample_interval_) {
    PRINT_INPUT_ERROR(
      "The number of SDC correlation steps should not exceed the number of sampled frames.\n");
  }

  num_atoms_ =
    (grouping_method_ < 0) ? atom.number_of_atoms : groups[grouping_method_].cpu_size[group_id_];
  dt_in_natural_units_ = time_step * sample_interval_;
  dt_in_ps_ = dt_in_natural_units_ * TIME_UNIT_CONVERSION / 1000.0;
  if (multigpu_) {
    history_.initialize(*multigpu_, num_correlation_steps_, groups, grouping_method_, group_id_);
  } else {
    vx_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
    vy_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
    vz_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
    vacx_.resize(num_correlation_steps_, 0.0);
    vacy_.resize(num_correlation_steps_, 0.0);
    vacz_.resize(num_correlation_steps_, 0.0);
  }

  num_time_origins_ = 0;
}

void SDC::end_of_step(
  const int,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>& groups,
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
  } else {
    Correlation_Series series{
      num_atoms_, vx_.data(), vy_.data(), vz_.data(), vacx_.data(), vacy_.data(), vacz_.data()};
    const int* ids = nullptr;
    if (grouping_method_ >= 0) {
      const auto& group = groups[grouping_method_];
      ids = group.contents.data() + group.cpu_size_sum[group_id_];
    }
    series.store(correlation_step, atom.velocity_per_atom, ids);
    if (sample_step >= num_correlation_steps_ - 1)
      series.find_vac(num_correlation_steps_, correlation_step);
  }
  if (sample_step >= num_correlation_steps_ - 1)
    ++num_time_origins_;
}

void SDC::post_run(const int, const double, Integrate&, Atom&, Box& box)
{
  if (!compute_)
    return;

  std::vector<double> cpu_vacx(vacx_.size());
  std::vector<double> cpu_vacy(vacy_.size());
  std::vector<double> cpu_vacz(vacz_.size());
  history_.read(0, vacx_, cpu_vacx);
  history_.read(1, vacy_, cpu_vacy);
  history_.read(2, vacz_, cpu_vacz);

  // normalize by the number of atoms and number of time origins
  const double vac_scaler = 1.0 / ((double)num_atoms_ * (double)num_time_origins_);
  for (int nc = 0; nc < num_correlation_steps_; nc++) {
    cpu_vacx[nc] *= vac_scaler;
    cpu_vacy[nc] *= vac_scaler;
    cpu_vacz[nc] *= vac_scaler;
  }

  std::vector<double> sdc_x(num_correlation_steps_, 0.0);
  std::vector<double> sdc_y(num_correlation_steps_, 0.0);
  std::vector<double> sdc_z(num_correlation_steps_, 0.0);
  const double dt2 = dt_in_natural_units_ * 0.5;
  for (int nc = 1; nc < num_correlation_steps_; nc++) {
    sdc_x[nc] = sdc_x[nc - 1] + (cpu_vacx[nc - 1] + cpu_vacx[nc]) * dt2;
    sdc_y[nc] = sdc_y[nc - 1] + (cpu_vacy[nc - 1] + cpu_vacy[nc]) * dt2;
    sdc_z[nc] = sdc_z[nc - 1] + (cpu_vacz[nc - 1] + cpu_vacz[nc]) * dt2;
  }

  const double sdc_unit_conversion = 1.0e3 / TIME_UNIT_CONVERSION;
  const double vac_unit_conversion = sdc_unit_conversion * sdc_unit_conversion;

  FILE* fid = fopen("sdc.out", "a");
  fprintf(fid, "# compute_sdc %d %d", sample_interval_, num_correlation_steps_);
  if (grouping_method_ >= 0)
    fprintf(fid, " group %d %d", grouping_method_, group_id_);
  fprintf(fid, "\n");
  fprintf(fid, "# format_version 1\n");
  fprintf(fid, "# num_atoms %d\n", num_atoms_);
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
  fprintf(fid, "# dt_output %.10e ps\n", dt_in_ps_);
  fprintf(fid, "# columns time_ps vacx vacy vacz sdcx sdcy sdcz\n");
  for (int nc = 0; nc < num_correlation_steps_; nc++) {
    fprintf(
      fid,
      "%g %g %g %g %g %g %g\n",
      nc * dt_in_ps_,
      cpu_vacx[nc] * vac_unit_conversion,
      cpu_vacy[nc] * vac_unit_conversion,
      cpu_vacz[nc] * vac_unit_conversion,
      sdc_x[nc] * sdc_unit_conversion,
      sdc_y[nc] * sdc_unit_conversion,
      sdc_z[nc] * sdc_unit_conversion);
  }
  fflush(fid);
  fclose(fid);

  compute_ = false;
  grouping_method_ = -1;
}

SDC::SDC(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  parse(tokens, groups);
  action_name = "compute_sdc";
}

void SDC::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  printf("Compute self diffusion coefficient (SDC).\n");
  compute_ = true;
  const int num_param = tokens.size();

  if (num_param < 3) {
    PRINT_INPUT_ERROR("compute_sdc should have at least 2 parameters.\n");
  }
  if (num_param > 6) {
    PRINT_INPUT_ERROR("compute_sdc has too many parameters.\n");
  }

  // sample interval
  if (!is_valid_int(tokens[1], &sample_interval_)) {
    PRINT_INPUT_ERROR("sample interval should be an integer.\n");
  }
  if (sample_interval_ <= 0) {
    PRINT_INPUT_ERROR("sample interval should be positive.\n");
  }
  printf("    sample interval is %d.\n", sample_interval_);

  // number of correlation steps
  if (!is_valid_int(tokens[2], &num_correlation_steps_)) {
    PRINT_INPUT_ERROR("number of correlation steps should be an integer.\n");
  }
  if (num_correlation_steps_ <= 0) {
    PRINT_INPUT_ERROR("number of correlation steps should be positive.\n");
  }
  printf("    number of correlation steps is %d.\n", num_correlation_steps_);

  // Process optional arguments
  for (int k = 3; k < num_param; k++) {
    if (tokens[k] == "group") {
      parse_group(tokens, false, groups, k, grouping_method_, group_id_);
    } else {
      PRINT_INPUT_ERROR("Unrecognized argument in compute_sdc.\n");
    }
  }
}
