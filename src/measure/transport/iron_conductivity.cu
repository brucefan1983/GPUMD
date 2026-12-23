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
    Ionic conductivity using the Einstein relation, based on the mean squared displacement.

Major contributors:
  Benrui Tang: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "integrate/integrate.cuh"
#include "iron_conductivity.cuh"
#include "measure/parse_utilities.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

void IC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  Force&)
{
  if (!compute_)
    return;

  if (num_correlation_steps_ > number_of_steps / sample_interval_) {
    PRINT_INPUT_ERROR("Correlation times sampling interval should be <= number of MD steps.\n");
  }

  std::vector<int> temp_list;
  temp_list.reserve(atom.number_of_atoms);

  for (int i = 0; i < atom.number_of_atoms; ++i) {
    if (atom.cpu_type[i] == target_type_) {
      temp_list.push_back(i);
    }
  }

  num_atoms_ = temp_list.size();
  if (num_atoms_ == 0) {
    PRINT_INPUT_ERROR("No atoms found for the specified type.\n");
  }

  if (multigpu_) {
    history_.initialize(*multigpu_, num_correlation_steps_, temp_list);
  } else {
    type_atom_list_.resize(num_atoms_);
    type_atom_list_.copy_from_host(temp_list.data());
  }
  dt_in_natural_units_ = time_step * sample_interval_;
  dt_in_ps_ = dt_in_natural_units_ * TIME_UNIT_CONVERSION / 1000.0;
  if (!multigpu_) {
    x_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
    y_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
    z_.resize(static_cast<size_t>(num_atoms_) * num_correlation_steps_);
    msdx_.resize(num_correlation_steps_, 0.0);
    msdy_.resize(num_correlation_steps_, 0.0);
    msdz_.resize(num_correlation_steps_, 0.0);
  }
  volume_ = box.get_volume();
  num_time_origins_ = 0;
}

void IC::end_of_step(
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
    history_.sample_position(*multigpu_, sample_step);
  } else {
    Correlation_Series series{
      num_atoms_, x_.data(), y_.data(), z_.data(), msdx_.data(), msdy_.data(), msdz_.data()};
    series.store(correlation_step, atom.unwrapped_position, type_atom_list_.data());
    if (sample_step >= num_correlation_steps_ - 1)
      series.find_msd(num_correlation_steps_, correlation_step);
  }
  if (sample_step >= num_correlation_steps_ - 1)
    ++num_time_origins_;
}

void IC::write(const char* filename, const double temperature)
{
  std::vector<double> cpu_msdx(msdx_.size());
  std::vector<double> cpu_msdy(msdy_.size());
  std::vector<double> cpu_msdz(msdz_.size());
  history_.read(0, msdx_, cpu_msdx);
  history_.read(1, msdy_, cpu_msdy);
  history_.read(2, msdz_, cpu_msdz);

  std::vector<double> ic_x(num_correlation_steps_, 0.0);
  std::vector<double> ic_y(num_correlation_steps_, 0.0);
  std::vector<double> ic_z(num_correlation_steps_, 0.0);

  double factor = 0.0;
  if (num_time_origins_ > 0) {
    factor = charge_ * charge_ * 1.602176634e7 * 0.5 /
             (TIME_UNIT_CONVERSION * volume_ * K_B * temperature * num_time_origins_ *
              dt_in_natural_units_);
  }

  for (int nc = 1; nc < num_correlation_steps_; nc++) {
    ic_x[nc] = (cpu_msdx[nc] - cpu_msdx[nc - 1]) * factor;
    ic_y[nc] = (cpu_msdy[nc] - cpu_msdy[nc - 1]) * factor;
    ic_z[nc] = (cpu_msdz[nc] - cpu_msdz[nc - 1]) * factor;
  }

  FILE* fid = fopen(filename, "a");
  for (int nc = 0; nc < num_correlation_steps_; nc++) {
    fprintf(fid, "%g %g %g %g\n", nc * dt_in_ps_, ic_x[nc], ic_y[nc], ic_z[nc]);
  }
  fflush(fid);
  fclose(fid);
}

void IC::post_run(const int, const double, Integrate& integrate, Atom&, Box&)
{
  if (!compute_)
    return;
  write("ic.out", integrate.get_temperature2());
  compute_ = false;
}

IC::IC(const std::vector<std::string>& tokens, Atom& atom)
{
  parse(tokens);
  request_unwrapped_position(atom, sample_interval_);
  action_name = "compute_ic";
}

void IC::parse(const std::vector<std::string>& tokens)
{
  printf("Compute ionic conductivity.\n");
  compute_ = true;
  const int num_param = tokens.size();

  if (num_param != 5) {
    PRINT_INPUT_ERROR("compute_ic should have exactly 5 parameters.\n");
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

  if (!is_valid_int(tokens[3], &target_type_)) {
    PRINT_INPUT_ERROR("type should be an integer.\n");
  }
  if (target_type_ < 0) {
    PRINT_INPUT_ERROR("type should be non-negative.\n");
  }
  printf("    will compute conductivity for atom type = %d.\n", target_type_);

  if (!is_valid_real(tokens[4], &charge_)) {
    PRINT_INPUT_ERROR("charge should be a real number.\n");
  }
  printf("    will compute conductivity using charge = %g.\n", charge_);
}
