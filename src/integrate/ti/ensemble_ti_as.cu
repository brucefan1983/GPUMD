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
  Zheyong Fan: Corrected the pressure-switching schedule.
------------------------------------------------------------------------------*/

#include "ensemble_ti_as.cuh"
#include "utilities/gpu_macro.cuh"

Ensemble_TI_AS::Ensemble_TI_AS(const std::vector<std::string>& tokens)
{
  const int num_params = tokens.size();
  ensemble_type_ = NPT;
  int i = 2;
  while (i < num_params) {
    if (tokens[i] == "tperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tperiod keyword.");
      if (!is_valid_real(tokens[i + 1], &t_period_))
        PRINT_INPUT_ERROR("Wrong inputs for tperiod keyword.");
      if (t_period_ <= 0.0)
        PRINT_INPUT_ERROR("tperiod must be positive.");
      i += 2;
    } else if (tokens[i] == "pperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for pperiod keyword.");
      if (!is_valid_real(tokens[i + 1], &p_period_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for pperiod keyword.");
      if (p_period_[0][0] <= 0.0)
        PRINT_INPUT_ERROR("pperiod must be positive.");
      i += 2;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          p_period_[i][j] = p_period_[0][0];
        }
      }
    } else if (tokens[i] == "temp") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for temp keyword.");
      use_thermostat_ = true;
      if (!is_valid_real(tokens[i + 1], &t_start))
        PRINT_INPUT_ERROR("Wrong inputs for temp keyword.");
      if (t_start <= 0.0)
        PRINT_INPUT_ERROR("temp must be positive.");
      t_stop = t_start;
      t_target = t_start;
      i += 2;
    } else if (tokens[i] == "iso" || tokens[i] == "aniso" || tokens[i] == "tri") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Pressure keyword requires two values.");
      use_barostat_ = true;
      if (!is_valid_real(tokens[i + 1], &p_min_))
        PRINT_INPUT_ERROR("Wrong inputs for pressure keyword.");
      if (!is_valid_real(tokens[i + 2], &p_max_))
        PRINT_INPUT_ERROR("Wrong inputs for pressure keyword.");
      p_stop_[1][1] = p_stop_[2][2] = p_stop_[0][0] = p_start_[1][1] = p_start_[2][2] =
        p_start_[0][0] = p_min_;
      p_flag_[0][0] = p_flag_[1][1] = p_flag_[2][2] = true;

      if (tokens[i] == "iso")
        couple_type_ = XYZ;

      // when tri, enable pstat on three off-diagonal elements, and set target stress to zero.
      if (tokens[i] == "tri") {
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            if (i != j) {
              p_start_[i][j] = 0;
              p_stop_[i][j] = 0;
              p_flag_[i][j] = true;
              need_scale_[i][j] = false;
            }
          }
        }
      }
      i += 3;
    } else if (tokens[i] == "tswitch") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tswitch keyword.");
      auto_switch_ = false;
      if (!is_valid_int(tokens[i + 1], &t_switch_))
        PRINT_INPUT_ERROR("Wrong inputs for t_switch keyword.");
      if (t_switch_ < 2)
        PRINT_INPUT_ERROR("tswitch must be at least 2.");
      i += 2;
    } else if (tokens[i] == "tequil") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tequil keyword.");
      auto_switch_ = false;
      if (!is_valid_int(tokens[i + 1], &t_equil_))
        PRINT_INPUT_ERROR("Wrong inputs for t_equil keyword.");
      if (t_equil_ < 0)
        PRINT_INPUT_ERROR("tequil must be non-negative.");
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Wrong input parameters.");
    }
  }
  if (!auto_switch_ && (t_switch_ < 0 || t_equil_ < 0)) {
    PRINT_INPUT_ERROR("Specify both tswitch and tequil, or omit both.");
  }
  // print summary
  if (!(use_barostat_ && use_thermostat_))
    PRINT_INPUT_ERROR("For NPT ensemble, you need to specify thermostat and barostat parameters");
  printf("Use Nose-Hoover thermostat and Parrinello-Rahman barostat.\n");
  printf("Use NPT ensemble for this run.\n");
  printf(
    "Thermostat: t_start is %f, t_stop is %f, t_period is %f timesteps\n",
    t_start,
    t_stop,
    t_period_);

  const char* stress_components[3][3] = {
    {"xx", "xy", "xz"}, {"yx", "yy", "yz"}, {"zx", "zy", "zz"}};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (p_flag_[i][j] == 1)
        printf(
          "%s : p_start is %f, p_stop is %f, p_period is %f timesteps\n",
          stress_components[i][j],
          p_start_[i][j],
          p_stop_[i][j],
          p_period_[i][j]);
      else
        printf("%s will not be changed.\n", stress_components[i][j]);
    }
  }
  printf("Nonequilibrium thermodynamic integration:\n");
  printf("    p_min is %f GPa.\n", p_min_);
  printf("    p_max is %f GPa.\n", p_max_);
  p_min_ /= PRESSURE_UNIT_CONVERSION;
  p_max_ /= PRESSURE_UNIT_CONVERSION;
}

void Ensemble_TI_AS::init(const int number_of_steps, const GPU_Vector<double>& thermo)
{
  if (auto_switch_) {
    t_switch_ = (int)(number_of_steps * 0.4);
    t_equil_ = (int)(number_of_steps * 0.1);
  }
  if (t_switch_ < 2) {
    PRINT_INPUT_ERROR("tswitch must be at least 2; increase the run length in automatic mode.");
  }
  if (t_equil_ > number_of_steps / 2 || t_switch_ > number_of_steps / 2 - t_equil_) {
    PRINT_INPUT_ERROR("run must be at least 2 * (tequil + tswitch) steps for TI.");
  }
  if (!auto_switch_)
    printf("    The number of steps should be set to %d!\n", 2 * (t_equil_ + t_switch_));
  printf(
    "Nonequilibrium thermodynamic integration: t_switch is %d timestep, t_equil is %d timesteps.\n",
    t_switch_,
    t_equil_);
  thermo_cpu_.resize(thermo.size());
  output_file_ = my_fopen("ti_as.csv", "w");
  fprintf(output_file_, "p,V\n");
}

void Ensemble_TI_AS::find_ti_thermo(
  const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo)
{
  Ensemble::find_thermo(box.get_volume(), group, atom, thermo);
  thermo.copy_to_host(thermo_cpu_.data());
  pressure_ = (thermo_cpu_[2] + thermo_cpu_[3] + thermo_cpu_[4]) / 3;
}

Ensemble_TI_AS::~Ensemble_TI_AS(void) { close_output_file(false); }

void Ensemble_TI_AS::finalize_run(const Atom&, const Box&) { close_output_file(true); }

void Ensemble_TI_AS::close_output_file(const bool print_message)
{
  if (output_file_ != nullptr) {
    if (print_message) {
      printf("Closing ti_as output file...\n");
    }
    fclose(output_file_);
    output_file_ = nullptr;
  }
}

void Ensemble_TI_AS::initialize_before_first_step(
  const double time_step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  init(number_of_steps, thermo);
  Ensemble_MTTK::initialize_before_first_step(time_step, number_of_steps, group, box, atom, thermo);
}

void Ensemble_TI_AS::get_target_pressure(
  const int step,
  const int,
  const std::vector<Group>& group,
  const Box& box,
  const Atom& atom,
  GPU_Vector<double>& thermo)
{
  bool need_output = false;
  const int t = step - t_equil_;
  const double r_switch = 1.0 / (t_switch_ - 1);
  double pp = p_min_;
  double delta_p = p_max_ - p_min_;

  if ((t >= 0) && (t < t_switch_)) {
    pp = (t * r_switch) * delta_p + p_min_;
    need_output = true;
  } else if ((t >= t_switch_) && (t < t_equil_ + t_switch_)) {
    pp = p_max_;
  } else if ((t >= t_equil_ + t_switch_) && (t < (t_equil_ + 2 * t_switch_))) {
    pp = p_max_ - (t - t_switch_ - t_equil_) * r_switch * delta_p;
    need_output = true;
  }

  for (int ii = 0; ii < 3; ii++)
    p_target_[ii][ii] = pp;

  get_p_hydro();
  if (non_hydrostatic_)
    get_sigma(step, box);

  if (need_output) {
    find_ti_thermo(box, group, atom, thermo);
    fprintf(output_file_, "%e,%e\n", pp, box.get_volume() / atom.number_of_atoms);
  }
}
