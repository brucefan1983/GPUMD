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
------------------------------------------------------------------------------*/

#include "ensemble_nphug.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{
void matrix_scale(double a[3][3], double b, double c[3][3])
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      c[i][j] = a[i][j] * b;
    }
  }
}
} // namespace

Ensemble_NPHug::Ensemble_NPHug() = default;

Ensemble_NPHug::Ensemble_NPHug(const std::vector<std::string>& tokens)
{
  const int num_params = tokens.size();
  use_thermostat_ = true;
  int i = 2;
  while (i < num_params) {
    if (tokens[i] == "tperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tperiod keyword.");
      if (!is_valid_real(tokens[i + 1], &t_period_))
        PRINT_INPUT_ERROR("Wrong inputs for p_period keyword.");
      i += 2;
    } else if (tokens[i] == "pperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for pperiod keyword.");
      if (!is_valid_real(tokens[i + 1], &p_period_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for t_period keyword.");
      i += 2;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          p_period_[i][j] = p_period_[0][0];
        }
      }
    } else if (tokens[i] == "iso" || tokens[i] == "aniso" || tokens[i] == "tri") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Pressure keyword requires two values.");
      uniaxial_compress = -1;
      use_barostat_ = true;
      if (!is_valid_real(tokens[i + 1], &p_start_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      p_start_[1][1] = p_start_[2][2] = p_start_[0][0];
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      p_stop_[1][1] = p_stop_[2][2] = p_stop_[0][0];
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
    } else if (tokens[i] == "x") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword x requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      uniaxial_compress = 0;
      p_flag_[0][0] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "y") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword y requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[1][1]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[1][1]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      uniaxial_compress = 1;
      p_flag_[1][1] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "z") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword z requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[2][2]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[2][2]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      uniaxial_compress = 2;
      p_flag_[2][2] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "p0") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for p0 keyword.");
      if (!is_valid_real(tokens[i + 1], &p0))
        PRINT_INPUT_ERROR("Invalid p0 value.");
      p0 /= PRESSURE_UNIT_CONVERSION;
      p0_given = true;
      i += 2;
    } else if (tokens[i] == "v0") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for v0 keyword.");
      if (!is_valid_real(tokens[i + 1], &v0))
        PRINT_INPUT_ERROR("Invalid v0 value.");
      v0_given = true;
      i += 2;
    } else if (tokens[i] == "e0") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for e0 keyword.");
      if (!is_valid_real(tokens[i + 1], &e0))
        PRINT_INPUT_ERROR("Invalid e0 value.");
      e0_given = true;
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Wrong input parameters.");
    }
  }

  // check if there are conflicts in parameters
  if (!use_barostat_)
    PRINT_INPUT_ERROR("For NPHug ensemble, you must specify barostat parameters");

  // print summary
  printf("Use Nose-Hoover thermostat and Parrinello-Rahman barostat.\n");

  printf("Thermostat: temperature will automatic converge to shock Hugoniot.\n");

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
}

void Ensemble_NPHug::init_mttk(
  const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo)
{
  // from GPa to eV/A^2
  matrix_scale(p_start_, 1 / PRESSURE_UNIT_CONVERSION, p_start_);
  matrix_scale(p_stop_, 1 / PRESSURE_UNIT_CONVERSION, p_stop_);
  // set tstat params
  // Here I neglect center of mass dof.
  temperature_dof_ = atom.number_of_atoms * 3;
  dt2_ = dt_ / 2;
  dt4_ = dt_ / 4;
  dt8_ = dt_ / 8;
  dt16_ = dt_ / 16;
  t_freq_ = 1 / (t_period_ * dt_);
  initialize_nose_hoover_chains();

  t_for_barostat_ = find_current_temperature(group, box, atom, thermo);

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (p_flag_[i][j]) {
        p_freq_[i][j] = 1 / (p_period_[i][j] * dt_);
        if (p_freq_max_ < p_freq_[i][j])
          p_freq_max_ = p_freq_[i][j];
        omega_mass_[i][j] =
          (atom.number_of_atoms + 1) * kB_ * t_for_barostat_ / (p_freq_[i][j] * p_freq_[i][j]);
      }
    }
  }

  // get initial thermo info
  get_thermo(group, box, atom, thermo);
  if (!v0_given)
    v0 = v_current;
  if (!e0_given)
    e0 = e_current;
  if (!p0_given)
    p0 = p_nphug_current;
  printf("    NPHug V0: %g A^3, E0: %g eV, P0: %g GPa\n", v0, e0, p0 * PRESSURE_UNIT_CONVERSION);
}

void Ensemble_NPHug::get_thermo(
  const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo)
{
  find_thermo(group, box, atom, thermo);
  thermo.copy_to_host(thermo_info, 8);
  v_current = box.get_volume();
  t_current = thermo_info[0];
  e_current = thermo_info[1] + 1.5 * atom.number_of_atoms * kB_ * t_current;
  p_current_[0][0] = thermo_info[2];
  p_current_[1][1] = thermo_info[3];
  p_current_[2][2] = thermo_info[4];
  p_current_[0][1] = p_current_[1][0] = thermo_info[5];
  p_current_[0][2] = p_current_[2][0] = thermo_info[6];
  p_current_[1][2] = p_current_[2][1] = thermo_info[7];
  if (couple_type_ != NONE)
    couple();
  if (uniaxial_compress >= 0)
    p_nphug_current = p_current_[uniaxial_compress][uniaxial_compress];
  else
    p_nphug_current = (p_current_[0][0] + p_current_[1][1] + p_current_[2][2]) / 3.0;
}

void Ensemble_NPHug::get_target_temp(
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  const Box& box,
  const Atom& atom,
  GPU_Vector<double>& thermo)
{
  get_thermo(group, box, atom, thermo);
  t_current_from_thermo_ = true;
  // calculate hugoniot
  dhugo = (0.5 * (p_nphug_current + p0) * (v0 - v_current)) + e0 - e_current;
  dhugo /= 3 * atom.number_of_atoms * kB_;
  int output_interval = number_of_steps / 10;
  if (output_interval < 1)
    output_interval = 1;
  if (step == 0 || step % output_interval == 0) {
    printf("    NPHug info: current T: %f K, dHugoniot: %f K\n", t_current, dhugo);
  }
  t_target = t_current + dhugo;
  // prevent t_target from being negative (set it to 1 for numeric stability)
  if (t_target < 1) {
    t_target = 1;
  }
}
