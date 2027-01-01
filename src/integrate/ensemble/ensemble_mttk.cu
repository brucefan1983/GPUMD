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
References:
  Reference stress: M. Parrinello and A. Rahman, J. Appl. Phys. 52, 7182 (1981), Eq. (2.24).
  Cell dynamics: W. Shinoda et al., Phys. Rev. B 69, 134103 (2004), Eq. (1).

Major contributors:
  Shuning Pan: Initial implementation.
  Chengbing Chen: Corrected Nose-Hoover chain force updates.
  Zheyong Fan: Corrected the scaling of cell tilt components.
------------------------------------------------------------------------------*/

#include "ensemble_mttk.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{

void matrix_multiply(double a[3][3], double b[3][3], double c[3][3])
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      c[i][j] = 0;
      for (int k = 0; k < 3; k++)
        c[i][j] += a[i][k] * b[k][j];
    }
  }
}

__device__ void matrix_vector_multiply(double a[3][3], double b[3], double c[3])
{
  for (int i = 0; i < 3; i++) {
    c[i] = 0;
    for (int j = 0; j < 3; j++)
      c[i] += a[i][j] * b[j];
  }
}

void matrix_scale(double a[3][3], double b, double c[3][3])
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      c[i][j] = a[i][j] * b;
    }
  }
}

void matrix_transpose(double a[3][3], double b[3][3])
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      b[i][j] = a[j][i];
    }
  }
}

void matrix_minus(double a[3][3], double b[3][3], double c[3][3])
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      c[i][j] = a[i][j] - b[i][j];
    }
  }
}

}

Ensemble_MTTK::Ensemble_MTTK(void)
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      h_[i][j] = h_inv_[i][j] = h_old_[i][j] = h_old_inv_[i][j] = tmp1_[i][j] = tmp2_[i][j] =
        sigma_[i][j] = f_deviatoric_[i][j] = p_start_[i][j] = p_stop_[i][j] = p_current_[i][j] =
          p_target_[i][j] = p_hydro_[i][j] = p_freq_[i][j] = omega_dot_[i][j] = omega_mass_[i][j] =
            p_flag_[i][j] = h_ref_inv_[i][j] = 0;
      p_period_[i][j] = 1000;
      need_scale_[i][j] = true;
    }
  }
}

void Ensemble_MTTK::set_coupling(int coupling)
{
  if (couple_type_ != NONE && couple_type_ != coupling)
    PRINT_INPUT_ERROR("Conflicting pressure coupling settings.");
  couple_type_ = coupling;
}

Ensemble_MTTK::Ensemble_MTTK(const std::vector<std::string>& tokens) : Ensemble_MTTK()
{
  const int num_params = tokens.size();
  int i = 1;
  while (i < num_params) {
    if (tokens[i] == "nvt_mttk") {
      ensemble_type_ = NVT;
      i += 1;
    } else if (tokens[i] == "npt_mttk") {
      ensemble_type_ = NPT;
      i += 1;
    } else if (tokens[i] == "nph_mttk") {
      ensemble_type_ = NPH;
      i += 1;
    } else if (tokens[i] == "tperiod") {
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
      if (p_period_[0][0] < 200) {
        PRINT_INPUT_ERROR("pperiod should >= 200 timestep.");
      }
      i += 2;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          p_period_[i][j] = p_period_[0][0];
        }
      }
    } else if (tokens[i] == "temp") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword temp requires two values.");
      use_thermostat_ = true;
      if (!is_valid_real(tokens[i + 1], &t_start))
        PRINT_INPUT_ERROR("Wrong inputs for t_start keyword.");
      if (!is_valid_real(tokens[i + 2], &t_stop))
        PRINT_INPUT_ERROR("Wrong inputs for t_stop keyword.");
      if (t_start <= 0.0 || t_stop <= 0.0)
        PRINT_INPUT_ERROR("Both target temperatures must be positive.");
      t_target = t_start;
      i += 3;
    } else if (tokens[i] == "iso" || tokens[i] == "aniso" || tokens[i] == "tri") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Pressure keyword requires two values.");
      use_barostat_ = true;
      if (!is_valid_real(tokens[i + 1], &p_start_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      p_start_[1][1] = p_start_[2][2] = p_start_[0][0];
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      p_stop_[1][1] = p_stop_[2][2] = p_stop_[0][0];
      p_flag_[0][0] = p_flag_[1][1] = p_flag_[2][2] = true;

      if (tokens[i] == "iso")
        set_coupling(XYZ);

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
    } else if (tokens[i] == "couple") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for couple keyword.");
      if (tokens[i + 1] == "xyz")
        set_coupling(XYZ);
      else if (tokens[i + 1] == "xy")
        set_coupling(XY);
      else if (tokens[i + 1] == "yz")
        set_coupling(YZ);
      else if (tokens[i + 1] == "xz")
        set_coupling(XZ);
      else
        PRINT_INPUT_ERROR("Wrong inputs for couple keyword.");
      i += 2;
    } else if (tokens[i] == "x") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword x requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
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
      p_flag_[2][2] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "xy") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword xy requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[0][1]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      p_start_[1][0] = p_start_[0][1];
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][1]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      p_stop_[1][0] = p_stop_[0][1];
      p_flag_[1][0] = p_flag_[0][1] = 1;
      need_scale_[1][0] = need_scale_[0][1] = false;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "xz") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword xz requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[0][2]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      p_start_[2][0] = p_start_[0][2];
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][2]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      p_stop_[2][0] = p_stop_[0][2];
      p_flag_[2][0] = p_flag_[0][2] = 1;
      need_scale_[2][0] = need_scale_[0][2] = false;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "yz") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("Keyword yz requires two values.");
      if (!is_valid_real(tokens[i + 1], &p_start_[1][2]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start keyword.");
      p_start_[2][1] = p_start_[1][2];
      if (!is_valid_real(tokens[i + 2], &p_stop_[1][2]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop keyword.");
      p_stop_[2][1] = p_stop_[1][2];
      p_flag_[2][1] = p_flag_[1][2] = 1;
      need_scale_[2][1] = need_scale_[1][2] = false;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else {
      PRINT_INPUT_ERROR("Wrong input parameters.");
    }
  }

  if (ensemble_type_ == NPT) {
    if (!(use_barostat_ && use_thermostat_))
      PRINT_INPUT_ERROR("For NPT ensemble, you need to specify thermostat and barostat parameters");
  } else if (ensemble_type_ == NVT) {
    if (!(!use_barostat_ && use_thermostat_))
      PRINT_INPUT_ERROR(
        "For NVT ensemble, you need to specify thermostat parameters but no barostat parameter.");
  } else if (ensemble_type_ == NPH) {
    if (!(use_barostat_ && !use_thermostat_))
      PRINT_INPUT_ERROR(
        "For NPH ensemble, you need to specify barostat parameters but no thermostat parameter.");
  } else {
    PRINT_INPUT_ERROR("Unknown ensemble type.");
  }

  printf("Use Nose-Hoover thermostat and Parrinello-Rahman barostat.\n");
  if (use_thermostat_ && use_barostat_)
    printf("Use NPT ensemble for this run.\n");
  else if (use_thermostat_)
    printf("Use NVT ensemble for this run.\n");
  else if (use_barostat_)
    printf("Use NPH ensemble for this run.\n");
  else
    PRINT_INPUT_ERROR("No thermostat and barostat are specified in input file.");

  if (use_thermostat_)
    printf(
      "Thermostat: t_start is %f, t_stop is %f, t_period is %f timesteps\n",
      t_start,
      t_stop,
      t_period_);
  else
    printf("No thermostat is set. Temperature is not controlled.\n");

  const char* stress_components[3][3] = {
    {"xx", "xy", "xz"}, {"yx", "yy", "yz"}, {"zx", "zy", "zz"}};
  if (use_barostat_) {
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
  } else
    printf("No barostat is set. Pressure is not controlled.\n");
}

void Ensemble_MTTK::initialize_nose_hoover_chains()
{
  Q_.reset(new double[tchain_]);
  eta_dot_.reset(new double[tchain_ + 1]);
  eta_dotdot_.reset(new double[tchain_]);
  Q_p_.reset(new double[pchain_]);
  eta_p_dot_.reset(new double[pchain_ + 1]);
  eta_p_dotdot_.reset(new double[pchain_]);

  for (int n = 0; n < tchain_; n++)
    Q_[n] = eta_dot_[n] = eta_dotdot_[n] = 0;

  for (int n = 0; n < pchain_; n++)
    Q_p_[n] = eta_p_dot_[n] = eta_p_dotdot_[n] = 0;

  eta_dot_[tchain_] = eta_p_dot_[pchain_] = 0;
}

void Ensemble_MTTK::initialize_run(const double time_step, Atom&, Box&, const std::vector<Group>&)
{
  if (time_step <= 0.0)
    PRINT_INPUT_ERROR("MTTK requires a positive time step.");
  dt_ = time_step;

  cell_dof_ = 0;
  int first = -1;
  for (int i = 0; i < 3; i++) {
    for (int j = i; j < 3; j++)
      cell_dof_ += p_flag_[i][j];
    if (!(couple_type_ & (1 << i)))
      continue;
    if (!p_flag_[i][i])
      PRINT_INPUT_ERROR("All coupled axes must be pressure controlled.");
    if (first < 0) {
      first = i;
    } else {
      if (p_start_[i][i] != p_start_[first][first] || p_stop_[i][i] != p_stop_[first][first])
        PRINT_INPUT_ERROR("Coupled axes must have matching initial and final pressures.");
      cell_dof_--;
    }
  }
}

void Ensemble_MTTK::init_mttk(
  const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo)
{
  printf("MTTK initializing...\n");
  matrix_scale(p_start_, 1 / PRESSURE_UNIT_CONVERSION, p_start_);
  matrix_scale(p_stop_, 1 / PRESSURE_UNIT_CONVERSION, p_stop_);
  temperature_dof_ = get_temperature_dof(atom.number_of_atoms, group);
  dt2_ = dt_ / 2;
  dt4_ = dt_ / 4;
  dt8_ = dt_ / 8;
  dt16_ = dt_ / 16;
  t_freq_ = 1 / (t_period_ * dt_);
  initialize_nose_hoover_chains();

  if (use_barostat_) {
    t_for_barostat_ = t_start;
    if (t_target < 1)
      t_for_barostat_ = find_current_temperature(group, box, atom, thermo);
  }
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
}

double Ensemble_MTTK::get_delta(const int step, const int number_of_steps)
{
  return (double)step / (double)number_of_steps;
}

void Ensemble_MTTK::get_target_temp(
  const int step,
  const int number_of_steps,
  const std::vector<Group>&,
  const Box&,
  const Atom&,
  GPU_Vector<double>&)
{
  t_target = t_start + (t_stop - t_start) * get_delta(step, number_of_steps);
}

void Ensemble_MTTK::get_target_pressure(
  const int step,
  const int number_of_steps,
  const std::vector<Group>&,
  const Box& box,
  const Atom&,
  GPU_Vector<double>&)
{
  double delta = get_delta(step, number_of_steps);
  for (int x = 0; x < 3; x++) {
    for (int y = 0; y < 3; y++) {
      p_target_[x][y] = p_start_[x][y] + (p_stop_[x][y] - p_start_[x][y]) * delta;
    }
  }
  get_p_hydro();
  if (non_hydrostatic_)
    get_sigma(step, box);
}

void Ensemble_MTTK::get_h_matrix_from_box(Box& box)
{
  box.get_inverse();
  for (int x = 0; x < 3; x++) {
    for (int y = 0; y < 3; y++) {
      h_[x][y] = box.cpu_h[y + x * 3];
      h_inv_[x][y] = box.cpu_h[9 + y + x * 3];
    }
  }
}

void Ensemble_MTTK::copy_h_matrix_to_box(Box& box)
{
  for (int x = 0; x < 3; x++) {
    for (int y = 0; y < 3; y++)
      box.cpu_h[y + x * 3] = h_[x][y];
  }
  box.get_inverse();
}

void Ensemble_MTTK::get_p_hydro()
{
  double hydro = 0;
  for (int i = 0; i < 3; i++)
    hydro += p_target_[i][i];
  hydro /= 3;
  for (int i = 0; i < 3; i++)
    p_hydro_[i][i] = hydro;
}

void Ensemble_MTTK::get_sigma(const int step, const Box& box)
{
  if (h0_reset_interval_ > 0) {
    if (step % h0_reset_interval_ == 0) {
      std::copy(&h_inv_[0][0], &h_inv_[0][0] + 9, &h_ref_inv_[0][0]);
      vol_ref_ = box.get_volume();
    }
  }
  matrix_minus(p_target_, p_hydro_, tmp1_);
  matrix_multiply(h_ref_inv_, tmp1_, tmp2_);
  matrix_transpose(h_ref_inv_, tmp1_);
  matrix_multiply(tmp2_, tmp1_, sigma_);
  matrix_scale(sigma_, vol_ref_, sigma_);
}

void Ensemble_MTTK::get_deviatoric()
{
  matrix_multiply(h_, sigma_, tmp1_);
  matrix_transpose(h_, tmp2_);
  matrix_multiply(tmp1_, tmp2_, f_deviatoric_);
}

void Ensemble_MTTK::couple(double tensor[3][3]) const
{
  const double xx = tensor[0][0], yy = tensor[1][1], zz = tensor[2][2];

  if (couple_type_ == XYZ)
    tensor[0][0] = tensor[1][1] = tensor[2][2] = (xx + yy + zz) / 3;
  else if (couple_type_ == XY)
    tensor[0][0] = tensor[1][1] = (xx + yy) / 2;
  else if (couple_type_ == YZ)
    tensor[1][1] = tensor[2][2] = (yy + zz) / 2;
  else if (couple_type_ == XZ)
    tensor[0][0] = tensor[2][2] = (xx + zz) / 2;
}

double Ensemble_MTTK::find_pressure_and_energy(
  const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo)
{
  double t[8];
  const bool shear = p_flag_[0][1] || p_flag_[0][2] || p_flag_[1][2];
  find_thermo(group, box, atom, thermo, t, shear ? 8 : 5);
  if (use_thermostat_)
    t_current = t[0];
  p_current_[0][0] = t[2];
  p_current_[1][1] = t[3];
  p_current_[2][2] = t[4];
  if (shear) {
    p_current_[0][1] = p_current_[1][0] = t[5];
    p_current_[0][2] = p_current_[2][0] = t[6];
    p_current_[1][2] = p_current_[2][1] = t[7];
  }
  if (couple_type_ != NONE)
    couple(p_current_);
  return t[1];
}

void Ensemble_MTTK::nh_omega_dot(
  const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo)
{
  find_pressure_and_energy(group, box, atom, thermo);
  double f_omega, V;
  V = box.get_volume();
  if (non_hydrostatic_) {
    get_deviatoric();
    if (couple_type_ != NONE)
      couple(f_deviatoric_);
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (p_flag_[i][j]) {
        f_omega = V * (p_current_[i][j] - p_hydro_[i][j]);
        if (non_hydrostatic_)
          f_omega -= f_deviatoric_[i][j];
        f_omega /= omega_mass_[i][j];
        omega_dot_[i][j] += f_omega * dt2_;
      }
    }
  }
}

void Ensemble_MTTK::propagate_box(Box& box, Atom& atom)
{
  get_h_matrix_from_box(box);
  std::copy(&h_[0][0], &h_[0][0] + 9, &h_old_[0][0]);
  std::copy(&h_inv_[0][0], &h_inv_[0][0] + 9, &h_old_inv_[0][0]);
  propagate_box_off_diagonal();
  propagate_box_diagonal();
  propagate_box_off_diagonal();
  scale_positions(atom);
  copy_h_matrix_to_box(box);
}

void Ensemble_MTTK::propagate_box_off_diagonal()
{
  double expfac;
  if (p_flag_[0][2]) {
    expfac = exp(dt16_ * omega_dot_[0][0]);
    h_[0][2] *= expfac;
    h_[0][2] += dt8_ * (omega_dot_[0][1] * h_[1][2] + omega_dot_[0][2] * h_[2][2]);
    h_[0][2] *= expfac;
  }
  if (p_flag_[1][2]) {
    expfac = exp(dt8_ * omega_dot_[1][1]);
    h_[1][2] *= expfac;
    h_[1][2] += dt4_ * (omega_dot_[1][0] * h_[0][2] + omega_dot_[1][2] * h_[2][2]);
    h_[1][2] *= expfac;
  }
  if (p_flag_[0][2]) {
    expfac = exp(dt16_ * omega_dot_[0][0]);
    h_[0][2] *= expfac;
    h_[0][2] += dt8_ * (omega_dot_[0][1] * h_[1][2] + omega_dot_[0][2] * h_[2][2]);
    h_[0][2] *= expfac;
  }

  if (p_flag_[2][0]) {
    expfac = exp(dt16_ * omega_dot_[2][2]);
    h_[2][0] *= expfac;
    h_[2][0] += dt8_ * (omega_dot_[2][0] * h_[0][0] + omega_dot_[2][1] * h_[1][0]);
    h_[2][0] *= expfac;
  }
  if (p_flag_[1][0]) {
    expfac = exp(dt8_ * omega_dot_[1][1]);
    h_[1][0] *= expfac;
    h_[1][0] += dt4_ * (omega_dot_[1][0] * h_[0][0] + omega_dot_[1][2] * h_[2][0]);
    h_[1][0] *= expfac;
  }
  if (p_flag_[2][0]) {
    expfac = exp(dt16_ * omega_dot_[2][2]);
    h_[2][0] *= expfac;
    h_[2][0] += dt8_ * (omega_dot_[2][0] * h_[0][0] + omega_dot_[2][1] * h_[1][0]);
    h_[2][0] *= expfac;
  }

  if (p_flag_[2][1]) {
    expfac = exp(dt16_ * omega_dot_[2][2]);
    h_[2][1] *= expfac;
    h_[2][1] += dt8_ * (omega_dot_[2][0] * h_[0][1] + omega_dot_[2][1] * h_[1][1]);
    h_[2][1] *= expfac;
  }
  if (p_flag_[0][1]) {
    expfac = exp(dt8_ * omega_dot_[0][0]);
    h_[0][1] *= expfac;
    h_[0][1] += dt4_ * (omega_dot_[0][1] * h_[1][1] + omega_dot_[0][2] * h_[2][1]);
    h_[0][1] *= expfac;
  }
  if (p_flag_[2][1]) {
    expfac = exp(dt16_ * omega_dot_[2][2]);
    h_[2][1] *= expfac;
    h_[2][1] += dt8_ * (omega_dot_[2][0] * h_[0][1] + omega_dot_[2][1] * h_[1][1]);
    h_[2][1] *= expfac;
  }
}

void Ensemble_MTTK::propagate_box_diagonal()
{
  double expfac;
  expfac = exp(dt4_ * omega_dot_[0][0]);
  h_[0][0] *= expfac;
  h_[0][0] += dt2_ * (omega_dot_[0][1] * h_[1][0] + omega_dot_[0][2] * h_[2][0]);
  h_[0][0] *= expfac;
  expfac *= expfac;
  if (need_scale_[1][0])
    h_[1][0] *= expfac;
  if (need_scale_[2][0])
    h_[2][0] *= expfac;

  expfac = exp(dt4_ * omega_dot_[1][1]);
  h_[1][1] *= expfac;
  h_[1][1] += dt2_ * (omega_dot_[1][0] * h_[0][1] + omega_dot_[1][2] * h_[2][1]);
  h_[1][1] *= expfac;
  expfac *= expfac;
  if (need_scale_[0][1])
    h_[0][1] *= expfac;
  if (need_scale_[2][1])
    h_[2][1] *= expfac;

  expfac = exp(dt4_ * omega_dot_[2][2]);
  h_[2][2] *= expfac;
  h_[2][2] += dt2_ * (omega_dot_[2][0] * h_[0][2] + omega_dot_[2][1] * h_[1][2]);
  h_[2][2] *= expfac;
  expfac *= expfac;
  if (need_scale_[0][2])
    h_[0][2] *= expfac;
  if (need_scale_[1][2])
    h_[1][2] *= expfac;
}

void Ensemble_MTTK::find_thermo(
  const std::vector<Group>& group,
  const Box& box,
  const Atom& atom,
  GPU_Vector<double>& thermo,
  double* host,
  int count)
{
  Ensemble::find_thermo(
    box.get_volume(), group, atom, thermo, host, count, nullptr, host != nullptr);
}

double Ensemble_MTTK::find_current_temperature(
  const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo)
{
  if (t_current_from_thermo_) {
    t_current_from_thermo_ = false;
    return t_current;
  }
  double t = 0;
  find_thermo(group, box, atom, thermo, &t, 1);
  return t;
}

void Ensemble_MTTK::nhc_temp_integrate(
  const std::vector<Group>& group, const Box& box, Atom& atom, GPU_Vector<double>& thermo)
{
  double expfac = 0;
  for (int n = 0; n < tchain_; n++)
    Q_[n] = kB_ * t_target / (t_freq_ * t_freq_);
  Q_[0] *= temperature_dof_;

  t_current = find_current_temperature(group, box, atom, thermo);
  eta_dotdot_[0] = temperature_dof_ * kB_ * (t_current - t_target) / Q_[0];
  for (int n = 1; n < tchain_; n++)
    eta_dotdot_[n] = (Q_[n - 1] * eta_dot_[n - 1] * eta_dot_[n - 1] - kB_ * t_target) / Q_[n];
  for (int n = tchain_ - 1; n >= 0; n--) {
    expfac = exp(-dt8_ * eta_dot_[n + 1]);
    eta_dot_[n] = (expfac * eta_dot_[n] + eta_dotdot_[n] * dt4_) * expfac;
  }

  factor_eta_ = exp(-dt2_ * eta_dot_[0]);
  scale_velocity_global(factor_eta_, atom);

  t_current *= factor_eta_ * factor_eta_;
  eta_dotdot_[0] = temperature_dof_ * kB_ * (t_current - t_target) / Q_[0];
  eta_dot_[0] = (expfac * eta_dot_[0] + eta_dotdot_[0] * dt4_) * expfac;

  for (int n = 1; n < tchain_; n++) {
    expfac = exp(-dt8_ * eta_dot_[n + 1]);
    eta_dotdot_[n] = (Q_[n - 1] * eta_dot_[n - 1] * eta_dot_[n - 1] - kB_ * t_target) / Q_[n];
    eta_dot_[n] = (expfac * eta_dot_[n] + eta_dotdot_[n] * dt4_) * expfac;
  }
}

double Ensemble_MTTK::twice_cell_kinetic_energy() const
{
  double sum = 0.0;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++)
      if (p_flag_[i][j])
        sum += omega_mass_[i][j] * omega_dot_[i][j] * omega_dot_[i][j];
  }
  return sum;
}

void Ensemble_MTTK::nhc_press_integrate(const Atom& atom)
{
  double expfac = 0;
  const double kT = kB_ * (t_target < 1 ? t_for_barostat_ : t_target);
  const double nkt = (atom.number_of_atoms + 1) * kT;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (p_flag_[i][j])
        omega_mass_[i][j] = nkt / (p_freq_[i][j] * p_freq_[i][j]);
    }
  }

  for (int n = 0; n < pchain_; n++)
    Q_p_[n] = kT / (p_freq_max_ * p_freq_max_);
  for (int n = 1; n < pchain_; n++)
    eta_p_dotdot_[n] = (Q_p_[n - 1] * eta_p_dot_[n - 1] * eta_p_dot_[n - 1] - kT) / Q_p_[n];

  const double ke_omega_target = cell_dof_ * kT;
  eta_p_dotdot_[0] = (twice_cell_kinetic_energy() - ke_omega_target) / Q_p_[0];

  for (int n = pchain_ - 1; n >= 0; n--) {
    expfac = exp(-dt8_ * eta_p_dot_[n + 1]);
    eta_p_dot_[n] = (eta_p_dot_[n] * expfac + eta_p_dotdot_[n] * dt4_) * expfac;
  }

  double factor_eta_p = exp(-dt2_ * eta_p_dot_[0]);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (p_flag_[i][j])
        omega_dot_[i][j] *= factor_eta_p;
    }
  }

  eta_p_dotdot_[0] = (twice_cell_kinetic_energy() - ke_omega_target) / Q_p_[0];
  eta_p_dot_[0] = (eta_p_dot_[0] * expfac + eta_p_dotdot_[0] * dt4_) * expfac;

  for (int n = 1; n < pchain_; n++) {
    expfac = exp(-dt8_ * eta_p_dot_[n + 1]);
    eta_p_dotdot_[n] = (Q_p_[n - 1] * eta_p_dot_[n - 1] * eta_p_dot_[n - 1] - kT) / Q_p_[n];
    eta_p_dot_[n] = (eta_p_dot_[n] * expfac + eta_p_dotdot_[n] * dt4_) * expfac;
  }
}

static __global__ void gpu_scale_positions(
  int number_of_atoms,
  double hax,
  double hbx,
  double hcx,
  double hay,
  double hby,
  double hcy,
  double haz,
  double hbz,
  double hcz,
  double h_old_inv_ax,
  double h_old_inv_bx,
  double h_old_inv_cx,
  double h_old_inv_ay,
  double h_old_inv_by,
  double h_old_inv_cy,
  double h_old_inv_az,
  double h_old_inv_bz,
  double h_old_inv_cz,
  double* x,
  double* y,
  double* z)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_atoms) {
    double old_pos[3] = {x[i], y[i], z[i]};
    double frac[3], new_pos[3];
    double h_old_inv[3][3] = {
      {h_old_inv_ax, h_old_inv_bx, h_old_inv_cx},
      {h_old_inv_ay, h_old_inv_by, h_old_inv_cy},
      {h_old_inv_az, h_old_inv_bz, h_old_inv_cz}};
    double h_new[3][3] = {{hax, hbx, hcx}, {hay, hby, hcy}, {haz, hbz, hcz}};
    matrix_vector_multiply(h_old_inv, old_pos, frac);
    matrix_vector_multiply(h_new, frac, new_pos);
    x[i] = new_pos[0];
    y[i] = new_pos[1];
    z[i] = new_pos[2];
  }
}

void Ensemble_MTTK::scale_positions(Atom& atom)
{
  for (auto local_atoms : get_local_atoms(atom)) {
    if (!local_atoms.atom.number_of_atoms)
      continue;
    int n = local_atoms.atom.number_of_atoms;
    gpu_scale_positions<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      local_atoms.atom.number_of_atoms,
      h_[0][0],
      h_[0][1],
      h_[0][2],
      h_[1][0],
      h_[1][1],
      h_[1][2],
      h_[2][0],
      h_[2][1],
      h_[2][2],
      h_old_inv_[0][0],
      h_old_inv_[0][1],
      h_old_inv_[0][2],
      h_old_inv_[1][0],
      h_old_inv_[1][1],
      h_old_inv_[1][2],
      h_old_inv_[2][0],
      h_old_inv_[2][1],
      h_old_inv_[2][2],
      local_atoms.atom.position_per_atom.data(),
      local_atoms.atom.position_per_atom.data() + n,
      local_atoms.atom.position_per_atom.data() + 2 * n);
    GPU_CHECK_KERNEL
  }
}

static __global__ void gpu_nh_v_press(
  int number_of_particles,
  Fixed_Components fixed,
  double time_step,
  double* vx,
  double* vy,
  double* vz,
  double omega_dot_ax,
  double omega_dot_bx,
  double omega_dot_cx,
  double omega_dot_ay,
  double omega_dot_by,
  double omega_dot_cy,
  double omega_dot_az,
  double omega_dot_bz,
  double omega_dot_cz)
{
  double dt4 = time_step / 4;
  double dt2 = time_step / 2;
  double factor_x = exp(-dt4 * omega_dot_ax);
  double factor_y = exp(-dt4 * omega_dot_by);
  double factor_z = exp(-dt4 * omega_dot_cz);

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    double x = vx[i] * factor_x;
    double y = vy[i] * factor_y;
    double z = vz[i] * factor_z;

    const int mask = fixed(i);
    if (!(mask & 1))
      x -= dt4 * (y * omega_dot_bx + z * omega_dot_cx);
    if (!(mask & 2))
      y -= dt4 * (x * omega_dot_ay + z * omega_dot_cy);
    if (!(mask & 4))
      z -= dt2 * (x * omega_dot_az + y * omega_dot_bz);
    if (!(mask & 2))
      y -= dt4 * (x * omega_dot_ay + z * omega_dot_cy);
    if (!(mask & 1))
      x -= dt4 * (y * omega_dot_bx + z * omega_dot_cx);

    vx[i] = x * factor_x;
    vy[i] = y * factor_y;
    vz[i] = z * factor_z;
  }
}

void Ensemble_MTTK::nh_v_press(Atom& atom, const std::vector<Group>& group)
{
  for (auto local_atoms : get_local_atoms(atom)) {
    if (!local_atoms.atom.number_of_atoms)
      continue;
    int n = local_atoms.atom.number_of_atoms;
    gpu_nh_v_press<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      n,
      fixed_components(local_atoms.groups(group)),
      dt_,
      local_atoms.atom.velocity_per_atom.data(),
      local_atoms.atom.velocity_per_atom.data() + n,
      local_atoms.atom.velocity_per_atom.data() + 2 * n,
      omega_dot_[0][0],
      omega_dot_[0][1],
      omega_dot_[0][2],
      omega_dot_[1][0],
      omega_dot_[1][1],
      omega_dot_[1][2],
      omega_dot_[2][0],
      omega_dot_[2][1],
      omega_dot_[2][2]);
    GPU_CHECK_KERNEL
  }
}

void Ensemble_MTTK::initialize_before_first_step(
  const double,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  init_mttk(group, box, atom, thermo);
  if (use_barostat_ && (!std::isfinite(t_for_barostat_) || t_for_barostat_ <= 0.0))
    PRINT_INPUT_ERROR("Barostat reference temperature must be finite and positive.");
}

void Ensemble_MTTK::compute1(
  const double,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (use_barostat_)
    nhc_press_integrate(atom);

  if (use_thermostat_) {
    get_target_temp(step, number_of_steps, group, box, atom, thermo);
    nhc_temp_integrate(group, box, atom, thermo);
  }

  if (use_barostat_) {
    get_h_matrix_from_box(box);
    get_target_pressure(step, number_of_steps, group, box, atom, thermo);
    nh_omega_dot(group, box, atom, thermo);
    nh_v_press(atom, group);
  }

  if (!use_barostat_ && fixed_group == -1) {
    velocity_verlet(true, dt_, group, atom);
    return;
  }

  velocity_verlet(false, dt_, group, atom);

  if (use_barostat_)
    propagate_box(box, atom);

  velocity_verlet_x(dt_, group, atom);

  if (use_barostat_)
    propagate_box(box, atom);
}

void Ensemble_MTTK::compute2(
  const double,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  velocity_verlet(false, dt_, group, atom);

  if (use_barostat_) {
    get_h_matrix_from_box(box);
    nh_v_press(atom, group);
    nh_omega_dot(group, box, atom, thermo);
  }

  if (use_thermostat_) {
    if (use_barostat_)
      t_current_from_thermo_ = true;
    nhc_temp_integrate(group, box, atom, thermo);
  }

  if (use_barostat_)
    nhc_press_integrate(atom);

  if (full_thermo)
    find_thermo(group, box, atom, thermo);
}
