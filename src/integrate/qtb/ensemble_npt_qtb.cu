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
NPT-QTB: Parrinello-Rahman barostat (MTTK) with QTB colored noise thermostat.
Equivalent to LAMMPS fix nph + fix qtb.
[1] Dammak, T., et al. Phys. Rev. Lett. 103, 190601 (2009).
[2] Martyna, G. J., et al. J. Chem. Phys. 101, 4177 (1994).

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_npt_qtb.cuh"
#include "utilities/read_file.cuh"
#include <climits>

Ensemble_NPT_QTB::Ensemble_NPT_QTB(const std::vector<std::string>& tokens)
{
  const int num_params = tokens.size();
  // NPT-QTB: barostat on, NHC thermostat off (QTB replaces it)
  ensemble_type_ = NPH;
  use_barostat_ = false; // will be set true only when a pressure direction is parsed
  use_thermostat_ = false;

  // QTB defaults
  qtb_f_max_ = 200.0;
  int qtb_n_f_input = 100;

  // Parse parameters: npt_qtb <pressure_args> temp <T1> <T2> tperiod <tp> [f_max ...] [N_f ...]
  // [seed ...]
  int i = 2; // skip "ensemble" and "npt_qtb"
  while (i < num_params) {
    if (tokens[i] == "iso" || tokens[i] == "aniso" || tokens[i] == "tri") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("iso/aniso/tri requires <p_start> <p_stop>.");
      if (!is_valid_real(tokens[i + 1], &p_start_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_start.");
      p_start_[1][1] = p_start_[2][2] = p_start_[0][0];
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for p_stop.");
      p_stop_[1][1] = p_stop_[2][2] = p_stop_[0][0];
      p_flag_[0][0] = p_flag_[1][1] = p_flag_[2][2] = true;
      use_barostat_ = true;
      if (tokens[i] == "iso")
        couple_type_ = XYZ;
      if (tokens[i] == "tri") {
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++)
            if (a != b) {
              p_start_[a][b] = 0;
              p_stop_[a][b] = 0;
              p_flag_[a][b] = true;
              need_scale_[a][b] = false;
            }
      }
      i += 3;
    } else if (tokens[i] == "x") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("x requires <p_start> <p_stop>.");
      if (!is_valid_real(tokens[i + 1], &p_start_[0][0]))
        PRINT_INPUT_ERROR("Wrong p_start for x.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[0][0]))
        PRINT_INPUT_ERROR("Wrong p_stop for x.");
      p_flag_[0][0] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "y") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("y requires <p_start> <p_stop>.");
      if (!is_valid_real(tokens[i + 1], &p_start_[1][1]))
        PRINT_INPUT_ERROR("Wrong p_start for y.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[1][1]))
        PRINT_INPUT_ERROR("Wrong p_stop for y.");
      p_flag_[1][1] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "z") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("z requires <p_start> <p_stop>.");
      if (!is_valid_real(tokens[i + 1], &p_start_[2][2]))
        PRINT_INPUT_ERROR("Wrong p_start for z.");
      if (!is_valid_real(tokens[i + 2], &p_stop_[2][2]))
        PRINT_INPUT_ERROR("Wrong p_stop for z.");
      p_flag_[2][2] = 1;
      non_hydrostatic_ = 1;
      use_barostat_ = true;
      i += 3;
    } else if (tokens[i] == "pperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("pperiod requires a value.");
      if (!is_valid_real(tokens[i + 1], &p_period_[0][0]))
        PRINT_INPUT_ERROR("Wrong inputs for pperiod.");
      if (p_period_[0][0] < 200)
        PRINT_INPUT_ERROR("pperiod should >= 200 timestep.");
      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
          p_period_[a][b] = p_period_[0][0];
      i += 2;
    } else if (tokens[i] == "temp") {
      if (i + 2 >= num_params)
        PRINT_INPUT_ERROR("temp requires two values: <T_start> <T_stop>.");
      if (!is_valid_real(tokens[i + 1], &t_start))
        PRINT_INPUT_ERROR("Wrong t_start.");
      if (!is_valid_real(tokens[i + 2], &t_stop))
        PRINT_INPUT_ERROR("Wrong t_stop.");
      if (t_start <= 0)
        PRINT_INPUT_ERROR("t_start should > 0.");
      if (t_stop <= 0)
        PRINT_INPUT_ERROR("t_stop should > 0.");
      t_target = t_start;
      i += 3;
    } else if (tokens[i] == "tperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("tperiod requires a value.");
      if (!is_valid_real(tokens[i + 1], &t_period_))
        PRINT_INPUT_ERROR("Wrong tperiod.");
      if (t_period_ <= 0)
        PRINT_INPUT_ERROR("tperiod should > 0.");
      i += 2;
    } else if (tokens[i] == "f_max") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("f_max requires a value.");
      if (!is_valid_real(tokens[i + 1], &qtb_f_max_))
        PRINT_INPUT_ERROR("f_max should be a number.");
      if (qtb_f_max_ <= 0)
        PRINT_INPUT_ERROR("f_max should > 0.");
      i += 2;
    } else if (tokens[i] == "N_f") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("N_f requires a value.");
      if (!is_valid_int(tokens[i + 1], &qtb_n_f_input))
        PRINT_INPUT_ERROR("N_f should be an integer.");
      if (qtb_n_f_input <= 0 || qtb_n_f_input > INT_MAX / 2)
        PRINT_INPUT_ERROR("N_f must be positive and 2 * N_f must fit in an integer.");
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Unknown npt_qtb keyword.");
    }
  }

  if (t_start <= 0 || t_stop <= 0)
    PRINT_INPUT_ERROR("npt_qtb requires temp <T_start> <T_stop>.");
  if (!use_barostat_)
    PRINT_INPUT_ERROR("npt_qtb requires pressure specification (iso/aniso/tri/x/y/z).");

  qtb_N_f_ = qtb_n_f_input;

  // Print summary
  printf("Use NPT-QTB ensemble for this run.\n");
  printf("    Parrinello-Rahman barostat + quantum thermal bath thermostat.\n");
  printf("    QTB temperature: t_start=%g K, t_stop=%g K\n", t_start, t_stop);
  printf("    QTB tperiod=%g timesteps\n", t_period_);
  printf("    QTB f_max=%g ps^-1, N_f=%d\n", qtb_f_max_, qtb_N_f_);

  const char* sc[3][3] = {{"xx", "xy", "xz"}, {"yx", "yy", "yz"}, {"zx", "zy", "zz"}};
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++)
      if (p_flag_[a][b])
        printf(
          "    %s: p_start=%g, p_stop=%g, pperiod=%g\n",
          sc[a][b],
          p_start_[a][b],
          p_stop_[a][b],
          p_period_[a][b]);
}

void Ensemble_NPT_QTB::initialize_before_first_step(
  double time_step,
  int steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  // Call parent init for barostat setup
  Ensemble_MTTK::initialize_before_first_step(time_step, steps, group, box, atom, thermo);
  // Then initialize QTB
  bath_.initialize(get_local_atoms(atom), t_period_, dt_, qtb_f_max_, qtb_N_f_);
}

void Ensemble_NPT_QTB::get_target_temp(
  const int step,
  const int number_of_steps,
  const std::vector<Group>&,
  const Box&,
  const Atom&,
  GPU_Vector<double>&)
{
  t_target = t_start + (t_stop - t_start) * get_delta(step, number_of_steps);
}

// Integration scheme:
// compute1: press_chain -> QTB_half_kick -> barostat_v -> verlet_v -> box -> verlet_x -> box
// compute2: verlet_v -> barostat_v -> omega_dot -> QTB_half_kick -> press_chain -> thermo

void Ensemble_NPT_QTB::compute1(
  const double,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  // 1. Pressure chain thermostat (for barostat DOF)
  nhc_press_integrate(atom);

  // 2. QTB thermostat half-kick (replaces nhc_temp_integrate)
  get_target_temp(step, number_of_steps, group, box, atom, thermo);
  bath_.compute1(get_local_atoms(atom), t_target);

  // 3. Barostat: update omega_dot and scale velocities
  get_h_matrix_from_box(box);
  get_target_pressure(step, number_of_steps, group, box, atom, thermo);
  nh_omega_dot(group, box, atom, thermo);
  nh_v_press(atom);

  // 4. Velocity Verlet half-step (velocity)
  velocity_verlet_v(dt_, group, atom);

  // 5. Propagate box
  propagate_box(box, atom);

  // 6. Velocity Verlet (position)
  velocity_verlet_x(dt_, group, atom);

  // 7. Propagate box again
  propagate_box(box, atom);
}

void Ensemble_NPT_QTB::compute2(
  const double,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  // 1. Velocity Verlet half-step (velocity)
  velocity_verlet_v(dt_, group, atom);

  // 2. Barostat: scale velocities and update omega_dot
  get_h_matrix_from_box(box);
  nh_v_press(atom);
  nh_omega_dot(group, box, atom, thermo);

  // 3. QTB thermostat half-kick (replaces nhc_temp_integrate)
  bath_.compute2(get_local_atoms(atom));

  // 4. Pressure chain thermostat
  nhc_press_integrate(atom);

  // 5. Compute thermodynamic quantities
  find_thermo(group, box, atom, thermo);
}
