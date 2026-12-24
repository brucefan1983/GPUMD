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

#pragma once
#include "integrate/ensemble.cuh"
#include "utilities/common.cuh"
#include "utilities/read_file.cuh"
#include <math.h>
#include <memory>
#include <string>
#include <vector>

class Ensemble_MTTK : public Ensemble
{
public:
  Ensemble_MTTK(const std::vector<std::string>& tokens);
  Ensemble_MTTK(void);

  void initialize_run(
    const double time_step, Atom& atom, Box& box, const std::vector<Group>& group) override;

  void initialize_before_first_step(
    const double time_step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atoms,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atoms,
    GPU_Vector<double>& thermo,
    Force& force) override;

  double t_current = 0, t_start = 0, t_stop = 0, t_target = 0;

protected:
  void initialize_nose_hoover_chains();
  virtual void init_mttk(
    const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo);
  void nhc_temp_integrate(
    const std::vector<Group>& group, const Box& box, Atom& atom, GPU_Vector<double>& thermo);
  void nhc_press_integrate(const Atom& atom);
  virtual void get_target_temp(
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo);
  virtual void get_target_pressure(
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo);
  double get_delta(const int step, const int number_of_steps);
  void get_sigma(const int step, const Box& box);
  double find_current_temperature(
    const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo);
  void find_current_pressure(
    const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo);
  virtual void find_thermo(
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo,
    double* host = nullptr,
    int count = 8);
  void get_h_matrix_from_box(Box& box);
  void copy_h_matrix_to_box(Box& box);
  void get_p_hydro();
  void get_deviatoric();
  void nh_omega_dot(
    const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo);
  void propagate_box(Box& box, Atom& atom);
  void propagate_box_off_diagonal();
  void propagate_box_diagonal();
  void scale_positions(Atom& atom);
  void nh_v_press(Atom& atom);
  void couple();

  enum { NVT, NPT, NPH };
  int ensemble_type_ = -1;
  bool use_thermostat_ = false, use_barostat_ = false;
  bool t_current_from_thermo_ = false;

  enum { NONE, XYZ, XY, YZ, XZ };
  int couple_type_ = NONE;

  // reset the reference cell for non-hydrostatic barostat
  int h0_reset_interval_ = 1000;
  // When nph, there is no target temperature. So we use the temperature of kinetic energy.
  double t_for_barostat_ = 0;
  // the 3x3 matrix of cell parameters
  double h_[3][3], h_inv_[3][3], h_old_[3][3];

  // for computing sigma
  double h_old_inv_[3][3], h_ref_inv_[3][3];
  double vol_ref_ = 0;

  double tmp1_[3][3], tmp2_[3][3];
  double sigma_[3][3], f_deviatoric_[3][3];
  double p_start_[3][3], p_stop_[3][3], p_current_[3][3], p_target_[3][3], p_hydro_[3][3];
  double p_period_[3][3], p_freq_[3][3];
  double p_freq_max_ = 0;
  double omega_dot_[3][3], omega_mass_[3][3];

  // when applying hydrostatic pressure (iso, aniso, tri),
  // we don't need to compute deviatoric force, since S-p = 0.
  bool non_hydrostatic_ = false;

  bool p_flag_[3][3]; // 1 if control P on this dim, 0 if not
  bool need_scale_[3][3];
  double dt_, dt2_, dt4_, dt8_, dt16_;

  // degrees of freedom when computing temperature
  int temperature_dof_ = 0;
  double t_freq_ = 0, t_period_ = 100;
  std::unique_ptr<double[]> Q_;
  std::unique_ptr<double[]> eta_dot_;
  std::unique_ptr<double[]> eta_dotdot_;
  std::unique_ptr<double[]> Q_p_;
  std::unique_ptr<double[]> eta_p_dot_;
  std::unique_ptr<double[]> eta_p_dotdot_;
  double factor_eta_ = 0;
  const double kB_ = 8.617333262e-5;
  // length of Nose-Hoover chain
  int tchain_ = 4, pchain_ = 4;
};
