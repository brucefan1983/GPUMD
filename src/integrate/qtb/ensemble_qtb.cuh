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
#include "integrate/langevin_state.cuh"
#include "utilities/gpu_macro.cuh"
#include <string>
#include <vector>

class QTB_Bath
{
public:
  void
  initialize(Local_Atom_Range atoms, double Tc, double dt_input, double f_max_input, int N_f_input);
  void compute1(Local_Atom_Range atoms, double temperature);
  void compute2(Local_Atom_Range atoms);

private:
  int N_f_;
  int nfreq2_;
  int alpha_;
  int counter_mu_;

  double dt_;
  double h_timestep_;
  double fric_coef_;
  double gamma3_prefactor_;
  double last_filter_temperature_;

  std::vector<double> time_H_host_, omega_H_;
  std::vector<GPU_Vector<double>> time_H_device_;
  Atom_State<double> history_[3];
  Atom_State<double, true> fran_;
  Langevin_State local_states_;

  void update_time_filter(Local_Atom_Range atoms, double target_temperature);
  void refresh_colored_random_force(Local_Atom_Range atoms);
  void apply_half_step(Local_Atom_Range atoms);
};

class Ensemble_QTB : public Ensemble
{
public:
  Ensemble_QTB(const std::vector<std::string>& tokens);

  double get_temperature1() const;
  double get_temperature2() const;

  void initialize_run(
    const double time_step, Atom& atom, Box& box, const std::vector<Group>& group) override;

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) override;

private:
  double temperature1_ = 0.0;
  double temperature2_ = 0.0;
  double f_max_input_ = 200.0;
  int n_f_input_ = 100;

  QTB_Bath bath_;
};
