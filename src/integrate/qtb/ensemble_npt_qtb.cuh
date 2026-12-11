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

#include "integrate/ensemble_mttk.cuh"
#include "utilities/gpu_macro.cuh"
#include <string>
#include <vector>
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

class Ensemble_NPT_QTB : public Ensemble_MTTK
{
public:
  Ensemble_NPT_QTB(const std::vector<std::string>& tokens);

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
  int qtb_number_of_atoms_;
  int qtb_N_f_;
  int qtb_nfreq2_;
  int qtb_alpha_;
  int qtb_counter_mu_;

  double qtb_dt_;
  double qtb_h_timestep_;
  double qtb_fric_coef_;
  double qtb_f_max_natural_;
  double qtb_last_filter_temperature_;
  double qtb_f_max_ = 200.0;

  std::vector<double> qtb_time_H_host_;
  GPU_Vector<double> qtb_time_H_device_;
  GPU_Vector<double> qtb_random_array_0_;
  GPU_Vector<double> qtb_random_array_1_;
  GPU_Vector<double> qtb_random_array_2_;
  GPU_Vector<double> qtb_fran_;
  GPU_Vector<gpurandState> qtb_curand_states_;

  void init_qtb(const Atom& atom);
  void qtb_update_time_filter(const double target_temperature);
  void qtb_refresh_colored_random_force(const Atom& atom);
  void qtb_apply_half_step(Atom& atom);

protected:
  void init_mttk(
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override;
  void get_target_temp(
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override;
};
