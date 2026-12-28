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

#ifdef USE_PLUMED

#pragma once
#include "force/potential.cuh"
#include "integrate/integrate.cuh"
#include "measure/action.cuh"
#include <plumed/wrapper/Plumed.h>
#include <stdio.h>
#include <string>
#include <vector>

class PLUMED : public Action
{
public:
  int step = 0;
  int interval = 1;
  int use_plumed = 0;

  PLUMED(const std::vector<std::string>& tokens);

  void parse(const std::vector<std::string>& tokens);
  void init(const double ts, const double T);

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void setup_force(
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void reapply_force(int, const std::vector<Group>&, Atom&, Box&, Force&) override;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void post_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    Atom& atom,
    Box& box) override;

protected:
  enum class PathMode { none, coordinate_mean, cv_mean };
  PathMode path_mode_ = PathMode::none;
  double contraction_ = 1.0;
  int beads_ = 0;
  int physical_atoms_ = 0;
  bool variable_cell_ = false;
  bool temperature_ramp_ = false;
  double initial_box_h_[9] = {};
  GPU_Vector<double*> bead_positions_;
  GPU_Vector<double*> bead_forces_;
  GPU_Vector<double*> bead_virials_;
  GPU_Vector<double> path_work_;

  int n_atom_;
  int restart_;
  int stop_flag_;
  double time_step_;
  double bias_energy_;
  std::string input_file_;
  std::string output_file_;
  std::vector<double> cpu_m_vector_;
  std::vector<double> cpu_b_vector_;
  std::vector<double> cpu_f_vector_;
  std::vector<double> cpu_q_vector_;
  std::vector<double> cpu_v_vector_;
  plumed plumed_main_;

  bool uses_path_bias() const { return path_mode_ != PathMode::none; }
  void prepare_path(Integrate& integrate, Atom& atom, Box& box);
  void calculate_path(int plumed_step, Box& box);
  void calculate(int plumed_step, Box& box, Atom& atom);

private:
  GPU_Vector<double> force_delta_;
  void apply_bias(Atom& atom, bool reapply);
};

#endif
