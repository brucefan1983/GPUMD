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
#include "integrate/ensemble_lan.cuh"
#include "integrate/langevin_utilities.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <map>
#include <math.h>
#include <string>
#include <vector>

class Ensemble_TI_Spring : public Ensemble_LAN
{
public:
  Ensemble_TI_Spring(const std::vector<std::string>& tokens);
  ~Ensemble_TI_Spring(void) override;

  void finalize_run(const Atom& atom, const Box& box) override;

  void initialize_before_first_step(
    const double time_step,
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
    Atom& atoms,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void find_thermo(
    const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo);
  double get_espring_sum(const int number_of_atoms);
  void add_spring_force(const Box& box, Atom& atom);
  void init(const int number_of_steps, const Atom& atom, const GPU_Vector<double>& thermo);
  void find_lambda(
    const int step,
    const Box& box,
    const std::vector<Group>& group,
    Atom& atom,
    GPU_Vector<double>& thermo);
  double switch_func(double t);
  double dswitch_func(double t);

protected:
  FILE* output_file_ = nullptr;
  double lambda_ = 0, dlambda_ = 0;
  int t_equil_ = -1, t_switch_ = -1;
  double pe_, espring_;
  // this is the actual pressure, which may cause problems due to its fluctuation
  double pressure_, avg_pressure_ = 0, V_;
  // so I use the input pressure.
  double target_pressure_ = 0;
  double E_diff_ = 0, E_Ein_ = 0;
  bool auto_k_ = true;
  bool auto_switch_ = true;
  // spring constants
  std::map<std::string, double> spring_map_;
  GPU_Vector<double> gpu_k_;
  std::vector<double> cpu_k_;
  GPU_Vector<double> gpu_espring_;
  GPU_Vector<double> position_0_;
  std::vector<double> thermo_cpu_;

private:
  void close_output_file(const bool print_message);
};
