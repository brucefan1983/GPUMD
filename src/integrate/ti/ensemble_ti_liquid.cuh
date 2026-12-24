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
#include "integrate/ensemble/ensemble_lan.cuh"
#include "utilities/gpu_scan.cuh"
#include <cstdio>
#include <string>
#include <vector>

class Ensemble_TI_Liquid : public Ensemble_LAN
{
public:
  Ensemble_TI_Liquid(const std::vector<std::string>& tokens);
  ~Ensemble_TI_Liquid(void) override;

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

  double fe(double x, const double coef[4], const double sum_spline[106], int index);
  void get_UF_sum(const int number_of_atoms);
  void add_UF_force(Box box, Atom& atom);
  double add_UF_partition_forces(Box& box, bool need_output);
  void init(const int number_of_steps, const Atom& atom);
  bool find_lambda(const int step);
  double switch_func(double t);
  double dswitch_func(double t);

protected:
  FILE* output_file_ = nullptr;
  double lambda_ = 0, dlambda_ = 0;
  int t_equil_ = -1, t_switch_ = -1;
  double sigma_sqrd_ = 1;
  double p_ = 1;
  double beta_;
  double cutoff_sq_;
  double V_;
  // The input pressure is only used when reporting the Gibbs free energy.
  double target_pressure_ = 0;
  double E_diff_ = 0, E_ref_ = 0;
  bool auto_switch_ = true;
  std::vector<GPU_Vector<double>> local_UF_;
  GPU_Vector<double> gpu_eUF_;
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_;
  GPU_Vector<int> cell_count_sum_;
  GPU_Vector<int> cell_contents_;
  GPU_Vector<double> gpu_ti_values_;

private:
  void close_output_file(const bool print_message);
};
