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
#include "action.cuh"
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Compute : public Action
{
public:
  int compute_temperature = 0;
  int compute_potential = 0;
  int compute_force = 0;
  int compute_virial = 0;
  int compute_jp = 0;
  int compute_jk = 0;
  int compute_momentum = 0;

  int sample_interval = 1;
  int output_interval = 1;
  int grouping_method = 0;

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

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

  Compute(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& group);

private:
  FILE* fid_;

  std::vector<GPU_Vector<double>> sums_;
  std::vector<double> cpu_group_sum_ave_;
  struct Workspace {
    GPU_Vector<double> x, y, z;
  };
  std::vector<Workspace> work_;
  void sample(
    Atom& atom,
    const std::vector<Group>& group,
    Workspace& work,
    GPU_Vector<double>& sum,
    gpuStream_t stream);

  int number_of_scalars_ = 0;

  void output_results(const double energy_transferred[], const std::vector<Group>& group);

  // Handle multiple thermal reservoirs
  void output_results_n(
    const double energy_transferred_n[], const std::vector<Group>& group, int num_thermostats);
};
