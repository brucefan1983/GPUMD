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
#include "measure/action.cuh"
#include "measure/transport/correlation.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
class Group;
class Atom;

class IC : public Action
{
public:
  bool compute_ = false;
  int sample_interval_ = 1;
  int num_correlation_steps_ = 100;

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

  IC(const std::vector<std::string>& tokens, Atom& atom);
  void parse(const std::vector<std::string>& tokens);

private:
  CorrelationHistory history_;
  int num_atoms_;
  int num_time_origins_;
  double dt_in_natural_units_;
  double dt_in_ps_;
  int target_type_ = -1;
  GPU_Vector<int> type_atom_list_;
  GPU_Vector<double> x_, y_, z_;
  GPU_Vector<double> msdx_, msdy_, msdz_;
  double charge_ = 0.0;
  double volume_ = 0.0;

  void write(const char* filename, const double temperature);
};
