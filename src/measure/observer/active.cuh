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
#include "force/force.cuh"
#include "measure/action.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <string>
#include <vector>
class Potential_Evaluator;
class RunInput;

class Active : public Action
{
public:
  Active(
    const std::vector<std::string>& tokens,
    const Atom& atom,
    const RunInput& run_input,
    Potential_Evaluator& evaluator,
    Force& force);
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

private:
  void parse(const std::vector<std::string>& tokens);
  int check_interval_ = 1;
  int has_velocity_ = 0;
  int has_force_ = 0;
  int has_uncertainty_ = 0;
  double threshold_ = 0.0;
  FILE* exyz_file_ = nullptr;
  FILE* out_file_ = nullptr;
  std::vector<double> cpu_uncertainty_;
  std::vector<double> position_, velocity_, force_;
  struct Statistics {
    GPU_Vector<double> mean, deviation, uncertainty;
  };
  std::vector<Statistics> statistics_;
  Potential_Evaluator& evaluator_;
  std::vector<std::unique_ptr<Potential>> auxiliary_potentials_;
  void write_frame(const double global_time, const Box& box, Atom& atom, const double uncertainty);
};
