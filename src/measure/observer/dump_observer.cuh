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
#include "force/potential.cuh"
#include "measure/action.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <string>
#include <vector>
class Potential_Evaluator;
class RunInput;

class Dump_Observer : public Action
{
public:
  Dump_Observer(
    const std::vector<std::string>& tokens,
    const Atom& atom,
    const RunInput& run_input,
    Potential_Evaluator& evaluator);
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
  int dump_interval_thermo_ = 1;
  int dump_interval_exyz_ = 1;
  int has_velocity_ = 0;
  int has_force_ = 0;
  std::vector<FILE*> exyz_files_;
  std::vector<FILE*> thermo_files_;
  std::vector<double> cpu_force_per_atom_;
  GPU_Vector<double> gpu_total_virial_;
  std::vector<double> cpu_total_virial_;
  Potential_Evaluator& evaluator_;
  std::vector<std::unique_ptr<Potential>> auxiliary_potentials_;
  void output_line2(
    const double time,
    const Box& box,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& gpu_thermo,
    FILE* fid_);
  void write_exyz(
    const double global_time,
    const Box& box,
    Atom& atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& gpu_thermo,
    const int file_index);
};
