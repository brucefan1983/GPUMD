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
#include "integrate/integrate.cuh"
#include "measure/action.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "nep_response.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <string>
#include <vector>
class Box;
class Atom;
class Force;
class Integrate;

class Dump_Polarizability : public Action
{
public:
  Dump_Polarizability(const std::vector<std::string>& tokens);
  void parse(const std::vector<std::string>& tokens);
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
  bool dump_ = false;
  int dump_interval_ = 1;
  std::string file_potential_;
  FILE* file_;
  GPU_Vector<double> gpu_pol_;
  std::vector<double> cpu_pol_;
  void write_polarizability(const int step);
  std::unique_ptr<NEP_Response> nep_response_;
};
