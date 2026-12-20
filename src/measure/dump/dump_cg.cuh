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
#include "measure/transport/transport_buffer.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
class Box;
class Atom;

class Dump_CG : public Action
{
public:
  Dump_CG(const std::vector<std::string>& tokens, std::vector<Group>& group);
  void parse(const std::vector<std::string>& tokens, std::vector<Group>& group);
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
  int dump_interval_ = 1;
  int grouping_method_ = 0;
  FILE* fid_;
  std::vector<double> cpu_force_per_atom_;
  TransportBuffer gpu_total_virial_;
  std::vector<double> cpu_total_virial_;
  std::vector<std::string> bead_name_;

  void output_line2(
    const Box& box,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& thermo,
    const double extra_virial);
  void output_beads(const Group& group, const Atom& atom, const Box& box);
};
