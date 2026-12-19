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
  char filename_[200];

  void accumulate_force(const int num_beads, const int num_atoms_total, Group& g);
  void find_position_bead(
    const int num_beads,
    const int num_atoms_total,
    const int max_bead_size,
    const Group& g,
    Box& box,
    const std::vector<double>& cpu_mass,
    const std::vector<double>& cpu_position_per_atom,
    std::vector<double>& mass_bead,
    std::vector<double>& xyz_bead);
  void find_rdf(const int num_beads, Box& box);

  void find_energy_and_virial(GPU_Vector<double>& virial_per_atom, GPU_Vector<double>& gpu_thermo);
  void output_line2(FILE* fid, const Box& box, double relative_step, double extra_virial);
  std::vector<double> cpu_force_per_atom_;
  TransportBuffer gpu_total_virial_;
  std::vector<double> cpu_total_virial_;
  std::vector<std::string> bead_name_;
  std::vector<double> cpu_position_bead_;
  std::vector<double> cpu_force_bead_;
  double cpu_energy_bead_;
  std::vector<double> cpu_virial_bead_;
  std::vector<double> rdf_;
  const int Ng_ = 200;
  double rc_ = 6.0;
};
