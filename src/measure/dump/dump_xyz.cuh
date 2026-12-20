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
#include "measure/parse_utilities.cuh"
#include "utilities/gpu_vector.cuh"
#include "xyz_frame_splitter.cuh"
#include <string>
#include <vector>
class Box;
class Atom;
class Group;

class Dump_XYZ : public Action
{
public:
  Dump_XYZ(
    const std::vector<std::string>& tokens,
    const std::vector<Group>& groups,
    Atom& atom,
    bool is_nep_charge);
  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);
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
  bool is_nep_charge_ = false;
  int grouping_method_ = -1;
  int group_id_ = -1;
  int dump_interval_ = 1;
  int precision_ = 1;                   // 1 = single precision, 2 = double
  bool use_unwrapped_position_ = false; // coordinates written in the pos columns
  DumpQuantities quantities_;
  bool has_spin_ = false;
  bool has_mforce_ = false;
  bool has_spin_velocity_ = false;
  int separated_ = 0;
  int split_frames_ = 0;
  XYZFrameSplitter splitter_;
  std::string filename_;
  std::string fmt_;
  FILE* fid_ = nullptr;

  std::vector<double> cpu_unwrapped_position_;
  std::vector<double> cpu_force_per_atom_;
  std::vector<double> cpu_spin_per_atom_;
  std::vector<double> cpu_mforce_per_atom_;
  std::vector<double> cpu_spin_velocity_per_atom_;
  std::vector<double> cpu_potential_per_atom_;
  std::vector<double> cpu_virial_per_atom_;
  std::vector<GPU_Vector<double>> gpu_total_virial_;
  std::vector<double> cpu_total_virial_;
  std::vector<float> cpu_charge_;
  std::vector<float> cpu_bec_;

  void read_quantity(Atom& atom, GPU_Vector<double> Atom::* quantity, std::vector<double>& data);
  void print_tensor(const char* name, const double* tensor);

  void output_line2(
    const double time,
    const Box& box,
    std::vector<Group>& group,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& gpu_thermo);
};
