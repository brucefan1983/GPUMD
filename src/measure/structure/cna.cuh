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
#include "structure_partition.cuh"
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;
class Integrate;

class CNA : public Action
{
public:
  CNA(const std::vector<std::string>& tokens, const std::vector<Group>& groups);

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
  int sampling_interval_ = 100;
  bool adaptive_ = true;
  bool diamond_ = false;
  double rc_ = 6.0;
  int grouping_method_ = -1;
  int group_id_ = -1;
  FILE* fid_ = nullptr;

  struct Workspace {
    GPU_Vector<int> phase_counts, nn4_idx;
  };
  std::vector<Workspace> work_;
  std::vector<int> counts_, partial_;

  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);
  void find_cna(
    const int N,
    const Box& box,
    const GPU_Vector<double>& position,
    const int num_selected,
    const int* selected_atoms,
    Structure_Cells& grid,
    Workspace& work);
};
