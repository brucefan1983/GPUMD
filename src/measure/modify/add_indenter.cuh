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
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

class Add_Indenter : public Action
{
public:
  Add_Indenter(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  ~Add_Indenter() override;

  const std::string& get_filename() const { return filename_; }

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void setup_force(
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

private:
  void apply_force(const int step, const std::vector<Group>& group, Atom& atom, const Box& box);

  int grouping_method_ = -1;
  int group_id_ = -1;
  int axis_ = -1; // -1 for a sphere; 0, 1, 2 for a cylinder axis or plane normal
  int side_ = 0;  // 0 for sphere/cylinder; +1 or -1 for the plane force direction
  int sample_interval_ = 1;
  int output_interval_ = 1;
  int num_samples_ = 0;
  double stiffness_ = 0.0;
  double radius_ = 0.0;
  double origin_[3] = {0.0, 0.0, 0.0};
  double velocity_[3] = {0.0, 0.0, 0.0}; // A/fs
  double elapsed_time_ = 0.0;            // fs since the beginning of this run
  double time_sum_ = 0.0;
  struct Workspace {
    GPU_Vector<double> partial, total;
  };
  std::vector<Workspace> work_;
  GPU_Pinned_Vector<double> window_;
  void apply_local(
    const std::vector<Group>& group,
    Atom& atom,
    const Box& box,
    const double center[3],
    bool sample,
    Workspace& work,
    gpuStream_t stream);
  std::string filename_;
  FILE* output_ = nullptr;
};
