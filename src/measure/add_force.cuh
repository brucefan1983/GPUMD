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
#include <string>
#include <vector>

class Add_Force : public Action
{
public:
  Add_Force(const std::vector<std::string>& tokens, const std::vector<Group>& group);

  bool uses_group_table() const { return !table_file_.empty(); }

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
  void apply_force(const int md_step, std::vector<Group>& group, Atom& atom);

  int table_length_ = 0;
  std::vector<double> force_table_;
  int grouping_method_ = 0;
  int group_id_ = 0;

  std::string table_file_;
  GPU_Vector<double> group_table_;
  int first_component_ = 0;
  int num_components_ = 1;
  double offset_fs_ = 0.0;
  double time_step_fs_ = 0.0;
  double interval_fs_ = 0.0;
};
