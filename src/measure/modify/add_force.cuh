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
#include <array>
#include <string>
#include <vector>

struct Force_Table {
  int method = 0;
  int group = 0;
  std::vector<std::array<double, 3>> values;

  void parse_group(
    const std::vector<std::string>& tokens, const std::vector<Group>& groups, bool allow_all);
  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);
  const std::array<double, 3>& at(int step) const { return values[step % values.size()]; }
};

class Add_Force : public Action
{
public:
  Add_Force(const std::vector<std::string>& tokens, const std::vector<Group>& group);

  bool uses_time_table() const { return !table_file_.empty(); }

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
  Force_Table table_;
  std::string table_file_;
  std::vector<GPU_Vector<double>> time_tables_;
  int table_length_ = 0;
  int first_component_ = 0;
  int num_components_ = 1;
  size_t row_width_ = 0;
  double offset_fs_ = 0.0;
  double time_step_fs_ = 0.0;
  double interval_fs_ = 0.0;

  void apply_force(int step, const std::vector<Group>& group, const Local_Atoms& local_atoms);
};
