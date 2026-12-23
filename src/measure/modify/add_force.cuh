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

  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);
  const std::array<double, 3>& at(int step) const { return values[step % values.size()]; }
};

class Add_Force : public Action
{
public:
  Add_Force(const std::vector<std::string>& tokens, const std::vector<Group>& group);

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
  void apply_force(int step, const std::vector<Group>& groups, Atom& atom, gpuStream_t stream);
};
