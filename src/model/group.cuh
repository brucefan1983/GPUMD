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
#include "utilities/gpu_vector.cuh"
#include <vector>

class Group
{
public:
  int number; // number of groups
  // GPU data
  GPU_Vector<int> label;    // atom label
  GPU_Vector<int> size;     // # atoms in each group
  GPU_Vector<int> size_sum; // # atoms in all previous groups
  GPU_Vector<int> contents; // atom indices sorted based on groups
  // CPU data corresponding to the above GPU data
  std::vector<int> cpu_label;
  std::vector<int> cpu_size;
  std::vector<int> cpu_size_sum;
  std::vector<int> cpu_contents;

  const int* ids(int label) const
  {
    return cpu_size[label] ? contents.data() + cpu_size_sum[label] : nullptr;
  }

  void update();
  void print_size(const int grouping_method) const;
};

struct Group_Selection {
  int count;
  const int* ids;
};

inline Group_Selection select_group(int n, const std::vector<Group>& groups, int method, int label)
{
  if (method < 0)
    return {n, nullptr};
  const auto& group = groups[method];
  return {group.cpu_size[label], group.ids(label)};
}
