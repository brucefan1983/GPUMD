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
  int number;
  GPU_Vector<int> label;
  GPU_Vector<int> size;
  GPU_Vector<int> size_sum;
  GPU_Vector<int> contents;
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

void check_group_sizes(int method, const std::vector<int>& sizes);

__host__ __device__ inline int fixed_dimensions(int mask)
{
  return (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1);
}

struct Fixed_Components {
  const int* labels;
  int group;
  int mask;
  int moving = -1;

  __host__ __device__ int operator()(int i) const
  {
    if (!labels)
      return 0;
    const int label = labels[i];
    return label == group ? mask : (label == moving ? 7 : 0);
  }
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
