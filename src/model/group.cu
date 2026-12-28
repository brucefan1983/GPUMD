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

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "group.cuh"
#include "utilities/error.cuh"
#include <cstdio>
#include <string>
#include <vector>

void check_group_sizes(int method, const std::vector<int>& sizes)
{
  for (int id = 0; id < static_cast<int>(sizes.size()); ++id) {
    if (sizes[id] == 0) {
      const std::string message = "Group " + std::to_string(id) + " of grouping method " +
                                  std::to_string(method) +
                                  " is empty. Group IDs must be consecutive and start at zero.";
      PRINT_INPUT_ERROR(message.c_str());
    }
  }
}

void Group::update()
{
  cpu_size.assign(number, 0);
  for (const int group_id : cpu_label) {
    ++cpu_size[group_id];
  }

  cpu_size_sum.resize(number);
  int sum = 0;
  for (int m = 0; m < number; ++m) {
    cpu_size_sum[m] = sum;
    sum += cpu_size[m];
  }

  const int N = static_cast<int>(cpu_label.size());
  cpu_contents.resize(N);
  std::vector<int> offset = cpu_size_sum;
  for (int n = 0; n < N; ++n) {
    cpu_contents[offset[cpu_label[n]]++] = n;
  }
}

void Group::print_size(const int grouping_method) const
{
  if (number == 1) {
    printf("There is only one group of atoms in grouping method %d.\n", grouping_method);
  } else {
    printf("There are %d groups of atoms in grouping method %d.\n", number, grouping_method);
  }
  for (int m = 0; m < number; ++m) {
    printf("    %d atoms in group %d.\n", cpu_size[m], m);
  }
}
