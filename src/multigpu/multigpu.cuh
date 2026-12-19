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

#pragma once

#ifdef USE_MULTIGPU

#include "integrate/thermo.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "utilities/gpu_stream.cuh"
#include <vector>

class Box;

class MultiGPU
{
public:
  struct Partition {
    int device_id = -1;
    GPU_Stream stream;
    Atom atom;
    std::vector<Group> group;
    GPU_Vector<double> thermo;
    Thermo thermo_calculator;
    std::vector<int> cpu_global_id;
    GPU_Vector<int> global_id;
  };

  ~MultiGPU();
  void initialize(
    const Box& box,
    const Atom& atom,
    const std::vector<Group>& group,
    int number_of_partitions,
    int partition_direction = -1);

  int number_of_partitions() const { return number_of_partitions_; }
  int partition_direction() const { return partition_direction_; }
  Partition& partition(int p) { return partitions_[p]; }

private:
  static constexpr int max_partitions = 8;
  int number_of_partitions_ = 0;
  int partition_direction_ = -1;
  Partition partitions_[max_partitions];

  void partition_atoms(const Box& box, const Atom& atom);
};

#endif
