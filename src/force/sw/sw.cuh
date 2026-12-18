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
#include "force/many_body.cuh"
#include "force/potential.cuh"
#include <stdio.h>

class SW : public LocalPotential
{
public:
  SW(Partition& partition, int direction, FILE* fid, int num_of_types);

private:
  PartitionRequirements partition_requirements(const Box& box) const override;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature) override;

  int num_types_;
  GPU_Vector<double> pair_params_[Partition::max_partitions];
  GPU_Vector<double> triplet_params_[Partition::max_partitions];
  ManyBodyData data_[Partition::max_partitions];
};
