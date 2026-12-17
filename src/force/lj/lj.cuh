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
#include "force/potential.cuh"
#include "force/partition/partition.cuh"
#include <stdio.h>

struct LJ_Para {
  static constexpr int max_types = 10;
  float s6e4[max_types][max_types];
  float s12e4[max_types][max_types];
  float cutoff_square[max_types][max_types];
};

class LJ : public Potential
{
protected:
  LJ(const Partition& partition, FILE* fid, int num_types);
  PartitionRequirements partition_requirements(const Box& box) const;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature);

private:
  LJ_Para lj_para_;
};
