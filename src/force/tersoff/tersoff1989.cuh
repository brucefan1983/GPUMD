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
#include "tersoff_common.cuh"
#include <stdio.h>

struct Tersoff1989_Parameters {
  double a, b, lambda, mu, beta, n, c, d, c2, d2, h, r1, r2;
  double pi_factor, one_plus_c2overd2, minus_half_over_n;
};

class Tersoff1989 : public LocalPotential
{
public:
  Tersoff1989(Partition& partition, int direction, FILE* fid, int num_of_types);

private:
  PartitionRequirements partition_requirements(const Box& box) const override;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature) override;

  Tersoff1989_Parameters ters0_{};
  Tersoff1989_Parameters ters1_{};
  Tersoff1989_Parameters ters2_{};
  Tersoff_Data data_[Partition::max_partitions];
};
