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
#include "force/partition/partition.cuh"
#include "force/potential.cuh"

struct ADP_Data {
  GPU_Vector<double4> F_rho, rho_r, phi_r, u_r, w_r;
  GPU_Vector<double> Fp, mu, lambda;
  GPU_Vector<int> NN, NL;
};

class ADP : public LocalPotential
{
public:
  ADP(Partition& partition, int direction, const char* filename, int num_types);

private:
  PartitionRequirements partition_requirements(const Box& box) const override;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature) override;

  int nrho_, nr_;
  double drho_, dr_;
  ADP_Data data_[Partition::max_partitions];
};
