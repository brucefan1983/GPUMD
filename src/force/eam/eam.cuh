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
#include <stdio.h>

#define MAX_NUM_ELEMENTS_EAM 18

struct EAM2004Zhou {
  float re_inv[MAX_NUM_ELEMENTS_EAM];
  float fe[MAX_NUM_ELEMENTS_EAM];
  float rho_e_inv[MAX_NUM_ELEMENTS_EAM];
  float rho_s_inv[MAX_NUM_ELEMENTS_EAM];
  float rho_n[MAX_NUM_ELEMENTS_EAM];
  float rho_n_inv[MAX_NUM_ELEMENTS_EAM];
  float rho_0[MAX_NUM_ELEMENTS_EAM];
  float alpha[MAX_NUM_ELEMENTS_EAM];
  float beta[MAX_NUM_ELEMENTS_EAM];
  float A[MAX_NUM_ELEMENTS_EAM];
  float B[MAX_NUM_ELEMENTS_EAM];
  float kappa[MAX_NUM_ELEMENTS_EAM];
  float lambda[MAX_NUM_ELEMENTS_EAM];
  float Fn0[MAX_NUM_ELEMENTS_EAM];
  float Fn1[MAX_NUM_ELEMENTS_EAM];
  float Fn2[MAX_NUM_ELEMENTS_EAM];
  float Fn3[MAX_NUM_ELEMENTS_EAM];
  float F0[MAX_NUM_ELEMENTS_EAM];
  float F1[MAX_NUM_ELEMENTS_EAM];
  float F2[MAX_NUM_ELEMENTS_EAM];
  float F3[MAX_NUM_ELEMENTS_EAM];
  float eta[MAX_NUM_ELEMENTS_EAM];
  float Fe[MAX_NUM_ELEMENTS_EAM];
  float rc[MAX_NUM_ELEMENTS_EAM];
};

struct EAM2006Dai {
  float A, d, c, c0, c1, c2, c3, c4, B, rc;
};

struct EAM_Data {
  GPU_Vector<float> Fp; // derivative of the density functional
  GPU_Vector<int> NN, NL;
};

class EAM : public LocalPotential
{
public:
  EAM(Partition& partition, int direction, FILE* fid, const char* name, int num_types);

private:
  PartitionRequirements partition_requirements(const Box& box) const override;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature) override;

  void initialize_eam2004zhou(FILE*, int num_types);
  void initialize_eam2006dai(FILE*);
  template <int model>
  void compute_forces(EAM_Data& data, const LocalPartition& local, const Box& box) const;

  int potential_model_;
  EAM2004Zhou eam2004zhou_{};
  EAM2006Dai eam2006dai_{};
  EAM_Data data_[Partition::max_partitions];
};
