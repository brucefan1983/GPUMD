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
#include "ilp_neighbor.cuh"
#include "utilities/gpu_vector.cuh"
#include <stdio.h>
#include <vector>

// C B N
#define MAX_TYPE_ILP_TERSOFF 3

struct ILP_CBN_Para {
  float d[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];
  float d_Seff[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF]; // d / S_R / r_eff
  float C_6[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];
  float z0[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];     // beta
  float lambda[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF]; // alpha / beta
  float epsilon[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];
  float CC[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];          // C
  float delta2inv[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];   // 1 / delta ^ 2
  float S[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF];           // scale
  float rcut_global[MAX_TYPE_ILP_TERSOFF][MAX_TYPE_ILP_TERSOFF]; // scale
};

class ILP_TERSOFF : public Potential
{
public:
  ILP_TERSOFF(FILE*, FILE*, int, int);
  virtual ~ILP_TERSOFF(void);
  double partition_cutoff() const override { return tersoff_data_.candidate_radius; }
  void compute(
    const int number_of_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>& group,
    const float) override;

  void initialize_tersoff_1988(FILE*);

protected:
  ILP_CBN_Para ilp_para_;
  ILP_Data ilp_data_;
  ILP_Intra_Data tersoff_data_;
  GPU_Vector<double> ters_;
  int ilp_group_method_ = 0;
  // rcut for Tersoff potential
  double rc_tersoff_;
  int num_types_;

private:
  GPU_Vector<double> b_, bp_;
};

static __constant__ float Tap_coeff_CBN[8];
