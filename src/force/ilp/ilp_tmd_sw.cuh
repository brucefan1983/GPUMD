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
#include <stdio.h>
#include <vector>

#define MAX_TYPE_ILP_TMD_SW 3

#define DELTA1 0.25
#define DELTA2 0.35

struct ILP_TMD_Para {
  float d[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float d_Seff[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float C_6[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float z0[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float lambda[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float epsilon[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float C[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float delta2inv[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float S[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
  float rcut_global[MAX_TYPE_ILP_TMD_SW][MAX_TYPE_ILP_TMD_SW];
};

struct SW2_Para {
  double A[3][3], B[3][3], a[3][3], sigma[3][3], gamma[3][3], rc[3][3];
  double lambda[3][3][3], cos0[3][3][3];
};

class ILP_TMD_SW : public Potential
{
public:
  ILP_TMD_SW(FILE*, FILE*, int, int);
  virtual ~ILP_TMD_SW(void);

  void initialize_sw_1985_1(FILE*);
  void initialize_sw_1985_2(FILE*);
  void initialize_sw_1985_3(FILE*);

protected:
  void compute_forces(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const Force_Context& context) override;

  ILP_TMD_Para ilp_para_;
  ILP_Data ilp_data_;
  SW2_Para sw2_para_;
  ILP_Intra_Data sw2_data_;
  double rc_sw_;

private:
};

static __constant__ float Tap_coeff_tmd[8];
