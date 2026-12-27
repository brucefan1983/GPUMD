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
#include "force/nep/nep_neighbor.cuh"
#include "force/potential.cuh"
#include "ilp_neighbor.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/nep_utilities.cuh"
#include <cstdint>
#include <stdio.h>
#include <string>
#include <vector>

std::vector<std::string> ilp_nep_files(const char* filename);

struct ILP_NEP_Status {
  NEP_Neighbor_Error nep;
  ILP_Neighbor_Status ilp;
  int invalid_type;
};

struct NEP_Data_ {
  GPU_Vector<float> f12x;
  GPU_Vector<float> f12y;
  GPU_Vector<float> f12z;
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<int> NN_radial;
  GPU_Vector<int> NL_radial;
  GPU_Vector<int> NN_angular;
  GPU_Vector<int> NL_angular;
  GPU_Vector<char> para_buffer_gpu;
  std::vector<int> cpu_NN_radial;
  std::vector<int> cpu_NN_angular;
};

struct ILP_Para {
  bool sublayer[MAX_TYPE_ILP_NEP] = {};
  float d[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float d_Seff[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float C_6[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float z0[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float lambda[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float epsilon[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float C[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float delta2inv[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float S[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float rcut_global[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
};

#define PTRQS 0
#define SMOOTH_CUTOFF 2
#define VERSION 3
#define RCR 4
#define RCA 5
#define RCIR 6
#define RCIA 7
#define MNR 8
#define MNA 9
#define NMAXR 10
#define NMAXA 11
#define LMAX 12
#define DIMA 13
#define NUML 14
#define BSR 15
#define BSA 16
#define NTS 17
#define NCR 18
#define NT 19
#define HAS_Q_222 20
#define HAS_Q_1111 21
#define HAS_Q_112 22
#define HAS_Q_123 23
#define HAS_Q_233 24
#define HAS_Q_134 25
#define H_PAR_OFFSET (HAS_Q_134 + 1)

#define SIZEOF_POINTER (UINTPTR_MAX / 255 % 255)
#define SIZEOF_INT 4
#define PTR_OFFSET (SIZEOF_POINTER / SIZEOF_INT)
#define ANNDIM 0
#define NNEUR 1
#define OUTB1 2
#define EPT 3
#define PTRC 4
#define PTRW0 (PTRC + PTR_OFFSET)
#define PTRB0 (PTRW0 + PTR_OFFSET)
#define PTRW1 (PTRB0 + PTR_OFFSET)
#define H_ANN_OFFSET (PTRW1 + PTR_OFFSET)

#define FLT_PTR(m) ((float*)*((uintptr_t*)(m)))

static_assert(PTR_OFFSET <= 2, "PTRQS must not overlap SMOOTH_CUTOFF");
static_assert(
  (H_PAR_OFFSET * SIZEOF_INT) % alignof(uintptr_t) == 0,
  "H_PAR_OFFSET must preserve pointer alignment");

class ILP_NEP : public Potential
{
public:
  struct ParaMB {
    int version = 4;
    int smooth_cutoff = 1;
    float rc_radial = 0.0f;
    float rc_angular = 0.0f;
    float rcinv_radial = 0.0f;
    float rcinv_angular = 0.0f;
    int MN_radial = 200;
    int MN_angular = 100;
    int n_max_radial = 0;
    int n_max_angular = 0;
    int L_max = 0;
    int has_q_222 = 0;
    int has_q_1111 = 0;
    int has_q_112 = 0;
    int has_q_123 = 0;
    int has_q_233 = 0;
    int has_q_134 = 0;
    int dim_angular;
    int num_L;
    int basis_size_radial = 8;
    int basis_size_angular = 8;
    int num_types_sq = 0;
    int num_c_radial = 0;
    int num_types = 0;
    float q_scaler[MAX_DIM];
  };

  struct ANN {
    int dim = 0;
    int num_neurons1 = 0;
    int num_para = 0;
    int num_para_ann = 0;
  };

  ILP_NEP(FILE*, FILE*, int, int);
  virtual ~ILP_NEP(void);

protected:
  void compute_forces(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const Force_Context& context) override;

  int neighbor_calls_ = 0;
  ILP_Para ilp_para_;
  ILP_Data ilp_data_;

private:
  void resize_workspace(int num_atoms);
  void update_neighbors(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const ILP_Layers& layers,
    const int* nep_group);
  GPU_Vector<ILP_NEP_Status> neighbor_error_;
  int num_nep_ = 0;
  int max_MN_angular_ = 0;
  int max_MN_radial_ = 0;
  int max_n_max_angular_ = 0;
  int max_dim_ = 0;
  std::vector<ParaMB> parambs_;
  std::vector<ANN> annmbs_;
  GPU_Vector<double> energy_reference_;
  char* h_parambs_;
  char* h_annmbs_;
  std::vector<int> nep_map_cpu_;
  GPU_Vector<int> nep_map_;
  std::vector<int> type_map_cpu_;
  GPU_Vector<int> type_map_;
  NEP_Data_ nep_data_;

  int ilp_group_method_ = 0;
  int ilp_sub_group_method_ = 0;
  int nep_group_method_ = 0;

  float max_nep_rc_ = 0.0f;
};

static __constant__ float Tap_coeff[8];
