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
#include <vector>

// C, h-BN, TMD
struct ILP_NEP_Status {
  NEP_Neighbor_Error nep;
  ILP_Neighbor_Status ilp;
  int invalid_type;
};

// this nep data struct is just for ILP+NEP potential
struct NEP_Data_ {
  GPU_Vector<float> f12x; // 3-body or manybody partial forces
  GPU_Vector<float> f12y; // 3-body or manybody partial forces
  GPU_Vector<float> f12z; // 3-body or manybody partial forces
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<int> NN_radial;  // radial neighbor list
  GPU_Vector<int> NL_radial;  // radial neighbor list
  GPU_Vector<int> NN_angular; // angular neighbor list
  GPU_Vector<int> NL_angular; // angular neighbor list
  GPU_Vector<char> para_buffer_gpu;
  std::vector<int> cpu_NN_radial;
  std::vector<int> cpu_NN_angular;
};

struct ILP_Para {
  float d[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float d_Seff[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP]; // d / S_R / r_eff
  float C_6[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float z0[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];     // beta
  float lambda[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP]; // alpha / beta
  float epsilon[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float C[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];
  float delta2inv[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];   // 1 / delta ^ 2
  float S[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP];           // scale
  float rcut_global[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP]; // scale
};

// define paramb memory location
#define PTRQS 0                      // q_scaler pointer (words 0..1)
#define SMOOTH_CUTOFF 2              // smooth_cutoff (reuses padding word 2)
#define VERSION 3                    // nep version
#define RCR 4                        // rc_radial
#define RCA 5                        // rc_angular
#define RCIR 6                       // rcinv_radial
#define RCIA 7                       // rcinv_angular
#define MNR 8                        // MN_radial
#define MNA 9                        // MN_angular
#define NMAXR 10                     // n_max_radial
#define NMAXA 11                     // n_max_angular
#define LMAX 12                      // L_max
#define DIMA 13                      // dim_angular
#define NUML 14                      // num_L
#define BSR 15                       // basis_size_radial
#define BSA 16                       // basis_size_angular
#define NTS 17                       // num_types_sq
#define NCR 18                       // num_c_radial
#define NT 19                        // num_types
#define HAS_Q_222 20                 // has_q_222
#define HAS_Q_1111 21                // has_q_1111
#define HAS_Q_112 22                 // has_q_112
#define HAS_Q_123 23                 // has_q_123
#define HAS_Q_233 24                 // has_q_233
#define HAS_Q_134 25                 // has_q_134
#define H_PAR_OFFSET (HAS_Q_134 + 1) // size of the parameter header in 4-byte words

// define annmb memory location
#define SIZEOF_POINTER (UINTPTR_MAX / 255 % 255) // size of pointer
#define SIZEOF_INT 4                             // size of int
#define PTR_OFFSET (SIZEOF_POINTER / SIZEOF_INT) // ptr offset by int ptr
#define ANNDIM 0                                 // ann dim
#define NNEUR 1                                  // num_neurous1
#define OUTB1 2                                  // bias for output layer
#define EPT 3                                    // empty
#define PTRC 4                                   // pointer of c
#define PTRW0 (PTRC + PTR_OFFSET)                // pointer of w0 of type0
#define PTRB0 (PTRW0 + PTR_OFFSET)               // pointer of b0 of type0
#define PTRW1 (PTRB0 + PTR_OFFSET)               // pointer of w1 of type0
#define H_ANN_OFFSET (PTRW1 + PTR_OFFSET)        // ptr offset of head of annmb

#define FLT_PTR(m) ((float*)*((uintptr_t*)(m)))

static_assert(PTR_OFFSET <= 2, "PTRQS must not overlap SMOOTH_CUTOFF");
static_assert(
  (H_PAR_OFFSET * SIZEOF_INT) % alignof(uintptr_t) == 0,
  "H_PAR_OFFSET must preserve pointer alignment");

class ILP_NEP : public Potential
{
public:
  struct ParaMB {
    int version = 4; // NEP version
    int smooth_cutoff = 1;
    float rc_radial = 0.0f;     // radial cutoff
    float rc_angular = 0.0f;    // angular cutoff
    float rcinv_radial = 0.0f;  // inverse of the radial cutoff
    float rcinv_angular = 0.0f; // inverse of the angular cutoff
    int MN_radial = 200;
    int MN_angular = 100;
    int n_max_radial = 0;  // n_radial = 0, 1, 2, ..., n_max_radial
    int n_max_angular = 0; // n_angular = 0, 1, 2, ..., n_max_angular
    int L_max = 0;         // l = 0, 1, 2, ..., L_max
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
    int dim = 0;          // dimension of the descriptor
    int num_neurons1 = 0; // number of neurons in the 1st hidden layer
    int num_para = 0;     // number of parameters
    int num_para_ann = 0; // number of parameters for the ANN part
  };

  ILP_NEP(FILE*, FILE*, int, int);
  virtual ~ILP_NEP(void);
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

protected:
  ILP_Para ilp_para_;
  ILP_Data ilp_data_;

private:
  void update_neighbors(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const int* layer,
    const int* sublayer,
    const int* nep_group);
  GPU_Vector<ILP_NEP_Status> neighbor_error_;
  int num_nep_ = 0;           // number of NEP file
  int max_MN_angular_ = 0;    // max of parambs_[i].MN_angular
  int max_MN_radial_ = 0;     // max of parambs_[i].MN_radial
  int max_n_max_angular_ = 0; // max of parambs_[i].n_max_angular
  int max_dim_ = 0;           // max of annmbs_[i].dim
  std::vector<ParaMB> parambs_;
  std::vector<ANN> annmbs_;
  GPU_Vector<double> energy_reference_;
  char* h_parambs_;               // pointer to the head of parambs_ in gpu
  char* h_annmbs_;                // pointer to the head of annmbs_ in gpu
  std::vector<int> nep_map_cpu_;  // map nep group to nep parameters (cpu)
  GPU_Vector<int> nep_map_;       // map nep group to nep parameters (gpu)
  std::vector<int> type_map_cpu_; // map ilp type to nep type (cpu)
  GPU_Vector<int> type_map_;      // map ilp type to nep type (gpu)
  NEP_Data_ nep_data_;

  // two group methods for ilp and nep
  int ilp_group_method_ = 0;
  int ilp_sub_group_method_ = 0;
  int nep_group_method_ = 0;

  // true if element type is in the sublayer
  GPU_Vector<bool> sublayer_flag_gpu_;

  // save max nep rcut to make sure pbc
  float max_nep_rc_ = 0.0f;
};

static __constant__ float Tap_coeff[8];
