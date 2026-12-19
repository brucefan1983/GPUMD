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
#include "utilities/common.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"

class RunInput;

struct NEP_MULTIGPU_Data {
  GPU_Vector<float> f12x; // 3-body or manybody partial forces
  GPU_Vector<float> f12y; // 3-body or manybody partial forces
  GPU_Vector<float> f12z; // 3-body or manybody partial forces
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<double> energy_reference;
  GPU_Vector<int> NN_radial;    // radial neighbor list
  GPU_Vector<int> NL_radial;    // radial neighbor list
  GPU_Vector<int> NN_angular;   // angular neighbor list
  GPU_Vector<int> NL_angular;   // angular neighbor list
  GPU_Vector<float> parameters; // parameters to be optimized
  GPU_Vector<int> cell_count;
  GPU_Vector<int> cell_count_sum;
  GPU_Vector<int> cell_contents;

  GPU_Vector<NEP_Neighbor_Error> neighbor_error;
  GPU_Vector<int> type;
  GPU_Vector<float> position;
  GPU_Vector<double> force;
  GPU_Vector<double> potential;
  GPU_Vector<double> virial;

  /*
  M0   M1                   M2
  |----|--------------------|----|
  0    N1                   N2   N3
    N4                         N5
  using coordinate for [0, N3)
  compute neighbor list, descriptor, and partial force for [N4, N5)
  compute force for [N1 N2)
  */

  int N1, N2, N3, N4, N5; // for local system
  int M0, M1, M2;         // for global system
  gpuStream_t stream;
  GPU_Exclusive_Scan scan;
};

struct NEP_TEMP_Data {
  int num_atoms_per_gpu;
  std::vector<int> cell_count_sum_cpu;
  GPU_Vector<int> cell_count;
  GPU_Vector<int> cell_count_sum;
  GPU_Vector<int> cell_contents;
  GPU_Vector<int> type;
  GPU_Vector<float> position;
  GPU_Vector<double> force;
  GPU_Vector<double> potential;
  GPU_Vector<double> virial;
};

class NEP_MULTIGPU : public Potential
{
public:
  struct ParaMB {
    bool use_typewise_cutoff_zbl = false;
    float typewise_cutoff_zbl_factor = 0.0f;
    int num_gpus = 1;
    int model_type = 0; // 0=potential, 3=temperature-dependent free energy
    int smooth_cutoff = 1;
    float rc_radial_max = 0.0f;
    float rc_radial[NUM_ELEMENTS];  // radial cutoff
    float rc_angular[NUM_ELEMENTS]; // angular cutoff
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
  };

  struct ANN {
    int dim = 0;                   // dimension of the descriptor
    int num_neurons1 = 0;          // number of neurons in the 1st hidden layer
    int num_para = 0;              // number of parameters
    int num_para_ann = 0;          // number of parameters for the ANN part
    const float* w0[NUM_ELEMENTS]; // weight from the input layer to the hidden layer
    const float* b0[NUM_ELEMENTS]; // bias for the hidden layer
    const float* w1[NUM_ELEMENTS]; // weight from the hidden layer to the output layer
    const float* b1;               // bias for the output layer
    const float* c_type_pair;
    const float* q_scaler;
    const double* energy_reference = nullptr;
  };

  struct ZBL {
    bool enabled = false;
    bool flexible = false;
    float rc_inner = 1.0f;
    float rc_outer = 2.0f;
    float para[550];
    int atomic_numbers[NUM_ELEMENTS];
    int num_types;
  };

  NEP_MULTIGPU(
    const int num_gpus,
    const char* file_potential,
    const int num_atoms,
    const int partition_direction,
    const RunInput& run_input);
  virtual ~NEP_MULTIGPU(void);
  void compute(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float temperature) override;

  bool is_temperature_dependent() const override { return paramb_.model_type == 3; }

private:
  ParaMB paramb_;
  ANN annmb_[16];
  ZBL zbl_;
  NEP_MULTIGPU_Data nep_data_[16];
  NEP_TEMP_Data nep_temp_data_;
  GPU_Pinned_Vector<NEP_Neighbor_Error> neighbor_errors_;

  int partition_direction_ = -1;

  template <bool use_temperature>
  void compute_impl(
    const int N,
    const float temperature,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);

  void allocate_memory();
  void update_potential(float* parameters, ANN& ann);
  void initialize_dftd3(const RunInput& run_input);
};
