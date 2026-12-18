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
#include "force/dftd3/dftd3.cuh"
#include "force/partition/partition.cuh"
#include "force/potential.cuh"
#include "nep_neighbor.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>

class RunInput;

struct NEP_Parameters {
  struct ParaMB {
    bool use_typewise_cutoff_zbl = false;
    float typewise_cutoff_zbl_factor = 0.0f;
    int model_type = 0; // 0=potential, 3=temperature-dependent free energy
    float rc_radial_max = 0.0f;
    float rc_radial[NUM_ELEMENTS];  // radial cutoff
    float rc_angular[NUM_ELEMENTS]; // angular cutoff
    int MN_radial = 200;
    int MN_angular = 100;
    int n_max_radial = 0;  // n_radial = 0, 1, 2, ..., n_max_radial
    int n_max_angular = 0; // n_angular = 0, 1, 2, ..., n_max_angular
    int L_max = 0;         // l = 0, 1, 2, ..., L_max
    int dim_angular;
    int has_q_222 = 0;
    int has_q_1111 = 0;
    int has_q_112 = 0;
    int has_q_123 = 0;
    int has_q_233 = 0;
    int has_q_134 = 0;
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
};

struct NEP_Data {
  GPU_Vector<NEP_Neighbor_Error> neighbor_error;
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

  void reserve_descriptors(size_t centers, const NEP_Parameters::ParaMB& paramb, int dim)
  {
    if (centers * dim > Fp.size()) {
      Fp.resize(centers * dim);
      sum_fxyz.resize(
        centers * (paramb.n_max_angular + 1) * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
    }
  }
};

class NEP : public LocalPotential
{
public:
  using ParaMB = NEP_Parameters::ParaMB;
  using ANN = NEP_Parameters::ANN;
  using ZBL = NEP_Parameters::ZBL;

  bool is_temperature_dependent() const override { return paramb_.model_type == 3; }

  NEP(Partition& partition, int direction, const char* file_potential, const RunInput& run_input);

private:
  PartitionRequirements partition_requirements(const Box& box) const override;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature) override;

  struct SmallBoxData {
    GPU_Vector<int> NN_radial, NL_radial, NN_angular, NL_angular;
    GPU_Vector<float> r12;
  };

  ParaMB paramb_;
  ANN annmb_[Partition::max_partitions];
  ZBL zbl_;
  NEP_Data nep_data_[Partition::max_partitions];
  SmallBoxData small_box_;
  std::unique_ptr<DFTD3> dftd3_;

  template <bool use_temperature>
  void compute_partition(int p, const LocalPartition& part, const Box& box, float temperature);
  void compute_small_box(int p, const AtomArrays& atoms, const Box& box, int N, float temperature);
  void resize_center_workspace(int p, size_t center);
  void update_potential(float* parameters, ANN& ann);
};
