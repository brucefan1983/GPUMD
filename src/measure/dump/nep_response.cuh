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
#include "measure/observer/nep_measurement.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include <vector>

class NEP_Response
{
public:
  struct ParaMB {
    float rc_radial_max = 0.0f;
    float rc_radial[NUM_ELEMENTS];
    float rc_angular[NUM_ELEMENTS];
    int MN_radial = 200;
    int smooth_cutoff = 1;
    int MN_angular = 100;
    int n_max_radial = 0;
    int n_max_angular = 0;
    int L_max = 0;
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
    int dim = 0;
    int num_neurons1 = 0;
    int num_para = 0;
    const float* w0[NUM_ELEMENTS];
    const float* b0[NUM_ELEMENTS];
    const float* w1[NUM_ELEMENTS];
    const float* b1;
    const float* c_type_pair;
    int pol_offset = 0;
    const float* q_scaler;
  };

  explicit NEP_Response(const NEP_Model_File& model);
  static const char* type_error()
  {
    return "There is atom in model.xyz that is not allowed in the response NEP.";
  }
  void set_types(const std::vector<int>& type, bool distributed);
  double cutoff() const { return paramb_.rc_radial_max; }
  bool is_dipole() const;
  bool is_polarizability() const;

  const GPU_Vector<double>&
  compute(Box& box, const GPU_Vector<double>& position, MultiGPU::Partition* part);

private:
  struct Data {
    GPU_Vector<float> f12x;
    GPU_Vector<float> f12y;
    GPU_Vector<float> f12z;
    GPU_Vector<float> Fp;
    GPU_Vector<float> sum_fxyz;
    GPU_Vector<int> NN_radial;
    GPU_Vector<int> NL_radial;
    GPU_Vector<int> NN_angular;
    GPU_Vector<int> NL_angular;
    GPU_Vector<float> parameters;
  } data_;

  struct Small_Box_Data {
    GPU_Vector<int> NN_radial;
    GPU_Vector<int> NL_radial;
    GPU_Vector<int> NN_angular;
    GPU_Vector<int> NL_angular;
    GPU_Vector<float> r12;
  } small_box_data_;

  ParaMB paramb_;
  ANN annmb_;
  NEP_Expanded_Box ebox_;
  NeighborManager neighbor_;
  GPU_Vector<NEP_Neighbor_Error> neighbor_error_;
  GPU_Vector<int> type_;
  GPU_Vector<double> potential_per_atom_;
  GPU_Vector<double> force_per_atom_;
  GPU_Vector<double> virial_per_atom_;
  int model_type_ = 0; // 1=dipole, 2=polarizability
  int num_atoms_ = 0;

  void update_potential(float* parameters);
  void compute_large_box(Box& box, const GPU_Vector<double>& position, MultiGPU::Partition* part);
  void compute_small_box(Box& box, const GPU_Vector<double>& position);
};

class Response_Measurement : public NEP_Measurement<NEP_Response>
{
public:
  void sum(MultiGPU* gpu, Atom& atom, Box& box, std::vector<double>& total);

private:
  std::vector<GPU_Vector<double>> sums_;
};
