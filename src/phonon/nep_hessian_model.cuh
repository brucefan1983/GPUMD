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

// Independent parameter storage for the analytic Hessian. The shared model
// reader validates the file; NEP's private parameters are never accessed.
#pragma once
#include "force/neighbor_skin.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"

class NEP_Hessian_Model
{
public:
  struct ParaMB {
    bool use_typewise_cutoff_zbl = false;
    float typewise_cutoff_zbl_factor = 0.0f;
    float rc_radial_max = 0.0f;
    float rc_radial[NUM_ELEMENTS];
    float rc_angular[NUM_ELEMENTS];
    int MN_radial = 200;
    int MN_angular = 100;
    int n_max_radial = 0;
    int n_max_angular = 0;
    int L_max = 0;
    int dim_angular = 0;
    int has_q_222 = 0;
    int has_q_1111 = 0;
    int has_q_112 = 0;
    int has_q_123 = 0;
    int has_q_233 = 0;
    int has_q_134 = 0;
    int num_L = 0;
    int basis_size_radial = 8;
    int basis_size_angular = 8;
    int num_c_radial = 0;
    int num_types = 0;
  };

  struct ANN {
    int dim = 0;
    int num_neurons1 = 0;
    const float* w0[NUM_ELEMENTS];
    const float* b0[NUM_ELEMENTS];
    const float* w1[NUM_ELEMENTS];
    const float* b1;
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

  struct ExpandedBox {
    int num_cells[3];
    float h[18];
  };

  ParaMB paramb{};
  ANN annmb{};
  ZBL zbl{};

  void initialize(const char* file_potential);

private:
  GPU_Vector<float> parameters_;
  GPU_Vector<double> energy_reference_;
};

// Match NEP's choice of expanded-box neighbors for periodic small boxes.
inline bool model_requires_expanded_box(const NEP_Hessian_Model& model, const Box& box)
{
  return box.is_small_box(model.paramb.rc_radial_max + NEIGHBOR_SKIN);
}
