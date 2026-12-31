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

/*----------------------------------------------------------------------------80
Source of the descriptor and B-projection expressions:
  Original GPUMD NEP4 implementation.

Major contributors:
  Zheyong Fan: Original NEP descriptor evaluation.
  Shuning Pan: NEP extrapolation grades.
------------------------------------------------------------------------------*/

#include "model/atom.cuh"
#include "nep_extrapolation.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"
#include <cmath>
#include <vector>

static __device__ __forceinline__ void
compute_B_projection(const NEP_Extrapolation::ANN& annmb, int type, float* q, double* B_projection)
{
  const int dim = annmb.dim;
  const float* w0 = annmb.w0[type];
  const float* b0 = annmb.b0[type];
  const float* w1 = annmb.w1[type];
  for (int d = 0; d < dim; ++d) {
    q[d] *= annmb.q_scaler[d];
  }

  for (int n = 0; n < annmb.num_neurons1; ++n) {
    float w0_times_q = 0.0f;
    for (int d = 0; d < dim; ++d) {
      w0_times_q += w0[n * dim + d] * q[d];
    }
    const float x1 = tanh(w0_times_q - b0[n]);
    const float tanh_der = 1.0f - x1 * x1;
    double* row = B_projection + n * (dim + 2);
    for (int d = 0; d < dim; ++d) {
      row[d] = tanh_der * q[d] * w1[n];
    }
    row[dim] = -tanh_der * w1[n];
    row[dim + 1] = x1;
  }
}

#include "nep_extrapolation_small_box.cuh"

static __global__ void find_descriptor(
  NEP_Extrapolation::ParaMB paramb,
  NEP_Extrapolation::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* B_projection,
  int B_projection_size)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc(rc, rcinv, d12, fc12, paramb.smooth_cutoff);
      float fn12[MAX_NUM_N];

      find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
        }
        q[n] += gn12;
      }
    }

    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0f};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        int n2 = g_NL_angular[static_cast<size_t>(N) * i1 + n1];
        float x12, y12, z12;
        apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
        float rcinv = 1.0f / rc;
        find_fc(rc, rcinv, d12, fc12, paramb.smooth_cutoff);
        float fn12[MAX_NUM_N];
        find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            paramb.n_max_angular,
            paramb.basis_size_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_s(paramb.L_max, d12, x12, y12, z12, gn12, s);
      }
      find_q(
        paramb.L_max,
        paramb.has_q_222,
        paramb.has_q_1111,
        paramb.has_q_112,
        paramb.has_q_123,
        paramb.has_q_233,
        paramb.has_q_134,
        paramb.n_max_angular + 1,
        n,
        s,
        q + (paramb.n_max_radial + 1));
    }

    compute_B_projection(annmb, t1, q, B_projection + n1 * B_projection_size);
  }
}

NEP_Extrapolation::NEP_Extrapolation(const char* file_potential, const Atom& atom)
  : num_atoms_(atom.number_of_atoms)
{
  const auto model = read_nep_measurement(file_potential);
  if (model.name != "nep" && model.name != "nep_dipole" && model.name != "nep_polarizability") {
    PRINT_INPUT_ERROR(
      "compute_extrapolation supports model nep, nep_dipole or nep_polarizability.");
  }
  paramb_.initialize(model);
  data_.initialize(
    model,
    paramb_,
    atom,
    "There is atom in model.xyz that is not allowed in the extrapolation NEP.");
  annmb_.num_neurons1 = model.num_neurons1;
  annmb_.dim = model.layout.dim;
  annmb_.num_para_ann = model.layout.number_of_variables_ann * model.layout.ann_count;
  annmb_.num_para = model.layout.number_of_variables;
  update_potential(data_.parameters.data());
  annmb_.q_scaler = data_.parameters.data() + annmb_.num_para;

  B_size_per_atom_ = annmb_.num_neurons1 * (annmb_.dim + 2);
  B_projection_.resize(static_cast<size_t>(num_atoms_) * B_size_per_atom_);
}

void NEP_Extrapolation::update_potential(float* parameters)
{
  float* pointer = parameters;
  for (int t = 0; t < paramb_.num_types; ++t) {
    annmb_.w0[t] = pointer;
    pointer += annmb_.num_neurons1 * annmb_.dim;
    annmb_.b0[t] = pointer;
    pointer += annmb_.num_neurons1;
    annmb_.w1[t] = pointer;
    pointer += annmb_.num_neurons1;
  }
  annmb_.c_type_pair = parameters + annmb_.num_para_ann;
}

void NEP_Extrapolation::compute_large_box(Box& box, const GPU_Vector<double>& position)
{
  const int BLOCK_SIZE = 64;
  const int N = num_atoms_;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;

  find_nep_neighbors_large_box(
    paramb_, N, box, data_.type, position, data_.neighbor, data_, data_.neighbor_error);

  find_descriptor<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    0,
    N,
    box,
    data_.NN_radial.data(),
    data_.NL_radial.data(),
    data_.NN_angular.data(),
    data_.NL_angular.data(),
    data_.type.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    B_projection_.data(),
    B_size_per_atom_);
  GPU_CHECK_KERNEL
}

void NEP_Extrapolation::compute_small_box(Box& box, const GPU_Vector<double>& position)
{
  const int BLOCK_SIZE = 64;
  const int N = num_atoms_;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;
  const size_t size_x12 = small_box_data_.r12.size() / 6;

  find_nep_neighbors_small_box(
    paramb_, N, box, ebox_, data_.type, position, small_box_data_, data_.neighbor_error);

  find_descriptor_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    0,
    N,
    small_box_data_.NN_radial.data(),
    small_box_data_.NL_radial.data(),
    small_box_data_.NN_angular.data(),
    small_box_data_.NL_angular.data(),
    data_.type.data(),
    small_box_data_.r12.data(),
    small_box_data_.r12.data() + size_x12,
    small_box_data_.r12.data() + size_x12 * 2,
    small_box_data_.r12.data() + size_x12 * 3,
    small_box_data_.r12.data() + size_x12 * 4,
    small_box_data_.r12.data() + size_x12 * 5,
    B_projection_.data(),
    B_size_per_atom_);
  GPU_CHECK_KERNEL
}

void NEP_Extrapolation::compute(Box& box, const GPU_Vector<double>& position)
{
  const bool is_small_box = get_nep_expanded_box(num_atoms_, paramb_.rc_radial_max, box, ebox_);
  if (is_small_box) {
    data_.neighbor.invalidate();
    small_box_data_.resize(num_atoms_, paramb_.MN_radial, paramb_.MN_angular);
    compute_small_box(box, position);
  } else {
    compute_large_box(box, position);
  }
}
