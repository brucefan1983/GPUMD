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
Major contributors:
  Zheyong Fan: Original NEP implementation.
  Eric Lindgren: Dipole and polarizability prediction.
------------------------------------------------------------------------------*/

#include "model/atom.cuh"
#include "nep_response.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"
#include <cmath>
#include <vector>

static __device__ __forceinline__ void evaluate_response_ann(
  const NEP_Response::ANN& annmb,
  int type,
  float* q,
  bool is_polarizability,
  size_t N,
  float* g_Fp,
  double* response)
{
  for (int d = 0; d < annmb.dim; ++d) {
    q[d] *= annmb.q_scaler[d];
  }

  float F = 0.0f;
  float Fp[MAX_DIM] = {0.0f};
  if (is_polarizability) {
    apply_ann_one_layer(
      annmb.dim,
      annmb.num_neurons1,
      annmb.w0[type] + annmb.pol_offset,
      annmb.b0[type] + annmb.pol_offset,
      annmb.w1[type] + annmb.pol_offset,
      annmb.b1 + annmb.pol_offset,
      q,
      F,
      Fp);
    response[3 * N] = 0.0;
    response[4 * N] = 0.0;
    response[5 * N] = 0.0;
    for (int d = 0; d < annmb.dim; ++d) {
      Fp[d] = 0.0f;
    }
  }
  response[0] = F;
  response[N] = F;
  response[2 * N] = F;

  F = 0.0f;
  apply_ann_one_layer(
    annmb.dim,
    annmb.num_neurons1,
    annmb.w0[type],
    annmb.b0[type],
    annmb.w1[type],
    annmb.b1,
    q,
    F,
    Fp);
  for (int d = 0; d < annmb.dim; ++d) {
    g_Fp[N * d] = Fp[d] * annmb.q_scaler[d];
  }
}

#include "nep_response_small_box.cuh"

NEP_Response::NEP_Response(const char* file_potential, const Atom& atom)
  : num_atoms_(atom.number_of_atoms)
{
  const auto model = read_nep_measurement(file_potential);
  if (model.name == "nep_dipole") {
    model_type_ = 1;
  } else if (model.name == "nep_polarizability") {
    model_type_ = 2;
  } else {
    PRINT_INPUT_ERROR("NEP_Response requires model nep_dipole or nep_polarizability.");
  }
  paramb_.initialize(model);
  data_.initialize(
    model, paramb_, atom, "There is atom in model.xyz that is not allowed in the response NEP.");
  annmb_.num_neurons1 = model.num_neurons1;
  annmb_.dim = model.layout.dim;
  annmb_.num_para = model.layout.number_of_variables;
  if (is_polarizability())
    annmb_.pol_offset = model.layout.number_of_variables_ann;
  update_potential(data_.parameters.data());
  annmb_.q_scaler = data_.parameters.data() + annmb_.num_para;

  Fp_.resize(static_cast<size_t>(num_atoms_) * model.layout.dim);
  sum_fxyz_.resize(
    static_cast<size_t>(num_atoms_) * (paramb_.n_max_angular + 1) *
    ((paramb_.L_max + 1) * (paramb_.L_max + 1) - 1));
  f12x_.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  f12y_.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  f12z_.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  sum_.resize(is_dipole() ? 3 : 6);
  response_per_atom_.resize(static_cast<size_t>(num_atoms_) * sum_.size());
}

bool NEP_Response::is_dipole() const { return model_type_ == 1; }

bool NEP_Response::is_polarizability() const { return model_type_ == 2; }

void NEP_Response::update_potential(float* parameters)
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
  annmb_.b1 = pointer;
  annmb_.c_type_pair = pointer + 1 + annmb_.pol_offset;
}

static __global__ void find_descriptor(
  NEP_Response::ParaMB paramb,
  NEP_Response::ANN annmb,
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
  const bool is_polarizability,
  float* g_Fp,
  double* g_response,
  float* g_sum_fxyz)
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
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        g_sum_fxyz
          [static_cast<size_t>(N) * (n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) +
           n1] = s[abc];
      }
    }

    evaluate_response_ann(annmb, t1, q, is_polarizability, N, g_Fp + n1, g_response + n1);
  }
}

static __device__ __forceinline__ void
accumulate_response(bool is_dipole, const float* r12, const float* f21, float* response)
{
  if (is_dipole) {
    const float r12_square = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
    response[0] -= r12_square * f21[0];
    response[1] -= r12_square * f21[1];
    response[2] -= r12_square * f21[2];
  } else {
    response[0] += r12[0] * f21[0];
    response[1] += r12[1] * f21[1];
    response[2] += r12[2] * f21[2];
    response[3] += r12[0] * f21[1];
    response[4] += r12[1] * f21[2];
    response[5] += r12[2] * f21[0];
  }
}

static __device__ __forceinline__ void
add_response_large_box(bool is_dipole, const float* contribution, size_t N, double* response)
{
  response[0] += contribution[0];
  response[N] += contribution[1];
  response[2 * N] += contribution[2];
  if (!is_dipole) {
    response[3 * N] += contribution[3];
    response[4 * N] += contribution[4];
    response[5 * N] += contribution[5];
  }
}

static __global__ void find_radial_response(
  NEP_Response::ParaMB paramb,
  NEP_Response::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const bool is_dipole,
  double* g_response)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    int t1 = g_type[n1];
    float response[6] = {0.0f};
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      int t2 = g_type[n2];
      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f21[3] = {0.0f};
      float fc12, fcp12;
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12, paramb.smooth_cutoff);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp21 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index_21 = get_c_index(
            t2 * paramb.num_types + t1, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp21 += fnp12[k] * annmb.c_type_pair[c_index_21];
        }
        float tmp21 = g_Fp[static_cast<size_t>(N) * n + n2] * gnp21 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f21[d] -= tmp21 * r12[d];
        }
      }
      accumulate_response(is_dipole, r12, f21, response);
    }
    add_response_large_box(is_dipole, response, N, g_response + n1);
  }
}

static __global__ void find_partial_force_angular(
  NEP_Response::ParaMB paramb,
  NEP_Response::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* __restrict__ g_sum_fxyz,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_Fp[static_cast<size_t>(N) * (paramb.n_max_radial + 1 + d) + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz
          [static_cast<size_t>(N) * (n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      const size_t index = static_cast<size_t>(N) * i1 + n1;
      int n2 = g_NL_angular[index];
      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12, paramb.smooth_cutoff);

      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        float gn12 = 0.0f;
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            paramb.n_max_angular,
            paramb.basis_size_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_f12(
          paramb.L_max,
          paramb.has_q_222,
          paramb.has_q_1111,
          paramb.has_q_112,
          paramb.has_q_123,
          paramb.has_q_233,
          paramb.has_q_134,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Fp,
          sum_fxyz,
          f12);
      }
      g_f12x[index] = f12[0];
      g_f12y[index] = f12[1];
      g_f12z[index] = f12[2];
    }
  }
}

static __global__ void find_angular_response(
  const bool is_dipole,
  const int number_of_particles,
  const int N1,
  const int N2,
  const Box box,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const float* __restrict__ g_f12x,
  const float* __restrict__ g_f12y,
  const float* __restrict__ g_f12z,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_response,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 >= N1 && n1 < N2) {
    float response[6] = {0.0f};
    int neighbor_number = g_neighbor_number[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      size_t index = static_cast<size_t>(number_of_particles) * i1 + n1;
      int n2 = g_neighbor_list[index];
      const int reverse =
        find_reverse_neighbor(n1, n2, number_of_particles, g_neighbor_number, g_neighbor_list);
      if (reverse < 0) {
        error->record(Neighbor_Error::Missing, n1, n2, 0);
        return;
      }

      float x12, y12, z12;
      apply_mic_and_cast_to_float(box, g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1, x12, y12, z12);

      const float r12[3] = {x12, y12, z12};
      index = static_cast<size_t>(number_of_particles) * reverse + n2;
      const float f21[3] = {g_f12x[index], g_f12y[index], g_f12z[index]};
      accumulate_response(is_dipole, r12, f21, response);
    }

    add_response_large_box(is_dipole, response, number_of_particles, g_response + n1);
  }
}

void NEP_Response::compute_large_box(Box& box, const GPU_Vector<double>& position)
{
  const int N = data_.type.size();
  const int BLOCK_SIZE = 64;
  const int N1 = 0;
  const int N2 = N;
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  find_nep_neighbors_large_box(
    paramb_, N, box, data_.type, position, data_.neighbor, data_, data_.neighbor_error);

  const bool is_polarizability_model = is_polarizability();
  find_descriptor<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    box,
    data_.NN_radial.data(),
    data_.NL_radial.data(),
    data_.NN_angular.data(),
    data_.NL_angular.data(),
    data_.type.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    is_polarizability_model,
    Fp_.data(),
    response_per_atom_.data(),
    sum_fxyz_.data());
  GPU_CHECK_KERNEL

  const bool is_dipole_model = is_dipole();
  find_radial_response<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    box,
    data_.NN_radial.data(),
    data_.NL_radial.data(),
    data_.type.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    Fp_.data(),
    is_dipole_model,
    response_per_atom_.data());
  GPU_CHECK_KERNEL

  find_partial_force_angular<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    box,
    data_.NN_angular.data(),
    data_.NL_angular.data(),
    data_.type.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    Fp_.data(),
    sum_fxyz_.data(),
    f12x_.data(),
    f12y_.data(),
    f12z_.data());
  GPU_CHECK_KERNEL

  find_angular_response<<<grid_size, BLOCK_SIZE>>>(
    is_dipole_model,
    N,
    N1,
    N2,
    box,
    data_.NN_angular.data(),
    data_.NL_angular.data(),
    f12x_.data(),
    f12y_.data(),
    f12z_.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    response_per_atom_.data(),
    neighbor_error_buffer());
  GPU_CHECK_KERNEL
}

void NEP_Response::compute_small_box(Box& box, const GPU_Vector<double>& position)
{
  const int BLOCK_SIZE = 64;
  const int N = data_.type.size();
  const int N1 = 0;
  const int N2 = N;
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  const size_t size_x12 = small_box_data_.r12.size() / 6;

  find_nep_neighbors_small_box(
    paramb_, N, box, ebox_, data_.type, position, small_box_data_, data_.neighbor_error);

  const bool is_polarizability_model = is_polarizability();
  find_descriptor_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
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
    is_polarizability_model,
    Fp_.data(),
    response_per_atom_.data(),
    sum_fxyz_.data());
  GPU_CHECK_KERNEL

  const bool is_dipole_model = is_dipole();
  find_radial_response_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    small_box_data_.NN_radial.data(),
    small_box_data_.NL_radial.data(),
    data_.type.data(),
    small_box_data_.r12.data(),
    small_box_data_.r12.data() + size_x12,
    small_box_data_.r12.data() + size_x12 * 2,
    Fp_.data(),
    is_dipole_model,
    response_per_atom_.data());
  GPU_CHECK_KERNEL

  find_angular_response_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    small_box_data_.NN_angular.data(),
    small_box_data_.NL_angular.data(),
    data_.type.data(),
    small_box_data_.r12.data() + size_x12 * 3,
    small_box_data_.r12.data() + size_x12 * 4,
    small_box_data_.r12.data() + size_x12 * 5,
    Fp_.data(),
    sum_fxyz_.data(),
    is_dipole_model,
    response_per_atom_.data());
  GPU_CHECK_KERNEL
}

const GPU_Vector<double>& NEP_Response::compute(Box& box, const GPU_Vector<double>& position)
{
  const int N = data_.type.size();
  if (position.size() != 3 * static_cast<size_t>(N)) {
    PRINT_INPUT_ERROR(
      "The number of atoms changed after initializing the dipole/polarizability NEP.");
  }

  const bool is_small_box = get_nep_expanded_box(N, paramb_.rc_radial_max, box, ebox_);
  if (is_small_box) {
    data_.neighbor.invalidate();
    small_box_data_.resize(num_atoms_, paramb_.MN_radial, paramb_.MN_angular);
    compute_small_box(box, position);
  } else {
    compute_large_box(box, position);
  }

  return response_per_atom_;
}

static __global__ void sum_response(size_t n, const double* response, double* sum)
{
  const int tid = threadIdx.x;
  const size_t offset = blockIdx.x * n;
  double value = 0.0;
  for (size_t i = tid; i < n; i += blockDim.x)
    value += response[offset + i];

  __shared__ double partial[1024];
  partial[tid] = value;
  __syncthreads();
  for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
    if (tid < k)
      partial[tid] += partial[tid + k];
    __syncthreads();
  }
  if (tid == 0)
    sum[blockIdx.x] = partial[0];
}

void NEP_Response::sum(Box& box, const GPU_Vector<double>& position, double* total)
{
  const auto& response = compute(box, position);
  sum_response<<<static_cast<unsigned int>(sum_.size()), 1024>>>(
    num_atoms_, response.data(), sum_.data());
  GPU_CHECK_KERNEL
  sum_.copy_to_host(total);
}
