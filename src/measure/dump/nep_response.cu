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
NEP4 response models used by dipole and polarizability measurements.

Major contributors:
  Zheyong Fan: Original NEP implementation.
  Eric Lindgren: Dipole and polarizability prediction.
------------------------------------------------------------------------------*/

#include "nep_response.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

#include "nep_response_small_box.cuh"

NEP_Response::NEP_Response(const NEP_Model_File& model)
{
  if (model.name == "nep_dipole") {
    model_type_ = 1;
  } else if (model.name == "nep_polarizability") {
    model_type_ = 2;
  } else {
    PRINT_INPUT_ERROR("NEP_Response requires model nep_dipole or nep_polarizability.");
  }
  paramb_.num_types = model.num_types;

  for (int n = 0; n < paramb_.num_types; ++n) {
    paramb_.rc_radial[n] = model.rc_radial[n];
    paramb_.rc_angular[n] = model.rc_angular[n];
    if (paramb_.rc_radial[n] > paramb_.rc_radial_max) {
      paramb_.rc_radial_max = paramb_.rc_radial[n];
    }
  }
  paramb_.MN_radial = model.max_radial;
  paramb_.MN_angular = model.max_angular;

  paramb_.n_max_radial = model.n_max_radial;
  paramb_.smooth_cutoff = model.smooth_cutoff;
  paramb_.n_max_angular = model.n_max_angular;
  paramb_.basis_size_radial = model.basis_size_radial;
  paramb_.basis_size_angular = model.basis_size_angular;
  paramb_.L_max = model.L_max;
  paramb_.has_q_222 = 2 * model.has_q_222;
  paramb_.has_q_1111 = model.has_q_1111;
  paramb_.has_q_112 = model.has_q_112;
  paramb_.has_q_123 = model.has_q_123;
  paramb_.has_q_233 = model.has_q_233;
  paramb_.has_q_134 = model.has_q_134;
  paramb_.num_L = paramb_.L_max + model.has_q_222 + model.has_q_1111 + model.has_q_112 +
                  model.has_q_123 + model.has_q_233 + model.has_q_134;
  paramb_.dim_angular = model.layout.dim_angular;

  annmb_.num_neurons1 = model.num_neurons1;
  annmb_.dim = model.layout.dim;
  paramb_.num_types_sq = paramb_.num_types * paramb_.num_types;
  annmb_.num_para = model.layout.number_of_variables;
  if (is_polarizability())
    annmb_.pol_offset = model.layout.number_of_variables_ann;
  paramb_.num_c_radial =
    paramb_.num_types_sq * (paramb_.n_max_radial + 1) * (paramb_.basis_size_radial + 1);

  // Store ANN parameters, type-pair-major descriptor coefficients and scalers in one buffer.
  data_.parameters.resize(annmb_.num_para + annmb_.dim);
  data_.parameters.copy_from_host(model.parameters.data(), model.parameters.size());
  data_.parameters.copy_from_host(model.q_scaler.data(), model.q_scaler.size(), annmb_.num_para);
  update_potential(data_.parameters.data());
  annmb_.q_scaler = data_.parameters.data() + annmb_.num_para;
}

void NEP_Response::set_types(const std::vector<int>& type, bool distributed)
{
  if (type_.size() == type.size()) {
    type_.copy_from_host(type.data());
    return;
  }
  num_atoms_ = type.size();
  type_.resize(num_atoms_);
  type_.copy_from_host(type.data());

  data_.f12x.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  data_.f12y.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  data_.f12z.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  if (!distributed) {
    neighbor_error_.resize(1, {});
    neighbor_.initialize(paramb_.rc_radial_max, num_atoms_, paramb_.MN_radial);
  }
  data_.NN_radial.resize(num_atoms_);
  data_.NL_radial.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_radial);
  data_.NN_angular.resize(num_atoms_);
  data_.NL_angular.resize(static_cast<size_t>(num_atoms_) * paramb_.MN_angular);
  data_.Fp.resize(static_cast<size_t>(num_atoms_) * annmb_.dim);
  data_.sum_fxyz.resize(
    static_cast<size_t>(num_atoms_) * (paramb_.n_max_angular + 1) *
    ((paramb_.L_max + 1) * (paramb_.L_max + 1) - 1));

  potential_per_atom_.resize(num_atoms_);
  force_per_atom_.resize(static_cast<size_t>(num_atoms_) * 3);
  virial_per_atom_.resize(static_cast<size_t>(num_atoms_) * 9);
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

static __global__ void initialize_properties(
  int N, double* g_fx, double* g_fy, double* g_fz, double* g_pe, double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_fx[n1] = 0.0;
    g_fy[n1] = 0.0;
    g_fz[n1] = 0.0;
    g_pe[n1] = 0.0;
    g_virial[n1 + 0 * N] = 0.0;
    g_virial[n1 + 1 * N] = 0.0;
    g_virial[n1 + 2 * N] = 0.0;
    g_virial[n1 + 3 * N] = 0.0;
    g_virial[n1 + 4 * N] = 0.0;
    g_virial[n1 + 5 * N] = 0.0;
    g_virial[n1 + 6 * N] = 0.0;
    g_virial[n1 + 7 * N] = 0.0;
    g_virial[n1 + 8 * N] = 0.0;
  }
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
  double* g_pe,
  float* g_Fp,
  double* g_virial,
  float* g_sum_fxyz)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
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

    // get angular descriptors
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0f};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        int n2 = g_NL_angular[static_cast<size_t>(N) * i1 + n1];
        float x12 = g_x[n2] - x1;
        float y12 = g_y[n2] - y1;
        float z12 = g_z[n2] - z1;
        apply_mic(box, x12, y12, z12);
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

    // normalize descriptor
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

    // get energy and energy gradient
    float F = 0.0f, Fp[MAX_DIM] = {0.0f};

    if (is_polarizability) {
      apply_ann_one_layer(
        annmb.dim,
        annmb.num_neurons1,
        annmb.w0[t1] + annmb.pol_offset,
        annmb.b0[t1] + annmb.pol_offset,
        annmb.w1[t1] + annmb.pol_offset,
        annmb.b1 + annmb.pol_offset,
        q,
        F,
        Fp);
      // Add the potential F for this atom to the diagonal of the virial
      g_virial[n1] = F;
      g_virial[n1 + N * 1] = F;
      g_virial[n1 + N * 2] = F;

      // Reset the potential and forces such that they
      // are zero for the next call to the model. The next call
      // is not used in the case of is_pol = True, but it doesn't
      // hurt to clean up.
      F = 0.0f;
      for (int d = 0; d < annmb.dim; ++d) {
        Fp[d] = 0.0f;
      }
    }

    apply_ann_one_layer(
      annmb.dim, annmb.num_neurons1, annmb.w0[t1], annmb.b0[t1], annmb.w1[t1], annmb.b1, q, F, Fp);
    g_pe[n1] += F;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<size_t>(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
    }
  }
}

static __global__ void find_force_radial(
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
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    int t1 = g_type[n1];
    float s_fx = 0.0f;
    float s_fy = 0.0f;
    float s_fz = 0.0f;
    float s_sxx = 0.0f;
    float s_sxy = 0.0f;
    float s_sxz = 0.0f;
    float s_syx = 0.0f;
    float s_syy = 0.0f;
    float s_syz = 0.0f;
    float s_szx = 0.0f;
    float s_szy = 0.0f;
    float s_szz = 0.0f;
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      int t2 = g_type[n2];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f12[3] = {0.0f};
      float f21[3] = {0.0f};
      float fc12, fcp12;
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12, paramb.smooth_cutoff);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        float gnp21 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index_12 = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          int c_index_21 = get_c_index(
            t2 * paramb.num_types + t1, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index_12];
          gnp21 += fnp12[k] * annmb.c_type_pair[c_index_21];
        }
        float tmp12 = g_Fp[static_cast<size_t>(N) * n + n1] * gnp12 * d12inv;
        float tmp21 = g_Fp[static_cast<size_t>(N) * n + n2] * gnp21 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
          f21[d] -= tmp21 * r12[d];
        }
      }
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      if (is_dipole) {
        // The dipole is proportional to minus the sum of the virials times r12
        float r12_square = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
        s_sxx -= r12_square * f21[0];
        s_syy -= r12_square * f21[1];
        s_szz -= r12_square * f21[2];
      } else {
        s_sxx += r12[0] * f21[0];
        s_syy += r12[1] * f21[1];
        s_szz += r12[2] * f21[2];
      }
      s_sxy += r12[0] * f21[1];
      s_sxz += r12[0] * f21[2];
      s_syx += r12[1] * f21[0];
      s_syz += r12[1] * f21[2];
      s_szx += r12[2] * f21[0];
      s_szy += r12[2] * f21[1];
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_syy;
    g_virial[n1 + 2 * N] += s_szz;
    g_virial[n1 + 3 * N] += s_sxy;
    g_virial[n1 + 4 * N] += s_sxz;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_syx;
    g_virial[n1 + 7 * N] += s_szx;
    g_virial[n1 + 8 * N] += s_szy;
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
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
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

static __global__ void find_properties_many_body_response(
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
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  float s_fx = 0.0f;  // force_x
  float s_fy = 0.0f;  // force_y
  float s_fz = 0.0f;  // force_z
  float s_sxx = 0.0f; // virial_stress_xx
  float s_sxy = 0.0f; // virial_stress_xy
  float s_sxz = 0.0f; // virial_stress_xz
  float s_syx = 0.0f; // virial_stress_yx
  float s_syy = 0.0f; // virial_stress_yy
  float s_syz = 0.0f; // virial_stress_yz
  float s_szx = 0.0f; // virial_stress_zx
  float s_szy = 0.0f; // virial_stress_zy
  float s_szz = 0.0f; // virial_stress_zz

  if (n1 >= N1 && n1 < N2) {
    int neighbor_number = g_neighbor_number[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      size_t index = static_cast<size_t>(number_of_particles) * i1 + n1;
      int n2 = g_neighbor_list[index];

      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      apply_mic(box, x12double, y12double, z12double);
      float x12 = float(x12double);
      float y12 = float(y12double);
      float z12 = float(z12double);

      float f12x = g_f12x[index];
      float f12y = g_f12y[index];
      float f12z = g_f12z[index];

      int l = 0;
      int r = g_neighbor_number[n2];
      int m = 0;
      int tmp_value = 0;
      while (l < r) {
        m = (l + r) >> 1;
        tmp_value = g_neighbor_list[static_cast<size_t>(number_of_particles) * m + n2];
        if (tmp_value < n1) {
          l = m + 1;
        } else if (tmp_value > n1) {
          r = m - 1;
        } else {
          break;
        }
      }
      index = static_cast<size_t>(number_of_particles) * ((l + r) >> 1) + n2;
      float f21x = g_f12x[index];
      float f21y = g_f12y[index];
      float f21z = g_f12z[index];

      // per atom force
      s_fx += f12x - f21x;
      s_fy += f12y - f21y;
      s_fz += f12z - f21z;

      // per-atom virial
      if (is_dipole) {
        // Float version of the function
        // The dipole is proportional to minus the sum of the virials times r12
        float r12_square = x12 * x12 + y12 * y12 + z12 * z12;
        s_sxx -= r12_square * f21x;
        s_syy -= r12_square * f21y;
        s_szz -= r12_square * f21z;
      } else {
        s_sxx += x12 * f21x;
        s_syy += y12 * f21y;
        s_szz += z12 * f21z;
      }
      s_sxy += x12 * f21y;
      s_sxz += x12 * f21z;
      s_syx += y12 * f21x;
      s_syz += y12 * f21z;
      s_szx += z12 * f21x;
      s_szy += z12 * f21y;
    }

    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;

    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * number_of_particles] += s_sxx;
    g_virial[n1 + 1 * number_of_particles] += s_syy;
    g_virial[n1 + 2 * number_of_particles] += s_szz;
    g_virial[n1 + 3 * number_of_particles] += s_sxy;
    g_virial[n1 + 4 * number_of_particles] += s_sxz;
    g_virial[n1 + 5 * number_of_particles] += s_syz;
    g_virial[n1 + 6 * number_of_particles] += s_syx;
    g_virial[n1 + 7 * number_of_particles] += s_szx;
    g_virial[n1 + 8 * number_of_particles] += s_szy;
  }
}

void NEP_Response::compute_large_box(
  Box& box, const GPU_Vector<double>& position, MultiGPU::Partition* part)
{
  const int N = type_.size();
  const int BLOCK_SIZE = 64;
  const int N1 = 0;
  const int N2 = part ? part->num_centers : N;
  const int owned = part ? part->atom.number_of_atoms : N;
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  find_nep_measurement_neighbors(
    paramb_, N, box, type_, position, neighbor_, data_, neighbor_error_, part, N2);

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
    type_.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    is_polarizability_model,
    potential_per_atom_.data(),
    data_.Fp.data(),
    virial_per_atom_.data(),
    data_.sum_fxyz.data());
  GPU_CHECK_KERNEL

  const bool is_dipole_model = is_dipole();
  find_force_radial<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    owned,
    box,
    data_.NN_radial.data(),
    data_.NL_radial.data(),
    type_.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    data_.Fp.data(),
    is_dipole_model,
    force_per_atom_.data(),
    force_per_atom_.data() + N,
    force_per_atom_.data() + N * 2,
    virial_per_atom_.data());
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
    type_.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    data_.Fp.data(),
    data_.sum_fxyz.data(),
    data_.f12x.data(),
    data_.f12y.data(),
    data_.f12z.data());
  GPU_CHECK_KERNEL

  find_properties_many_body_response<<<grid_size, BLOCK_SIZE>>>(
    is_dipole_model,
    N,
    N1,
    owned,
    box,
    data_.NN_angular.data(),
    data_.NL_angular.data(),
    data_.f12x.data(),
    data_.f12y.data(),
    data_.f12z.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    force_per_atom_.data(),
    force_per_atom_.data() + N,
    force_per_atom_.data() + N * 2,
    virial_per_atom_.data());
  GPU_CHECK_KERNEL
}

void NEP_Response::compute_small_box(Box& box, const GPU_Vector<double>& position)
{
  const int BLOCK_SIZE = 64;
  const int N = type_.size();
  const int N1 = 0;
  const int N2 = N;
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  const size_t size_x12 = small_box_data_.r12.size() / 6;

  find_nep_neighbors_small_box(
    paramb_, N, box, ebox_, type_, position, small_box_data_, neighbor_error_);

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
    type_.data(),
    small_box_data_.r12.data(),
    small_box_data_.r12.data() + size_x12,
    small_box_data_.r12.data() + size_x12 * 2,
    small_box_data_.r12.data() + size_x12 * 3,
    small_box_data_.r12.data() + size_x12 * 4,
    small_box_data_.r12.data() + size_x12 * 5,
    is_polarizability_model,
    potential_per_atom_.data(),
    data_.Fp.data(),
    virial_per_atom_.data(),
    data_.sum_fxyz.data());
  GPU_CHECK_KERNEL

  const bool is_dipole_model = is_dipole();
  find_force_radial_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    small_box_data_.NN_radial.data(),
    small_box_data_.NL_radial.data(),
    type_.data(),
    small_box_data_.r12.data(),
    small_box_data_.r12.data() + size_x12,
    small_box_data_.r12.data() + size_x12 * 2,
    data_.Fp.data(),
    is_dipole_model,
    force_per_atom_.data(),
    force_per_atom_.data() + N,
    force_per_atom_.data() + N * 2,
    virial_per_atom_.data());
  GPU_CHECK_KERNEL

  find_force_angular_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    N1,
    N2,
    small_box_data_.NN_angular.data(),
    small_box_data_.NL_angular.data(),
    type_.data(),
    small_box_data_.r12.data() + size_x12 * 3,
    small_box_data_.r12.data() + size_x12 * 4,
    small_box_data_.r12.data() + size_x12 * 5,
    data_.Fp.data(),
    data_.sum_fxyz.data(),
    is_dipole_model,
    force_per_atom_.data(),
    force_per_atom_.data() + N,
    force_per_atom_.data() + N * 2,
    virial_per_atom_.data());
  GPU_CHECK_KERNEL
}

const GPU_Vector<double>&
NEP_Response::compute(Box& box, const GPU_Vector<double>& position, MultiGPU::Partition* part)
{
  const int N = type_.size();
  if (position.size() != 3 * static_cast<size_t>(N)) {
    PRINT_INPUT_ERROR(
      "The number of atoms changed after initializing the dipole/polarizability NEP.");
  }

  initialize_properties<<<(N - 1) / 128 + 1, 128>>>(
    N,
    force_per_atom_.data(),
    force_per_atom_.data() + N,
    force_per_atom_.data() + N * 2,
    potential_per_atom_.data(),
    virial_per_atom_.data());
  GPU_CHECK_KERNEL

  const bool is_small_box = !part && get_nep_expanded_box(N, paramb_.rc_radial_max, box, ebox_);
  if (is_small_box) {
    neighbor_.invalidate();
    const int current_num_atoms = type_.size();
    if (small_box_data_.NN_radial.size() != static_cast<size_t>(current_num_atoms)) {
      const size_t size_x12 =
        get_nep_plane_size(current_num_atoms, paramb_.MN_radial, paramb_.MN_angular);

      small_box_data_.NN_radial.resize(current_num_atoms);
      small_box_data_.NL_radial.resize(size_x12);
      small_box_data_.NN_angular.resize(current_num_atoms);
      small_box_data_.NL_angular.resize(size_x12);
      small_box_data_.r12.resize(size_x12 * 6);
    }

    compute_small_box(box, position);
  } else {
    compute_large_box(box, position, part);
  }

  return virial_per_atom_;
}

static __global__ void sum_response(size_t n, size_t stride, const double* response, double* sum)
{
  const int components[6] = {0, 1, 2, 3, 5, 7};
  const int tid = threadIdx.x;
  const size_t offset = static_cast<size_t>(components[blockIdx.x]) * stride;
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

void Response_Measurement::sum(MultiGPU* gpu, Atom& atom, Box& box, std::vector<double>& total)
{
  auto* geometry = gpu ? gpu->prepare_auxiliary(box, (*this)[0].cutoff()).geometry : nullptr;
  const int count = gpu ? gpu->number_of_partitions() : 1;
  sums_.resize(count);
  std::fill(total.begin(), total.end(), 0.0);
  for (int p = 0; p < count; ++p) {
    auto* part = geometry ? &geometry[p] : nullptr;
    const int owned = part ? part->atom.number_of_atoms : atom.number_of_atoms;
    if (!owned)
      continue;
    gpu_detail::Device_Guard guard(part ? part->device_id : 0, part != nullptr);
    if (part)
      prepare(p, *part);
    const auto& position = part ? part->local_position : atom.position_per_atom;
    const auto& response = (*this)[p].compute(box, position, part);
    if (sums_[p].size() != total.size())
      sums_[p].resize(total.size());
    sum_response<<<total.size(), 1024>>>(
      owned, part ? part->num_local : owned, response.data(), sums_[p].data());
    GPU_CHECK_KERNEL
    double local[6];
    sums_[p].copy_to_host(local);
    for (size_t d = 0; d < total.size(); ++d)
      total[d] += local[d];
  }
}
