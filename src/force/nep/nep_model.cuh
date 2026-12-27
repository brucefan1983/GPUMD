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
#include "utilities/common.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"

struct NEP_Force_Data {
  GPU_Vector<float> f12x;
  GPU_Vector<float> f12y;
  GPU_Vector<float> f12z;
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<int> NN_radial;
  GPU_Vector<int> NL_radial;
  GPU_Vector<int> NN_angular;
  GPU_Vector<int> NL_angular;

  void reserve_descriptors(size_t n, int dim, int n_max_angular, int L_max);
  void reserve_neighbors(size_t n, int radial, int angular);
};

struct NEP_Workspace : NEP_Force_Data {
  GPU_Vector<NEP_Neighbor_Error> error;
  NEP_Small_Box_Data small_box;
};

struct NEP_Model {
  struct ParaMB {
    bool use_typewise_cutoff_zbl = false;
    float typewise_cutoff_zbl_factor = 0.0f;
    int model_type = 0;
    int smooth_cutoff = 1;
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
    int num_para_ann = 0;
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
    int num_types = 0;
  };

  ParaMB paramb{};
  ANN ann{};
  ZBL zbl{};

  static NEP_Model_File read(const char* filename);
  NEP_Model(const NEP_Model_File& model, bool verbose, const char* indent = "");

  void compute_energy(
    const int N,
    const int* g_NN_radial,
    const int* g_NN_angular,
    const int* g_type,
    const int* g_t2_radial,
    const int* g_t2_angular,
    const float* g_x12_radial,
    const float* g_y12_radial,
    const float* g_z12_radial,
    const float* g_x12_angular,
    const float* g_y12_angular,
    const float* g_z12_angular,
    float* g_pe,
    const int* centers,
    int num_centers) const;

  void compute_large_box(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    NEP_Workspace& data,
    float temperature) const;

  void compute_small_box(
    const Force_Domain& domain,
    const NEP_Expanded_Box& ebox,
    NEP_Workspace& data,
    float temperature) const;

private:
  GPU_Vector<float> parameters_;
  GPU_Vector<double> energy_reference_;

  template <bool use_temperature>
  void compute_large_box_forces(
    const Force_Domain& domain, NEP_Workspace& data, float temperature) const;

  template <bool use_temperature>
  void compute_small_box_forces(
    const Force_Domain& domain, NEP_Workspace& data, float temperature) const;
};

static __device__ __forceinline__ void accumulate_nep_radial(
  const NEP_Model::ParaMB& paramb, const NEP_Model::ANN& annmb, int t1, int t2, float d12, float* q)
{
  float fc12;
  const float rc = get_nep_cutoffs(paramb, t1, t2).radial;
  const float rcinv = 1.0f / rc;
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

static __device__ __forceinline__ void accumulate_nep_angular(
  const NEP_Model::ParaMB& paramb,
  const NEP_Model::ANN& annmb,
  int t1,
  int t2,
  float d12,
  float x12,
  float y12,
  float z12,
  int n,
  float* fn12,
  float* s)
{
  float fc12;
  const float rc = get_nep_cutoffs(paramb, t1, t2).angular;
  const float rcinv = 1.0f / rc;
  find_fc(rc, rcinv, d12, fc12, paramb.smooth_cutoff);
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

static __device__ __forceinline__ void
find_nep_angular_descriptor(const NEP_Model::ParaMB& paramb, int n, const float* s, float* q)
{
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

static __device__ __forceinline__ float
evaluate_nep_ann(const NEP_Model::ANN& annmb, int t1, float* q, float* Fp)
{
  for (int d = 0; d < annmb.dim; ++d) {
    q[d] = q[d] * annmb.q_scaler[d];
  }
  float F = 0.0f;
  apply_ann_one_layer(
    annmb.dim, annmb.num_neurons1, annmb.w0[t1], annmb.b0[t1], annmb.w1[t1], annmb.b1, q, F, Fp);
  return F;
}

static __device__ __forceinline__ void find_nep_zbl_pair(
  const NEP_Model::ParaMB& paramb,
  const NEP_Model::ZBL& zbl,
  int type1,
  int type2,
  float pow_zi,
  float d12,
  float d12inv,
  float& f,
  float& fp)
{
  const int zi = zbl.atomic_numbers[type1];
  int zj = zbl.atomic_numbers[type2];
  float a_inv = (pow_zi + pow(float(zj), 0.23f)) * 2.134563f;
  float zizj = K_C_SP * zi * zj;
  if (zbl.flexible) {
    const int t1 = min(type1, type2);
    const int t2 = max(type1, type2);
    int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
    float ZBL_para[10];
    for (int i = 0; i < 10; ++i) {
      ZBL_para[i] = zbl.para[10 * zbl_index + i];
    }
    find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp, paramb.smooth_cutoff);
  } else {
    float rc_inner = zbl.rc_inner;
    float rc_outer = zbl.rc_outer;
    if (paramb.use_typewise_cutoff_zbl) {
      rc_outer = min(
        (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
        rc_outer);
      rc_inner = 0.0f;
    }
    find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp, paramb.smooth_cutoff);
  }
}
