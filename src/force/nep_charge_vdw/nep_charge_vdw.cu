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
The neuroevolution potential (NEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "force/nep_charge/charge_kernels.cuh"
#include "force/nep_charge/partition.cuh"
#include "nep_charge_vdw.cuh"
#include "nep_charge_vdw_small_box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"
#include "utilities/nep_vdw_parameters.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

const std::string ELEMENTS[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

NEP_Charge_VDW_Model::NEP_Charge_VDW_Model(const char* file_potential, const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    if (!line.tokens.empty() && line.tokens[0] == "dftd3") {
      PRINT_INPUT_ERROR("The dftd3 command is not supported for vdW NEP models.");
    }
  }

  std::ifstream input(file_potential);
  if (!input.is_open()) {
    const std::string error = "Cannot open potential file " + std::string(file_potential) + ".";
    PRINT_INPUT_ERROR(error.c_str());
  }
  NEP_Model_File model;
  std::string error;
  if (!model.read(input, error) || !model.validate_md(error)) {
    PRINT_INPUT_ERROR(error.c_str());
  }
  if (model.name != "nep_vdw" && model.name != "qnep3_vdw") {
    PRINT_INPUT_ERROR("NEP_Charge_VDW requires a nep_vdw or qnep3_vdw model.");
  }
  paramb_.has_charge = model.name == "qnep3_vdw";
  paramb_.num_types = model.num_types;
  printf(
    "Use the %s potential with %d atom type%s.\n",
    model.name.c_str(),
    paramb_.num_types,
    paramb_.num_types == 1 ? "" : "s");

  for (int n = 0; n < paramb_.num_types; ++n) {
    int atomic_number = 0;
    for (int m = 0; m < NUM_ELEMENTS; ++m) {
      if (model.elements[n] == ELEMENTS[m]) {
        atomic_number = m + 1;
        break;
      }
    }
    zbl_.atomic_numbers[n] = atomic_number;
    annmb_.c6_ref_sqrt[n] = c6_ref_sqrt[atomic_number - 1];
    printf("    type %d (%s with Z = %d).\n", n, model.elements[n].c_str(), atomic_number);
  }

  // Universal ZBL settings are validated by the model reader.
  zbl_.enabled = model.enable_zbl;
  zbl_.rc_inner = model.zbl_rc_inner;
  zbl_.rc_outer = model.zbl_rc_outer;
  paramb_.use_typewise_cutoff_zbl = model.use_typewise_cutoff_zbl;
  paramb_.typewise_cutoff_zbl_factor = model.typewise_cutoff_zbl_factor;
  if (zbl_.enabled) {
    if (paramb_.use_typewise_cutoff_zbl) {
      printf(
        "    has the universal ZBL with typewise cutoff with a factor of %g.\n",
        paramb_.typewise_cutoff_zbl_factor);
    } else {
      printf(
        "    has the universal ZBL with inner cutoff %g A and outer cutoff %g A.\n",
        zbl_.rc_inner,
        zbl_.rc_outer);
    }
  }

  // Keep each element's cutoffs and use the maxima for neighbor-list allocation.
  for (int t = 0; t < paramb_.num_types; ++t) {
    paramb_.rc_radial_type[t] = model.rc_radial[t];
    paramb_.rc_angular_type[t] = model.rc_angular[t];
    paramb_.rc_radial = std::max(paramb_.rc_radial, model.rc_radial[t]);
    printf(
      "    type %d: radial cutoff = %g A, angular cutoff = %g A.\n",
      t,
      model.rc_radial[t],
      model.rc_angular[t]);
  }
  if (model.max_angular > 819) {
    PRINT_INPUT_ERROR("MD angular neighbor count must not exceed 819.");
  }
  printf("    MN_radial = %d.\n", model.max_radial);
  printf("    MN_angular = %d.\n", model.max_angular);
  paramb_.MN_radial = model.max_radial;
  paramb_.MN_angular = model.max_angular;

  paramb_.n_max_radial = model.n_max_radial;
  paramb_.smooth_cutoff = model.smooth_cutoff;
  paramb_.n_max_angular = model.n_max_angular;
  paramb_.basis_size_radial = model.basis_size_radial;
  paramb_.basis_size_angular = model.basis_size_angular;
  paramb_.L_max = model.L_max;
  paramb_.has_q_222 = model.has_q_222;
  paramb_.has_q_1111 = model.has_q_1111;
  paramb_.has_q_112 = model.has_q_112;
  paramb_.has_q_123 = model.has_q_123;
  paramb_.has_q_233 = model.has_q_233;
  paramb_.has_q_134 = model.has_q_134;
  paramb_.dim_angular = model.layout.dim_angular;
  paramb_.num_L = paramb_.dim_angular / (paramb_.n_max_angular + 1);
  printf("    n_max_radial = %d.\n", paramb_.n_max_radial);
  printf("    n_max_angular = %d.\n", paramb_.n_max_angular);
  printf("    basis_size_radial = %d.\n", paramb_.basis_size_radial);
  printf("    basis_size_angular = %d.\n", paramb_.basis_size_angular);
  printf("    l_max_3body = %d.\n", paramb_.L_max);
  printf("    has_q_222 = %d.\n", paramb_.has_q_222);
  printf("    has_q_1111 = %d.\n", paramb_.has_q_1111);
  printf("    has_q_112 = %d.\n", paramb_.has_q_112);
  printf("    has_q_123 = %d.\n", paramb_.has_q_123);
  printf("    has_q_233 = %d.\n", paramb_.has_q_233);
  printf("    has_q_134 = %d.\n", paramb_.has_q_134);

  annmb_.num_neurons1 = model.num_neurons1;
  annmb_.dim = model.layout.dim;
  annmb_.num_para_ann = model.layout.number_of_variables_ann;
  annmb_.num_para = model.layout.number_of_variables;
  printf("    ANN = %d-%d-%d.\n", annmb_.dim, annmb_.num_neurons1, paramb_.has_charge ? 3 : 2);
  printf("    number of neural network parameters = %d.\n", annmb_.num_para_ann);
  printf(
    "    number of descriptor parameters = %d.\n", model.layout.number_of_variables_descriptor);
  printf("    total number of parameters = %d.\n", annmb_.num_para);

  paramb_.num_types_sq = paramb_.num_types * paramb_.num_types;
  paramb_.num_c_radial =
    paramb_.num_types_sq * (paramb_.n_max_radial + 1) * (paramb_.basis_size_radial + 1);

  // Native model files already store descriptor parameters in type-pair-major order.
  parameters_.resize(annmb_.num_para + annmb_.dim);
  parameters_.copy_from_host(model.parameters.data(), model.parameters.size());
  parameters_.copy_from_host(model.q_scaler.data(), model.q_scaler.size(), annmb_.num_para);
  update_potential(parameters_.data(), annmb_);
  annmb_.q_scaler = parameters_.data() + annmb_.num_para;
  energy_reference_.resize(model.energy_reference.size());
  energy_reference_.copy_from_host(model.energy_reference.data());
  annmb_.energy_reference = energy_reference_.data();

  full_rc_radial_ = get_original_nep_radial_cutoff(file_potential, paramb_.rc_radial);
  charge_para_.alpha = float(PI) / full_rc_radial_;
  charge_para_.two_alpha_over_sqrt_pi = 2.0f * charge_para_.alpha / sqrt(float(PI));
  options_.initialize(run_input, full_rc_radial_, paramb_.has_charge);
  printf(
    "    use %s for %s.\n",
    options_.use_pppm ? "PPPM" : "Ewald",
    paramb_.has_charge ? "charge and dispersion" : "dispersion");
}

void NEP_Charge_VDW_Model::initialize(Workspace& work, int n, const RunInput& input) const
{
  if (options_.use_pppm) {
    work.pppm.initialize(
      charge_para_.alpha, paramb_.has_charge, options_.need_peratom_virial, options_.spacing);
  } else {
    if (paramb_.has_charge)
      work.ewald.initialize(charge_para_.alpha);
    work.dispersion.initialize(charge_para_.alpha);
  }
  if (paramb_.has_charge)
    work.slab.initialize(input, full_rc_radial_);
  work.data.resize(n, paramb_, annmb_.dim, paramb_.has_charge, true, options_.need_bec);
  work.neighbors.initialize(n, true);
}

NEP_Charge_VDW::NEP_Charge_VDW(const char* file_potential, int n, const RunInput& input)
  : model_(file_potential, input)
{
  rc = model_.cutoff();
  model_.initialize(workspace_, n, input);
  neighbor_manager_.initialize(rc, n, model_.max_neighbors());
}

NEP_Charge_VDW::~NEP_Charge_VDW() = default;

void NEP_Charge_VDW_Model::update_potential(float* parameters, ANN& ann) const
{
  const int num_outputs = paramb_.has_charge ? 3 : 2;
  float* pointer = parameters;
  for (int t = 0; t < paramb_.num_types; ++t) {
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    pointer += ann.num_neurons1 * num_outputs;
  }
  ann.sqrt_epsilon_inf = nullptr;
  if (paramb_.has_charge) {
    ann.sqrt_epsilon_inf = pointer;
    pointer += 1;
  }
  ann.b1 = pointer;
  pointer += 1;

  ann.c = pointer;
}

template <>
inline __device__ NEP_Cutoffs
get_nep_cutoffs(const NEP_Charge_VDW_Model::ParaMB& paramb, int t1, int t2)
{
  return {
    (paramb.rc_radial_type[t1] + paramb.rc_radial_type[t2]) * 0.5f,
    (paramb.rc_angular_type[t1] + paramb.rc_angular_type[t2]) * 0.5f};
}

static __global__ void find_descriptor(
  NEP_Charge_VDW_Model::ParaMB paramb,
  NEP_Charge_VDW_Model::ANN annmb,
  const int N,
  const int num_owned,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_pe,
  float* g_Fp,
  float* g_charge,
  float* g_charge_derivative,
  float* g_C6,
  float* g_C6_derivative,
  float* g_sum_fxyz)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + static_cast<size_t>(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_radial_type[t1] + paramb.rc_radial_type[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc(rc, rcinv, d12, fc12, paramb.smooth_cutoff);
      float fn12[MAX_NUM_N];

      find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gn12 += fn12[k] * annmb.c[c_index];
        }
        q[n] += gn12;
      }
    }

    // get angular descriptors
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0f};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        int n2 = g_NL_angular[n1 + static_cast<size_t>(N) * i1];
        float x12 = g_x[n2] - x1;
        float y12 = g_y[n2] - y1;
        float z12 = g_z[n2] - z1;
        apply_mic(box, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = (paramb.rc_angular_type[t1] + paramb.rc_angular_type[t2]) * 0.5f;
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
          gn12 += fn12[k] * annmb.c[c_index];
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
          [(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * static_cast<size_t>(N) +
           n1] = s[abc];
      }
    }

    // normalize descriptor
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

    float F = 0.0f, Fp[MAX_DIM] = {0.0f};
    float C6 = 0.0f;
    float C6_derivative[MAX_DIM] = {0.0f};

    if (paramb.has_charge) {
      float charge = 0.0f;
      float charge_derivative[MAX_DIM] = {0.0f};
      apply_ann_one_layer_charge_vdw(
        annmb.dim,
        annmb.num_neurons1,
        annmb.w0[t1],
        annmb.b0[t1],
        annmb.w1[t1],
        annmb.b1,
        q,
        F,
        Fp,
        charge,
        charge_derivative,
        C6,
        C6_derivative);
      g_charge[n1] = charge;
      for (int d = 0; d < annmb.dim; ++d) {
        g_charge_derivative[d * static_cast<size_t>(N) + n1] =
          charge_derivative[d] * annmb.q_scaler[d];
      }
    } else {
      apply_ann_one_layer_vdw(
        annmb.dim,
        annmb.num_neurons1,
        annmb.w0[t1],
        annmb.b0[t1],
        annmb.w1[t1],
        annmb.b1,
        q,
        F,
        Fp,
        C6,
        C6_derivative);
    }

    if (n1 < num_owned)
      g_pe[n1] += double(F) + annmb.energy_reference[t1];
    const float SCALING_FACTOR = 0.1f;
    float C6_exp = annmb.c6_ref_sqrt[t1] * expf(C6 * SCALING_FACTOR);
    g_C6[n1] = C6_exp;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[d * static_cast<size_t>(N) + n1] = Fp[d] * annmb.q_scaler[d];
      g_C6_derivative[d * static_cast<size_t>(N) + n1] =
        C6_exp * SCALING_FACTOR * C6_derivative[d] * annmb.q_scaler[d];
    }
  }
}

static __global__ void find_bec_radial(
  const NEP_Charge_VDW_Model::ParaMB paramb,
  const NEP_Charge_VDW_Model::ANN annmb,
  const int N,
  const int num_owned,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* g_type,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_charge_derivative,
  float* g_bec)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + static_cast<size_t>(N) * i1];
      int t2 = g_type[n2];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float fc12, fcp12;
      float rc = (paramb.rc_radial_type[t1] + paramb.rc_radial_type[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12, paramb.smooth_cutoff);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      float f12[3] = {0.0f};

      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        const float tmp12 = g_charge_derivative[n1 + n * N] * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }

      add_bec_pair(n1, n2, num_owned, r12, f12, g_bec);
    }
  }
}

static __global__ void find_bec_angular(
  NEP_Charge_VDW_Model::ParaMB paramb,
  NEP_Charge_VDW_Model::ANN annmb,
  const int N,
  const int num_owned,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_charge_derivative,
  const float* g_sum_fxyz,
  float* g_bec)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_charge_derivative[(paramb.n_max_radial + 1 + d) * static_cast<size_t>(N) + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz
          [(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * static_cast<size_t>(N) + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int n2 = g_NL_angular[n1 + static_cast<size_t>(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular_type[t1] + paramb.rc_angular_type[t2]) * 0.5f;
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
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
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

      add_bec_pair(n1, n2, num_owned, r12, f12, g_bec);
    }
  }
}

static __global__ void find_force_radial(
  NEP_Charge_VDW_Model::ParaMB paramb,
  NEP_Charge_VDW_Model::ANN annmb,
  const int N,
  const int num_owned,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* g_charge_derivative,
  const float* g_D_real,
  const float* g_C6_derivative,
  const float* g_D_C6,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < num_owned) {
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
      int n2 = g_NL[n1 + static_cast<size_t>(N) * i1];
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
      float rc = (paramb.rc_radial_type[t1] + paramb.rc_radial_type[t2]) * 0.5f;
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
          gnp12 += fnp12[k] * annmb.c[c_index_12];
          gnp21 += fnp12[k] * annmb.c[c_index_21];
        }
        float tmp12 = g_Fp[n1 + n * N];
        if (paramb.has_charge) {
          tmp12 += g_charge_derivative[n1 + n * N] * g_D_real[n1];
        }
        tmp12 += g_C6_derivative[n1 + n * N] * g_D_C6[n1];
        float tmp21 = g_Fp[n2 + n * N];
        if (paramb.has_charge) {
          tmp21 += g_charge_derivative[n2 + n * N] * g_D_real[n2];
        }
        tmp21 += g_C6_derivative[n2 + n * N] * g_D_C6[n2];
        tmp12 *= gnp12 * d12inv;
        tmp21 *= gnp21 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
          f21[d] -= tmp21 * r12[d];
        }
      }
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx += r12[0] * f21[0];
      s_syy += r12[1] * f21[1];
      s_szz += r12[2] * f21[2];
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
    g_virial[n1 + 0 * num_owned] += s_sxx;
    g_virial[n1 + 1 * num_owned] += s_syy;
    g_virial[n1 + 2 * num_owned] += s_szz;
    g_virial[n1 + 3 * num_owned] += s_sxy;
    g_virial[n1 + 4 * num_owned] += s_sxz;
    g_virial[n1 + 5 * num_owned] += s_syz;
    g_virial[n1 + 6 * num_owned] += s_syx;
    g_virial[n1 + 7 * num_owned] += s_szx;
    g_virial[n1 + 8 * num_owned] += s_szy;
  }
}

static __global__ void find_partial_force_angular(
  NEP_Charge_VDW_Model::ParaMB paramb,
  NEP_Charge_VDW_Model::ANN annmb,
  const int N,
  const int num_owned,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* g_charge_derivative,
  const float* g_D_real,
  const float* g_C6_derivative,
  const float* g_D_C6,
  const float* __restrict__ g_sum_fxyz,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      float tmp = g_Fp[(paramb.n_max_radial + 1 + d) * static_cast<size_t>(N) + n1];
      if (paramb.has_charge) {
        tmp += g_charge_derivative[(paramb.n_max_radial + 1 + d) * static_cast<size_t>(N) + n1] *
               g_D_real[n1];
      }
      tmp +=
        g_C6_derivative[(paramb.n_max_radial + 1 + d) * static_cast<size_t>(N) + n1] * g_D_C6[n1];
      Fp[d] = tmp;
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz
          [(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * static_cast<size_t>(N) + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      size_t index = i1 * static_cast<size_t>(N) + n1;
      int n2 = g_NL_angular[n1 + static_cast<size_t>(N) * i1];
      if (n1 >= num_owned && n2 >= num_owned)
        continue;
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular_type[t1] + paramb.rc_angular_type[t2]) * 0.5f;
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
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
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

static __global__ void find_force_ZBL(
  NEP_Charge_VDW_Model::ParaMB paramb,
  const int N,
  const size_t center_stride,
  const Charge_ZBL zbl,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    float s_pe = 0.0f;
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
    int type1 = g_type[n1];
    int zi = zbl.atomic_numbers[type1];
    float pow_zi = pow(float(zi), 0.23f);
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + center_stride * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f, fp;
      int type2 = g_type[n2];
      int zj = zbl.atomic_numbers[type2];
      float a_inv = (pow_zi + pow(float(zj), 0.23f)) * 2.134563f;
      float zizj = K_C_SP * zi * zj;
      float rc_inner = zbl.rc_inner;
      float rc_outer = zbl.rc_outer;
      if (paramb.use_typewise_cutoff_zbl) {
        // zi and zj start from 1, so need to minus 1 here
        rc_outer = min(
          (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
          rc_outer);
        rc_inner = 0.0f;
      }
      find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp, paramb.smooth_cutoff);
      float f2 = fp * d12inv * 0.5f;
      float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      float f21[3] = {-r12[0] * f2, -r12[1] * f2, -r12[2] * f2};
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx -= r12[0] * f12[0];
      s_sxy -= r12[0] * f12[1];
      s_sxz -= r12[0] * f12[2];
      s_syx -= r12[1] * f12[0];
      s_syy -= r12[1] * f12[1];
      s_syz -= r12[1] * f12[2];
      s_szx -= r12[2] * f12[0];
      s_szy -= r12[2] * f12[1];
      s_szz -= r12[2] * f12[2];
      s_pe += f * 0.5f;
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_syy;
    g_virial[n1 + 2 * N] += s_szz;
    g_virial[n1 + 3 * N] += s_sxy;
    g_virial[n1 + 4 * N] += s_sxz;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_syx;
    g_virial[n1 + 7 * N] += s_szx;
    g_virial[n1 + 8 * N] += s_szy;
    g_pe[n1] += s_pe;
  }
}

// Remove the r=0 self interaction from the reciprocal-space charge energy.
// Its force and virial enter through D_real and the descriptor derivatives.

void NEP_Charge_VDW_Model::find_force_kspace(const Force_Domain& domain, Workspace& work) const
{
  auto& data = work.data;
  if (options_.use_pppm) {
    work.pppm.find_force(domain, data.charge, data.C6, data.D_real, data.D_C6);
  } else {
    if (paramb_.has_charge)
      work.ewald.find_force(domain, data.charge, data.D_real);
    work.dispersion.find_force(domain, data.C6, data.D_C6);
  }
  if (!paramb_.has_charge)
    return;
  compute_charge_terms(domain, data);
  if (!domain.box.pbc_z)
    work.slab.add_correction(domain, data.charge, data.D_real);
  zero_mean_D_real<<<1, 1024, 0, domain.stream>>>(domain.num_owned, data.D_real.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge_VDW_Model::compute_large_box(
  const Force_Domain& domain, const Candidate_List& candidates, Workspace& work) const
{
  auto& data = work.data;
  work.neighbors.prepare(paramb_, domain, candidates, data);
  compute_descriptors(domain, annmb_, data);
  if (paramb_.has_charge) {
    zero_total_charge<<<1, 1024, 0, domain.stream>>>(domain.num_owned, data.charge.data());
    GPU_CHECK_KERNEL
    if (options_.need_bec)
      compute_bec(domain, annmb_, data, data.bec.data());
  }
  find_force_kspace(domain, work);
  compute_forces(domain, annmb_, data);
}

void NEP_Charge_VDW_Model::compute_descriptors(
  const Force_Domain& domain, const ANN& ann, NEP_Charge_Data& data) const
{
  const int owned = domain.num_owned;
  const int centers = domain.num_centers;
  const int center_blocks = (centers - 1) / 64 + 1;
  find_descriptor<<<center_blocks, 64, 0, domain.stream>>>(
    paramb_,
    ann,
    centers,
    owned,
    domain.box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    domain.potential,
    data.Fp.data(),
    paramb_.has_charge ? data.charge.data() : nullptr,
    paramb_.has_charge ? data.charge_derivative.data() : nullptr,
    data.C6.data(),
    data.C6_derivative.data(),
    data.sum_fxyz.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge_VDW_Model::compute_bec(
  const Force_Domain& domain, const ANN& ann, NEP_Charge_Data& data, float* bec) const
{
  const int owned = domain.num_owned;
  const int centers = domain.num_centers;
  const int center_blocks = (centers - 1) / 64 + 1;
  const int owned_blocks = (owned - 1) / 64 + 1;
  find_bec_diagonal<<<owned_blocks, 64, 0, domain.stream>>>(owned, data.charge.data(), bec);
  GPU_CHECK_KERNEL

  find_bec_radial<<<center_blocks, 64, 0, domain.stream>>>(
    paramb_,
    ann,
    centers,
    owned,
    domain.box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    data.charge_derivative.data(),
    bec);
  GPU_CHECK_KERNEL

  find_bec_angular<<<center_blocks, 64, 0, domain.stream>>>(
    paramb_,
    ann,
    centers,
    owned,
    domain.box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    data.charge_derivative.data(),
    data.sum_fxyz.data(),
    bec);
  GPU_CHECK_KERNEL

  scale_bec<<<owned_blocks, 64, 0, domain.stream>>>(owned, ann.sqrt_epsilon_inf, bec);
  GPU_CHECK_KERNEL
}

void NEP_Charge_VDW_Model::compute_charge_terms(
  const Force_Domain& domain, NEP_Charge_Data& data) const
{
  const int owned = domain.num_owned;
  const int owned_blocks = (owned - 1) / 64 + 1;
  find_charge_self_energy<<<owned_blocks, 64, 0, domain.stream>>>(
    charge_para_, owned, data.charge.data(), domain.potential, data.D_real.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge_VDW_Model::compute_forces(
  const Force_Domain& domain, const ANN& ann, NEP_Charge_Data& data) const
{
  const int owned = domain.num_owned;
  const int centers = domain.num_centers;
  const int center_blocks = (centers - 1) / 64 + 1;
  const int owned_blocks = (owned - 1) / 64 + 1;
  find_force_radial<<<owned_blocks, 64, 0, domain.stream>>>(
    paramb_,
    ann,
    centers,
    owned,
    domain.box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    data.Fp.data(),
    paramb_.has_charge ? data.charge_derivative.data() : nullptr,
    paramb_.has_charge ? data.D_real.data() : nullptr,
    data.C6_derivative.data(),
    data.D_C6.data(),
    domain.force,
    domain.force + owned,
    domain.force + owned * 2,
    domain.virial);
  GPU_CHECK_KERNEL

  find_partial_force_angular<<<center_blocks, 64, 0, domain.stream>>>(
    paramb_,
    ann,
    centers,
    owned,
    domain.box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    data.Fp.data(),
    paramb_.has_charge ? data.charge_derivative.data() : nullptr,
    paramb_.has_charge ? data.D_real.data() : nullptr,
    data.C6_derivative.data(),
    data.D_C6.data(),
    data.sum_fxyz.data(),
    data.f12x.data(),
    data.f12y.data(),
    data.f12z.data());
  GPU_CHECK_KERNEL

  Potential::find_properties_many_body(
    domain,
    data.NN_angular.data(),
    data.NL_angular.data(),
    data.f12x.data(),
    data.f12y.data(),
    data.f12z.data());

  if (zbl_.enabled) {
    find_force_ZBL<<<owned_blocks, 64, 0, domain.stream>>>(
      paramb_,
      owned,
      centers,
      zbl_,
      domain.box,
      data.NN_angular.data(),
      data.NL_angular.data(),
      domain.type,
      domain.position,
      domain.position + domain.position_stride,
      domain.position + domain.position_stride * 2,
      domain.force,
      domain.force + owned,
      domain.force + owned * 2,
      domain.virial,
      domain.potential);
    GPU_CHECK_KERNEL
  }
}

void NEP_Charge_VDW_Model::compute_small_box(
  const Force_Domain& domain, const NEP_Expanded_Box& ebox, Workspace& work, int capacity) const
{
  const int N = domain.num_owned;
  const int BLOCK_SIZE = 64;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;
  work.neighbors.prepare(paramb_, domain, ebox, capacity);
  auto& small_box_data = work.neighbors.small;
  auto& nep_data = work.data;
  const size_t size_x12 = small_box_data.r12.size() / 6;

  find_descriptor_small_box<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
    paramb_,
    annmb_,
    N,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    domain.type,
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5,
    domain.potential,
    nep_data.Fp.data(),
    paramb_.has_charge ? nep_data.charge.data() : nullptr,
    paramb_.has_charge ? nep_data.charge_derivative.data() : nullptr,
    nep_data.C6.data(),
    nep_data.C6_derivative.data(),
    nep_data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  if (paramb_.has_charge) {
    // enforce charge neutrality
    zero_total_charge<<<1, 1024, 0, domain.stream>>>(N, nep_data.charge.data());
    GPU_CHECK_KERNEL

    if (options_.need_bec) {
      // get BEC (the diagonal part)
      find_bec_diagonal<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
        N, nep_data.charge.data(), nep_data.bec.data());
      GPU_CHECK_KERNEL

      // get BEC (radial descriptor part)
      find_bec_radial_small_box<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
        paramb_,
        annmb_,
        N,
        small_box_data.NN_radial.data(),
        small_box_data.NL_radial.data(),
        domain.type,
        small_box_data.r12.data(),
        small_box_data.r12.data() + size_x12,
        small_box_data.r12.data() + size_x12 * 2,
        nep_data.charge_derivative.data(),
        nep_data.bec.data());
      GPU_CHECK_KERNEL

      // get BEC (angular descriptor part)
      find_bec_angular_small_box<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
        paramb_,
        annmb_,
        N,
        small_box_data.NN_angular.data(),
        small_box_data.NL_angular.data(),
        domain.type,
        small_box_data.r12.data() + size_x12 * 3,
        small_box_data.r12.data() + size_x12 * 4,
        small_box_data.r12.data() + size_x12 * 5,
        nep_data.charge_derivative.data(),
        nep_data.sum_fxyz.data(),
        nep_data.bec.data());
      GPU_CHECK_KERNEL

      scale_bec<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
        N, annmb_.sqrt_epsilon_inf, nep_data.bec.data());
      GPU_CHECK_KERNEL
    }
  }

  find_force_kspace(domain, work);

  find_force_radial_small_box<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
    paramb_,
    annmb_,
    N,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    domain.type,
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    nep_data.Fp.data(),
    paramb_.has_charge ? nep_data.charge_derivative.data() : nullptr,
    paramb_.has_charge ? nep_data.D_real.data() : nullptr,
    nep_data.C6_derivative.data(),
    nep_data.D_C6.data(),
    domain.force,
    domain.force + N,
    domain.force + N * 2,
    domain.virial);
  GPU_CHECK_KERNEL

  find_force_angular_small_box<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
    paramb_,
    annmb_,
    N,
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    domain.type,
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5,
    nep_data.Fp.data(),
    paramb_.has_charge ? nep_data.charge_derivative.data() : nullptr,
    paramb_.has_charge ? nep_data.D_real.data() : nullptr,
    nep_data.C6_derivative.data(),
    nep_data.D_C6.data(),
    nep_data.sum_fxyz.data(),
    domain.force,
    domain.force + N,
    domain.force + N * 2,
    domain.virial);
  GPU_CHECK_KERNEL

  if (zbl_.enabled) {
    find_force_ZBL_small_box<<<grid_size, BLOCK_SIZE, 0, domain.stream>>>(
      paramb_,
      N,
      zbl_,
      small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(),
      domain.type,
      small_box_data.r12.data() + size_x12 * 3,
      small_box_data.r12.data() + size_x12 * 4,
      small_box_data.r12.data() + size_x12 * 5,
      domain.force,
      domain.force + N,
      domain.force + N * 2,
      domain.virial,
      domain.potential);
    GPU_CHECK_KERNEL
  }
}

void NEP_Charge_VDW::compute(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const std::vector<Group>&,
  const float)
{
  const auto domain = make_force_domain(
    N,
    N,
    N,
    box,
    type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    nullptr);
  compute_single_charge(
    model_, workspace_, neighbor_manager_, box, position_per_atom, domain, model_.has_charge());
}

GPU_Vector<float>& NEP_Charge_VDW::get_charge_reference() { return workspace_.data.charge; }

GPU_Vector<float>& NEP_Charge_VDW::get_bec_reference() { return workspace_.data.bec; }

void NEP_Charge_VDW::compute_partitions(
  MultiGPU& devices, Box& box, bool publish, Auxiliary_Force* output)
{
  if (!partitions_)
    partitions_ = std::make_unique<Charge_Partitions<NEP_Charge_VDW_Model>>();
  partitions_->compute(
    model_,
    workspace_,
    devices,
    box,
    publish,
    model_.has_charge(),
    &workspace_.dispersion,
    nullptr,
    output);
}
