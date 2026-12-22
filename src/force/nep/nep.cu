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
  Jiahui Liu: Short-range ZBL repulsion.
  Jiuyang Shi: Temperature-dependent NEP models.
  Denan Li: Reuse of GPU buffers for small-cell NEP evaluation.
  Zaixu Duan: Additional four-body NEP descriptors.
  Yixin Deng: Fixed integer overflow in large-system array indexing.
  Erik Fransson: Increased NEP descriptor limits.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "nep.cuh"
#include "nep_small_box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cstddef>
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

void NEP::initialize_dftd3(const RunInput& run_input, int num_partitions)
{
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty() && tokens[0] == "dftd3") {
      if (tokens.size() != 4 && tokens.size() != 5) {
        PRINT_INPUT_ERROR("dftd3 must have 3 parameters and an optional damping (bj or zero).");
      }
      std::string damping = tokens.size() == 5 ? tokens[4] : "bj";
      std::string xc_functional = tokens[1];
      float rc_potential = get_double_from_token(tokens[2], __FILE__, __LINE__);
      float rc_coordination_number = get_double_from_token(tokens[3], __FILE__, __LINE__);
      dftd3_ = std::make_unique<DFTD3[]>(num_partitions);
      dftd3_[0].initialize(
        xc_functional,
        rc_potential,
        rc_coordination_number,
        paramb_.num_types,
        zbl_.atomic_numbers,
        damping);
      break;
    }
  }
}

NEP::NEP(const char* file_potential, const int num_atoms, const RunInput& run_input)
{
  NEP_Model_File model;
  read_model(file_potential, model);
  upload_parameters(model, annmb_, nep_data);
  resize_workspace(nep_data, num_atoms);
  neighbor_error_.resize(1, {});
  neighbor_manager_.initialize(rc, num_atoms, paramb_.MN_radial);
  nep_data.cpu_NN_radial.resize(num_atoms);
  nep_data.cpu_NN_angular.resize(num_atoms);
  initialize_dftd3(run_input, 1);
}

NEP::NEP(const char* file_potential, const MultiGPU& multigpu, const RunInput& run_input)
{
  NEP_Model_File model;
  read_model(file_potential, model);
  const int count = multigpu.number_of_partitions();
  partitions_.resize(count);
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(multigpu.device_id(p));
    partitions_[p].ann = annmb_;
    upload_parameters(model, partitions_[p].ann, partitions_[p].data);
    if (p == 0) {
      initialize_dftd3(run_input, count);
    } else if (dftd3_) {
      dftd3_[p].initialize_partition(dftd3_[0]);
    }
    CHECK(gpuStreamSynchronize(nullptr));
  }
}

NEP::~NEP() = default;

double NEP::partition_cutoff() const
{
  if (!dftd3_) {
    return rc;
  }
  const double radial = dftd3_[0].rc_radial;
  const double coordination = dftd3_[0].rc_angular;
  return std::max(rc, std::max(radial, 0.5 * radial + coordination));
}

void NEP::read_model(const char* file_potential, NEP_Model_File& model)
{
  std::ifstream input(file_potential);
  if (!input.is_open()) {
    const std::string error = "Cannot open potential file " + std::string(file_potential) + ".";
    PRINT_INPUT_ERROR(error.c_str());
  }
  std::string error;
  if (!model.read(input, error) || !model.validate_md(error)) {
    PRINT_INPUT_ERROR(error.c_str());
  }
  if (model.name != "nep" && model.name != "nep_temperature") {
    PRINT_INPUT_ERROR("NEP requires model nep or nep_temperature.");
  }
  paramb_.model_type = model.name == "nep_temperature" ? 3 : 0;
  paramb_.num_types = model.num_types;

  if (paramb_.num_types == 1) {
    printf("Use the NEP4 potential with %d atom type.\n", paramb_.num_types);
  } else {
    printf("Use the NEP4 potential with %d atom types.\n", paramb_.num_types);
  }
  for (int n = 0; n < paramb_.num_types; ++n) {
    int atomic_number = 0;
    for (int m = 0; m < NUM_ELEMENTS; ++m) {
      if (model.elements[n] == ELEMENTS[m]) {
        atomic_number = m + 1;
        break;
      }
    }
    zbl_.atomic_numbers[n] = atomic_number;
    printf("    type %d (%s with Z = %d).\n", n, model.elements[n].c_str(), zbl_.atomic_numbers[n]);
  }

  zbl_.enabled = model.enable_zbl;
  zbl_.flexible = model.flexible_zbl;
  paramb_.use_typewise_cutoff_zbl = model.use_typewise_cutoff_zbl;
  paramb_.typewise_cutoff_zbl_factor = model.typewise_cutoff_zbl_factor;
  if (zbl_.enabled) {
    zbl_.rc_inner = model.zbl_rc_inner;
    zbl_.rc_outer = model.zbl_rc_outer;
    if (zbl_.flexible) {
      printf("    has the flexible ZBL potential\n");
    } else if (paramb_.use_typewise_cutoff_zbl) {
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

  if (model.has_multiple_cutoffs) {
    printf("    cutoff = \n");
  }
  for (int n = 0; n < paramb_.num_types; ++n) {
    paramb_.rc_radial[n] = model.rc_radial[n];
    paramb_.rc_angular[n] = model.rc_angular[n];
    if (model.has_multiple_cutoffs) {
      printf("    (%g A, %g A)\n", paramb_.rc_radial[n], paramb_.rc_angular[n]);
    }
    if (paramb_.rc_radial[n] > paramb_.rc_radial_max) {
      paramb_.rc_radial_max = paramb_.rc_radial[n];
    }
  }
  if (!model.has_multiple_cutoffs) {
    printf("    radial cutoff = %g A.\n", paramb_.rc_radial[0]);
    printf("    angular cutoff = %g A.\n", paramb_.rc_angular[0]);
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
  printf("    n_max_radial = %d.\n", paramb_.n_max_radial);
  printf("    n_max_angular = %d.\n", paramb_.n_max_angular);
  printf("    basis_size_radial = %d.\n", paramb_.basis_size_radial);
  printf("    basis_size_angular = %d.\n", paramb_.basis_size_angular);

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
  printf("    l_max_3body = %d.\n", paramb_.L_max);
  printf("    has_q_222 = %d.\n", paramb_.has_q_222);
  printf("    has_q_1111 = %d.\n", paramb_.has_q_1111);
  printf("    has_q_112 = %d.\n", paramb_.has_q_112);
  printf("    has_q_123 = %d.\n", paramb_.has_q_123);
  printf("    has_q_233 = %d.\n", paramb_.has_q_233);
  printf("    has_q_134 = %d.\n", paramb_.has_q_134);

  annmb_.num_neurons1 = model.num_neurons1;
  annmb_.dim = model.layout.dim;
  printf("    ANN = %d-%d-1.\n", annmb_.dim, annmb_.num_neurons1);

  rc = paramb_.rc_radial_max;
  paramb_.num_types_sq = paramb_.num_types * paramb_.num_types;
  paramb_.num_c_radial =
    paramb_.num_types_sq * (paramb_.n_max_radial + 1) * (paramb_.basis_size_radial + 1);
  annmb_.num_para_ann = model.layout.number_of_variables_ann;
  annmb_.num_para = model.layout.number_of_variables;
  const int num_para_descriptor = model.layout.number_of_variables_descriptor;
  printf("    number of neural network parameters = %d.\n", annmb_.num_para_ann);
  printf("    number of descriptor parameters = %d.\n", num_para_descriptor);
  printf("    total number of parameters = %d.\n", annmb_.num_para);

  if (zbl_.flexible) {
    const int num_type_zbl = (paramb_.num_types * (paramb_.num_types + 1)) / 2;
    for (int d = 0; d < 10 * num_type_zbl; ++d) {
      zbl_.para[d] = model.zbl_parameters[d];
    }
    zbl_.num_types = paramb_.num_types;
  }
}

void NEP::resize_workspace(NEP_Data& data, size_t num_centers)
{
  data.f12x.resize(num_centers * paramb_.MN_angular);
  data.f12y.resize(num_centers * paramb_.MN_angular);
  data.f12z.resize(num_centers * paramb_.MN_angular);
  data.NN_radial.resize(num_centers);
  data.NL_radial.resize(num_centers * paramb_.MN_radial);
  data.NN_angular.resize(num_centers);
  data.NL_angular.resize(num_centers * paramb_.MN_angular);
  data.Fp.resize(num_centers * annmb_.dim);
  data.sum_fxyz.resize(
    num_centers * (paramb_.n_max_angular + 1) * ((paramb_.L_max + 1) * (paramb_.L_max + 1) - 1));
}

void NEP::upload_parameters(const NEP_Model_File& model, ANN& ann, NEP_Data& data)
{
  data.parameters.resize(ann.num_para + ann.dim);
  data.parameters.copy_from_host(model.parameters.data(), model.parameters.size());
  data.parameters.copy_from_host(model.q_scaler.data(), model.q_scaler.size(), ann.num_para);
  ann.q_scaler = data.parameters.data() + ann.num_para;
  data.energy_reference.resize(model.energy_reference.size());
  data.energy_reference.copy_from_host(model.energy_reference.data());
  ann.energy_reference = data.energy_reference.data();

  float* pointer = data.parameters.data();
  for (int t = 0; t < paramb_.num_types; ++t) {
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    pointer += ann.num_neurons1;
  }
  ann.b1 = pointer;
  pointer += 1;

  ann.c_type_pair = pointer;
}

template <bool use_temperature>
static __global__ void find_descriptor(
  const float temperature,
  NEP::ParaMB paramb,
  NEP::ANN annmb,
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
        int n2 = g_NL_angular[n1 + static_cast<size_t>(N) * i1];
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

    if (use_temperature) {
      q[annmb.dim - 1] = temperature;
    }

    // normalize descriptor
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

    // get energy and energy gradient
    float F = 0.0f, Fp[MAX_DIM] = {0.0f};

    apply_ann_one_layer(
      annmb.dim, annmb.num_neurons1, annmb.w0[t1], annmb.b0[t1], annmb.w1[t1], annmb.b1, q, F, Fp);
    if (n1 < num_owned) {
      g_pe[n1] += double(F) + annmb.energy_reference[t1];
    }

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<size_t>(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
    }
  }
}

static __global__ void find_force_radial(
  NEP::ParaMB paramb,
  NEP::ANN annmb,
  const int N,
  const size_t center_stride,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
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
      int n2 = g_NL[center_stride * i1 + n1];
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
        float tmp12 = g_Fp[center_stride * n + n1] * gnp12 * d12inv;
        float tmp21 = g_Fp[center_stride * n + n2] * gnp21 * d12inv;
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
  NEP::ParaMB paramb,
  NEP::ANN annmb,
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

static __global__ void find_force_ZBL(
  NEP::ParaMB paramb,
  const int N,
  const size_t center_stride,
  const NEP::ZBL zbl,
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
      if (zbl.flexible) {
        int t1, t2;
        if (type1 < type2) {
          t1 = type1;
          t2 = type2;
        } else {
          t1 = type2;
          t2 = type1;
        }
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
          // zi and zj start from 1, so need to minus 1 here
          rc_outer = min(
            (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
            rc_outer);
          rc_inner = 0.0f;
        }
        find_f_and_fp_zbl(
          zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp, paramb.smooth_cutoff);
      }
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

// large box for MD applications
template <bool use_temperature>
void NEP::compute_large_box(
  const int N,
  const float temperature,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  find_nep_neighbors_large_box(
    paramb_, N, box, type, position_per_atom, neighbor_manager_, nep_data, neighbor_error_);

  static int num_calls = 0;
  if (num_calls++ % 1000 == 0) {
    nep_data.NN_radial.copy_to_host(nep_data.cpu_NN_radial.data());
    nep_data.NN_angular.copy_to_host(nep_data.cpu_NN_angular.data());
    int radial_actual = 0;
    int angular_actual = 0;
    for (int n = 0; n < N; ++n) {
      if (radial_actual < nep_data.cpu_NN_radial[n]) {
        radial_actual = nep_data.cpu_NN_radial[n];
      }
      if (angular_actual < nep_data.cpu_NN_angular[n]) {
        angular_actual = nep_data.cpu_NN_angular[n];
      }
    }
    std::ofstream output_file("neighbor.out", std::ios_base::app);
    output_file << "Neighbor info at step " << num_calls - 1 << ": "
                << "radial(max=" << paramb_.MN_radial << ",actual=" << radial_actual
                << "), angular(max=" << paramb_.MN_angular << ",actual=" << angular_actual << ")."
                << std::endl;
    output_file.close();
  }

  compute_large_box_forces<use_temperature>(
    N,
    N,
    N,
    temperature,
    box,
    type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    annmb_,
    nep_data,
    nullptr);
}

void NEP::compute_partition(int p, MultiGPU::Partition& part, Box& box, float temperature)
{
  Atom& atom = part.atom;
  if (atom.number_of_atoms == 0) {
    return;
  }
  auto& data = partitions_[p].data;
  const size_t capacity = data.NN_radial.size();
  const size_t centers = part.num_centers;
  if (centers > capacity) {
    resize_workspace(data, std::max(centers, capacity + capacity / 8));
  }

  const size_t stride = part.local_position.size() / 3;
  const double* position = part.local_position.data();
  const auto& neighbors = part.neighbor_manager;
  const auto stream = part.stream.get();
  gpu_find_nep_neighbors_large_box<<<(part.num_centers - 1) / 64 + 1, 64, 0, stream>>>(
    paramb_,
    part.num_centers,
    neighbors.get_candidate_stride(),
    centers,
    box,
    part.local_type.data(),
    position,
    position + stride,
    position + 2 * stride,
    neighbors.get_candidate_NN().data(),
    neighbors.get_candidate_NL().data(),
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    nullptr);
  GPU_CHECK_KERNEL

  if (is_temperature_dependent()) {
    compute_large_box_forces<true>(
      atom.number_of_atoms,
      part.num_centers,
      stride,
      temperature,
      box,
      part.local_type,
      part.local_position,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      partitions_[p].ann,
      data,
      stream);
  } else {
    compute_large_box_forces<false>(
      atom.number_of_atoms,
      part.num_centers,
      stride,
      temperature,
      box,
      part.local_type,
      part.local_position,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      partitions_[p].ann,
      data,
      stream);
  }
  if (dftd3_) {
    dftd3_[p].compute_large_box(
      part.num_local,
      part.num_centers,
      atom.number_of_atoms,
      box,
      part.local_type,
      part.local_position,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      stream);
  }
}

template <bool use_temperature>
void NEP::compute_large_box_forces(
  int num_owned,
  int num_centers,
  size_t position_stride,
  float temperature,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const ANN& ann,
  NEP_Data& data,
  gpuStream_t stream)
{
  const int center_blocks = (num_centers - 1) / 64 + 1;
  const int owned_blocks = (num_owned - 1) / 64 + 1;
  const size_t result_stride = num_owned;

  find_descriptor<use_temperature><<<center_blocks, 64, 0, stream>>>(
    temperature,
    paramb_,
    ann,
    num_centers,
    num_owned,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + position_stride,
    position_per_atom.data() + position_stride * 2,
    potential_per_atom.data(),
    data.Fp.data(),
    data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  find_force_radial<<<owned_blocks, 64, 0, stream>>>(
    paramb_,
    ann,
    num_owned,
    num_centers,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + position_stride,
    position_per_atom.data() + position_stride * 2,
    data.Fp.data(),
    force_per_atom.data(),
    force_per_atom.data() + result_stride,
    force_per_atom.data() + result_stride * 2,
    virial_per_atom.data());
  GPU_CHECK_KERNEL

  find_partial_force_angular<<<center_blocks, 64, 0, stream>>>(
    paramb_,
    ann,
    num_centers,
    num_owned,
    box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + position_stride,
    position_per_atom.data() + position_stride * 2,
    data.Fp.data(),
    data.sum_fxyz.data(),
    data.f12x.data(),
    data.f12y.data(),
    data.f12z.data());
  GPU_CHECK_KERNEL

  find_properties_many_body(
    num_owned,
    box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    data.f12x.data(),
    data.f12y.data(),
    data.f12z.data(),
    position_per_atom,
    force_per_atom,
    virial_per_atom,
    num_centers,
    position_stride,
    stream);

  if (zbl_.enabled) {
    find_force_ZBL<<<owned_blocks, 64, 0, stream>>>(
      paramb_,
      num_owned,
      num_centers,
      zbl_,
      box,
      data.NN_angular.data(),
      data.NL_angular.data(),
      type.data(),
      position_per_atom.data(),
      position_per_atom.data() + position_stride,
      position_per_atom.data() + position_stride * 2,
      force_per_atom.data(),
      force_per_atom.data() + result_stride,
      force_per_atom.data() + result_stride * 2,
      virial_per_atom.data(),
      potential_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

// small box possibly used for active learning:
template <bool use_temperature>
void NEP::compute_small_box(
  const int N,
  const float temperature,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int BLOCK_SIZE = 64;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;

  const size_t size_x12 = small_box_data.r12.size() / 6;

  find_nep_neighbors_small_box(
    paramb_, N, box, ebox_, type, position_per_atom, small_box_data, neighbor_error_);

  static int num_calls = 0;
  if (num_calls++ % 1000 == 0) {
    std::vector<int> cpu_NN_radial(N);
    std::vector<int> cpu_NN_angular(N);
    small_box_data.NN_radial.copy_to_host(cpu_NN_radial.data());
    small_box_data.NN_angular.copy_to_host(cpu_NN_angular.data());
    int radial_actual = 0;
    int angular_actual = 0;
    for (int n = 0; n < N; ++n) {
      if (radial_actual < cpu_NN_radial[n]) {
        radial_actual = cpu_NN_radial[n];
      }
      if (angular_actual < cpu_NN_angular[n]) {
        angular_actual = cpu_NN_angular[n];
      }
    }
    std::ofstream output_file("neighbor.out", std::ios_base::app);
    output_file << "Neighbor info at step " << num_calls - 1 << ": "
                << "radial(max=" << paramb_.MN_radial << ",actual=" << radial_actual
                << "), angular(max=" << paramb_.MN_angular << ",actual=" << angular_actual << ")."
                << std::endl;
    output_file.close();
  }

  find_descriptor_small_box<use_temperature><<<grid_size, BLOCK_SIZE>>>(
    temperature,
    paramb_,
    annmb_,
    N,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    type.data(),
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5,
    potential_per_atom.data(),
    nep_data.Fp.data(),
    virial_per_atom.data(),
    nep_data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  find_force_radial_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    type.data(),
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    nep_data.Fp.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    virial_per_atom.data());
  GPU_CHECK_KERNEL

  find_force_angular_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb_,
    annmb_,
    N,
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    type.data(),
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5,
    nep_data.Fp.data(),
    nep_data.sum_fxyz.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    virial_per_atom.data());
  GPU_CHECK_KERNEL

  if (zbl_.enabled) {
    find_force_ZBL_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb_,
      N,
      zbl_,
      small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(),
      type.data(),
      small_box_data.r12.data() + size_x12 * 3,
      small_box_data.r12.data() + size_x12 * 4,
      small_box_data.r12.data() + size_x12 * 5,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void NEP::compute(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const std::vector<Group>&,
  const float temperature)
{
  if (is_temperature_dependent()) {
    compute_impl<true>(
      N,
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else {
    compute_impl<false>(
      N, 0.0f, box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

template <bool use_temperature>
void NEP::compute_impl(
  const int N,
  const float temperature,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const bool is_small_box = get_nep_expanded_box(N, paramb_.rc_radial_max, box, ebox_);
  if (is_small_box) {
    neighbor_manager_.invalidate();
    // update small_box_data
    if (small_box_data.NN_radial.size() != static_cast<size_t>(N)) {
      const size_t size_x12 = get_nep_plane_size(N, paramb_.MN_radial, paramb_.MN_angular);

      small_box_data.NN_radial.resize(N);
      small_box_data.NL_radial.resize(size_x12);
      small_box_data.NN_angular.resize(N);
      small_box_data.NL_angular.resize(size_x12);
      small_box_data.r12.resize(size_x12 * 6);
    }

    compute_small_box<use_temperature>(
      N,
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else {
    compute_large_box<use_temperature>(
      N,
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  }
  if (dftd3_) {
    dftd3_[0].compute(
      N, box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}
