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
  Yong Wang: Corrected forces under the charge-neutrality constraint.
  Zaixu Duan: Additional four-body NEP descriptors.
  Paul Erhart: Cutoff-dependent default PPPM mesh spacing.
  Benrui Tang: Add qNEP mode 3.
------------------------------------------------------------------------------*/

#include "force/ewald_partition.cuh"
#include "force/neighbor.cuh"
#include "force/pppm_partition.cuh"
#include "nep_charge.cuh"
#include "nep_charge_small_box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_utilities.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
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

void NEP_Charge::check_ewald_pppm(const RunInput& run_input)
{
  // With alpha = pi / rc_radial, the default spacing keeps alpha * spacing at or below pi / 6.
  pppm_spacing_ = std::fmin(1.0, paramb_.rc_radial / 6.0);
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty() && tokens[0] == "kspace") {
      if (tokens.size() < 2 || tokens.size() > 3) {
        PRINT_INPUT_ERROR("kspace requires ewald or pppm [spacing].");
      }
      if (tokens[1] == "ewald") {
        if (tokens.size() != 2) {
          PRINT_INPUT_ERROR("kspace ewald does not accept spacing.");
        }
        use_pppm_ = false;
      } else if (tokens[1] == "pppm") {
        use_pppm_ = true;
        if (
          tokens.size() == 3 && (!is_valid_real(tokens[2], &pppm_spacing_) ||
                                 !(pppm_spacing_ >= 0.2 && pppm_spacing_ <= 2.0))) {
          PRINT_INPUT_ERROR("PPPM spacing must be a finite number between 0.2 and 2.0 A.");
        }
      } else {
        std::cout << "kspace method can only be ewald or pppm\n";
        exit(1);
      }
    }
  }
}

void NEP_Charge::check_need_bec(const RunInput& run_input)
{
  need_bec_ = false;
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty()) {
      if (tokens[0] == "compute_dpdt") {
        need_bec_ = true;
        break;
      }

      if (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf") {
        for (size_t n = 3; n < tokens.size(); ++n) {
          if (tokens[n] == "bec") {
            need_bec_ = true;
            break;
          }
        }
        if (need_bec_) {
          break;
        }
      }

      if (tokens[0] == "add_efield") {
        if (
          tokens.size() == 4 || tokens.size() == 6 ||
          ((tokens.size() == 5 || tokens.size() == 7) && tokens.back() == "bec")) {
          need_bec_ = true;
          break;
        }
      }
    }
  }
}

static bool check_need_peratom_virial(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (tokens.empty()) {
      continue;
    }
    if (
      tokens[0] == "compute_hac" || tokens[0] == "compute_hnemd" ||
      tokens[0] == "compute_hnemdec" || tokens[0] == "compute_shc" || tokens[0] == "compute_gkma" ||
      tokens[0] == "compute_hnema" || tokens[0] == "dump_shock_nemd") {
      return true;
    }
    if (tokens[0] == "compute") {
      for (const auto& token : tokens) {
        if (token == "virial" || token == "jp") {
          return true;
        }
      }
    }
    if (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf") {
      for (const auto& token : tokens) {
        if (token == "virial") {
          return true;
        }
      }
    }
  }
  return false;
}

void NEP_Charge::initialize_dftd3(const RunInput& run_input)
{
  has_dftd3_ = false;
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty() && tokens[0] == "dftd3") {
      has_dftd3_ = true;
      if (tokens.size() != 4) {
        std::cout << "dftd3 must have 3 parameters\n";
        exit(1);
      }
      std::string xc_functional = tokens[1];
      float rc_potential = get_double_from_token(tokens[2], __FILE__, __LINE__);
      float rc_coordination_number = get_double_from_token(tokens[3], __FILE__, __LINE__);
      dftd3_.initialize(
        xc_functional,
        rc_potential,
        rc_coordination_number,
        get_first_potential_filename(run_input));
      break;
    }
  }
}

NEP_Charge::NEP_Charge(const char* file_potential, const int num_atoms, const RunInput& run_input)
  : NEP_Charge(file_potential, num_atoms, run_input, nullptr)
{
}

NEP_Charge::NEP_Charge(
  const char* file_potential,
  const int num_atoms,
  const RunInput& run_input,
  const Partition* partition)
{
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
  if (model.name == "qnep1") {
    paramb_.charge_mode = 1;
  } else if (model.name == "qnep2") {
    paramb_.charge_mode = 2;
  } else if (model.name == "qnep3") {
    paramb_.charge_mode = 3;
  } else {
    PRINT_INPUT_ERROR("NEP_Charge requires model qnep1, qnep2 or qnep3.");
  }
  paramb_.num_types = model.num_types;

  if (paramb_.num_types == 1) {
    printf(
      "Use the NEP4-Charge%d potential with %d atom type.\n",
      paramb_.charge_mode,
      paramb_.num_types);
  } else {
    printf(
      "Use the NEP4-Charge%d potential with %d atom types.\n",
      paramb_.charge_mode,
      paramb_.num_types);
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
  paramb_.use_typewise_cutoff_zbl = model.use_typewise_cutoff_zbl;
  paramb_.typewise_cutoff_zbl_factor = model.typewise_cutoff_zbl_factor;
  if (zbl_.enabled) {
    zbl_.rc_inner = model.zbl_rc_inner;
    zbl_.rc_outer = model.zbl_rc_outer;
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

  paramb_.rc_radial = model.rc_radial[0];
  paramb_.rc_angular = model.rc_angular[0];
  printf("    radial cutoff = %g A.\n", paramb_.rc_radial);
  printf("    angular cutoff = %g A.\n", paramb_.rc_angular);

  printf("    MN_radial = %d.\n", model.max_radial);
  printf("    MN_angular = %d.\n", model.max_angular);
  paramb_.MN_radial = model.max_radial;
  paramb_.MN_angular = model.max_angular;

  paramb_.n_max_radial = model.n_max_radial;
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

  // calculated parameters:
  rc = paramb_.rc_radial; // largest cutoff
  paramb_.num_types_sq = paramb_.num_types * paramb_.num_types;

  annmb_.num_para_ann = model.layout.number_of_variables_ann;
  annmb_.num_para = model.layout.number_of_variables;
  const int num_para_descriptor = model.layout.number_of_variables_descriptor;
  printf("    number of neural network parameters = %d.\n", annmb_.num_para_ann);
  printf("    number of descriptor parameters = %d.\n", num_para_descriptor);
  printf("    total number of parameters = %d.\n", annmb_.num_para);

  paramb_.num_c_radial =
    paramb_.num_types_sq * (paramb_.n_max_radial + 1) * (paramb_.basis_size_radial + 1);

  // Store ANN parameters, type-pair-major descriptor coefficients and scalers in one buffer.
  load_parameters(model, nep_data, annmb_);

  // charge related parameters and data
  charge_para_.alpha = float(PI) / paramb_.rc_radial; // a good value
  check_ewald_pppm(run_input);
  check_need_bec(run_input);
  slab_.initialize(run_input, paramb_.rc_radial);
  if (use_pppm_) {
    pppm_.initialize(charge_para_.alpha, check_need_peratom_virial(run_input), pppm_spacing_);
  } else {
    ewald_.initialize(charge_para_.alpha);
  }
  charge_para_.two_alpha_over_sqrt_pi = 2.0f * charge_para_.alpha / sqrt(float(PI));
  nep_data.D_real.resize(num_atoms);
  nep_data.charge.resize(num_atoms);
  if (need_bec_) {
    nep_data.bec.resize(static_cast<size_t>(num_atoms) * 9);
  }
  if (!partition)
    initialize_single_workspace(num_atoms);
  initialize_dftd3(run_input);

  if (partition && !has_dftd3_) {
    if (partition->num_partitions() < 1)
      PRINT_INPUT_ERROR("qNEP requires an initialized partition.");
    if (use_pppm_)
      partitioned_pppm_ = std::make_unique<PPPMPartition>();
    else
      partitioned_ewald_ = std::make_unique<EwaldPartition>(
        charge_para_.alpha, partition->num_partitions(), partition->is_emulated());
    local_.resize(partition->num_partitions());
    for (int p = 0; p < partition->num_partitions(); ++p) {
      auto& data = local_[p].data;
      local_charge_.bind(p, data.charge);
      local_D_real_.bind(p, data.D_real);
      local_bec_.bind(p, data.bec);
      local_[p].ann = annmb_;
      if (p > 0 && !partition->is_emulated()) {
        partition->set_device(p);
        load_parameters(model, data, local_[p].ann);
      }
    }
    partition->set_device(0);
  }
}

void NEP_Charge::resize_workspace(NEP_Charge_Data& data, size_t capacity)
{
  data.charge_derivative.resize(capacity * annmb_.dim);
  data.f12x.resize(capacity * paramb_.MN_angular);
  data.f12y.resize(capacity * paramb_.MN_angular);
  data.f12z.resize(capacity * paramb_.MN_angular);
  if (!data.neighbor_error.size())
    data.neighbor_error.resize(1, {});
  data.NN_radial.resize(capacity);
  data.NL_radial.resize(capacity * paramb_.MN_radial);
  data.NN_angular.resize(capacity);
  data.NL_angular.resize(capacity * paramb_.MN_angular);
  data.Fp.resize(capacity * annmb_.dim);
  data.sum_fxyz.resize(
    capacity * (paramb_.n_max_angular + 1) * ((paramb_.L_max + 1) * (paramb_.L_max + 1) - 1));
}

void NEP_Charge::initialize_single_workspace(int num_atoms)
{
  resize_workspace(nep_data, num_atoms);
  nep_data.cpu_NN_radial.resize(num_atoms);
  nep_data.cpu_NN_angular.resize(num_atoms);
  neighbor_manager_.initialize(rc, num_atoms, paramb_.MN_radial);
}

NEP_Charge::~NEP_Charge() = default;

void NEP_Charge::load_parameters(const NEP_Model_File& model, NEP_Charge_Data& data, ANN& ann)
{
  data.parameters.resize(ann.num_para + ann.dim);
  data.parameters.copy_from_host(model.parameters.data(), model.parameters.size());
  data.parameters.copy_from_host(model.q_scaler.data(), model.q_scaler.size(), ann.num_para);

  const int num_outputs = 2;
  float* pointer = data.parameters.data();
  for (int t = 0; t < paramb_.num_types; ++t) {
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    pointer += ann.num_neurons1 * num_outputs;
  }
  ann.sqrt_epsilon_inf = pointer;
  pointer += 1;
  ann.b1 = pointer;
  pointer += 1;

  ann.c_type_pair = pointer;
  ann.q_scaler = data.parameters.data() + ann.num_para;
  data.energy_reference.resize(model.energy_reference.size());
  data.energy_reference.copy_from_host(model.energy_reference.data());
  ann.energy_reference = data.energy_reference.data();
}

template <>
inline __device__ NEP_Cutoffs get_nep_cutoffs(const NEP_Charge::ParaMB& paramb, int, int)
{
  return {paramb.rc_radial, paramb.rc_angular};
}

static __global__ void find_descriptor(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
  const int num_centers,
  const size_t center_stride,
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
  float* g_sum_fxyz)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < num_centers) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + center_stride * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      find_fc(rc, rcinv, d12, fc12);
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
        int n2 = g_NL_angular[n1 + center_stride * i1];
        float x12 = g_x[n2] - x1;
        float y12 = g_y[n2] - y1;
        float z12 = g_z[n2] - z1;
        apply_mic(box, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = paramb.rc_angular;
        float rcinv = 1.0f / rc;
        find_fc(rc, rcinv, d12, fc12);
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
        g_sum_fxyz[(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * center_stride + n1] =
          s[abc];
      }
    }

    // normalize descriptor
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

    float F = 0.0f, Fp[MAX_DIM] = {0.0f};
    float charge = 0.0f;
    float charge_derivative[MAX_DIM] = {0.0f};

    apply_ann_one_layer_charge(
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
      charge_derivative);

    g_pe[n1] += double(F) + annmb.energy_reference[t1];
    g_charge[n1] = charge;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[d * center_stride + n1] = Fp[d] * annmb.q_scaler[d];
      g_charge_derivative[d * center_stride + n1] = charge_derivative[d] * annmb.q_scaler[d];
    }
  }
}

static __global__ void zero_total_charge(const int N, float* g_charge)
{
  int tid = threadIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ float s_charge[1024];
  float charge = 0.0f;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      charge += g_charge[n];
    }
  }
  s_charge[tid] = charge;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_charge[tid] += s_charge[tid + offset];
    }
    __syncthreads();
  }

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      g_charge[n] -= s_charge[0] / N;
    }
  }
}

// Chain rule correction: zero_total_charge shifted q by -mean(q),
// so D_real must be shifted by -mean(D_real) for consistent forces.
// Uses double accumulator for numerical precision.
static __global__ void zero_mean_D_real(const int N, float* g_D_real)
{
  int tid = threadIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_sum[1024];
  double sum = 0.0;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      sum += (double)g_D_real[n];
    }
  }
  s_sum[tid] = sum;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_sum[tid] += s_sum[tid + offset];
    }
    __syncthreads();
  }

  float mean_D = (float)(s_sum[0] / N);
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      g_D_real[n] -= mean_D;
    }
  }
}

static __global__ void find_bec_diagonal(const size_t N, const float* g_q, float* g_bec)
{
  const size_t n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    g_bec[n1 + N * 0] = g_q[n1];
    g_bec[n1 + N * 1] = 0.0f;
    g_bec[n1 + N * 2] = 0.0f;
    g_bec[n1 + N * 3] = 0.0f;
    g_bec[n1 + N * 4] = g_q[n1];
    g_bec[n1 + N * 5] = 0.0f;
    g_bec[n1 + N * 6] = 0.0f;
    g_bec[n1 + N * 7] = 0.0f;
    g_bec[n1 + N * 8] = g_q[n1];
  }
}

static __device__ __forceinline__ void
add_bec_pair(int owned, int n1, int n2, const float* r12, const float* f12, float* bec)
{
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      const float value = 0.5f * (r12[a] * f12[b]);
      const size_t offset = static_cast<size_t>(3 * a + b) * owned;
      if (n1 < owned)
        atomicAdd(&bec[offset + n1], value);
      if (n2 < owned)
        atomicAdd(&bec[offset + n2], -value);
    }
  }
}

static __global__ void find_bec_radial(
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int owned,
  const int centers,
  const size_t center_stride,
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
  if (n1 < centers) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + center_stride * i1];
      if (n1 >= owned && n2 >= owned)
        continue;
      int t2 = g_type[n2];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float fc12, fcp12;
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      float f12[3] = {0.0f};

      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        const float tmp12 = g_charge_derivative[n1 + n * center_stride] * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }

      add_bec_pair(owned, n1, n2, r12, f12, g_bec);
    }
  }
}

static __global__ void find_bec_angular(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
  const int owned,
  const int centers,
  const size_t center_stride,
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
  if (n1 < centers) {
    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_charge_derivative[(paramb.n_max_radial + 1 + d) * center_stride + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz
          [(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * center_stride + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int n2 = g_NL_angular[n1 + center_stride * i1];
      if (n1 >= owned && n2 >= owned)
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
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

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

      add_bec_pair(owned, n1, n2, r12, f12, g_bec);
    }
  }
}

static __global__ void scale_bec(const size_t N, const float* sqrt_epsilon_inf, float* g_bec)
{
  const size_t n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    for (int d = 0; d < 9; ++d) {
      g_bec[n1 + N * d] *= sqrt_epsilon_inf[0];
    }
  }
}

static __global__ void find_force_radial(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
  const int num_owned,
  const size_t center_stride,
  const size_t result_stride,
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
      int n2 = g_NL[n1 + center_stride * i1];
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
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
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
        float tmp12 =
          g_Fp[n1 + n * center_stride] + g_charge_derivative[n1 + n * center_stride] * g_D_real[n1];
        float tmp21 =
          g_Fp[n2 + n * center_stride] + g_charge_derivative[n2 + n * center_stride] * g_D_real[n2];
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
    g_virial[n1 + 0 * result_stride] += s_sxx;
    g_virial[n1 + 1 * result_stride] += s_syy;
    g_virial[n1 + 2 * result_stride] += s_szz;
    g_virial[n1 + 3 * result_stride] += s_sxy;
    g_virial[n1 + 4 * result_stride] += s_sxz;
    g_virial[n1 + 5 * result_stride] += s_syz;
    g_virial[n1 + 6 * result_stride] += s_syx;
    g_virial[n1 + 7 * result_stride] += s_szx;
    g_virial[n1 + 8 * result_stride] += s_szy;
  }
}

static __global__ void find_partial_force_angular(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
  const int num_centers,
  const size_t center_stride,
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
  const float* __restrict__ g_sum_fxyz,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < num_centers) {

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      float tmp =
        g_Fp[(paramb.n_max_radial + 1 + d) * center_stride + n1] +
        g_charge_derivative[(paramb.n_max_radial + 1 + d) * center_stride + n1] * g_D_real[n1];
      Fp[d] = tmp;
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz
          [(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * center_stride + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      size_t index = i1 * center_stride + n1;
      int n2 = g_NL_angular[n1 + center_stride * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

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
  NEP_Charge::ParaMB paramb,
  const int num_owned,
  const size_t center_stride,
  const size_t result_stride,
  const NEP_Charge::ZBL zbl,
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
  if (n1 < num_owned) {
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
      find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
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
    g_virial[n1 + 0 * result_stride] += s_sxx;
    g_virial[n1 + 1 * result_stride] += s_syy;
    g_virial[n1 + 2 * result_stride] += s_szz;
    g_virial[n1 + 3 * result_stride] += s_sxy;
    g_virial[n1 + 4 * result_stride] += s_sxz;
    g_virial[n1 + 5 * result_stride] += s_syz;
    g_virial[n1 + 6 * result_stride] += s_syx;
    g_virial[n1 + 7 * result_stride] += s_szx;
    g_virial[n1 + 8 * result_stride] += s_szy;
    g_pe[n1] += s_pe;
  }
}

static __global__ void find_force_charge_real_space(
  const int num_owned,
  const size_t center_stride,
  const size_t result_stride,
  const NEP_Charge::Charge_Para charge_para,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const float* g_charge,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe,
  float* g_D_real)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < num_owned) {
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
    float q1 = g_charge[n1];
    float s_pe = -charge_para.two_alpha_over_sqrt_pi * 0.5f * q1 * q1; // self energy part
    float D_real = -q1 * charge_para.two_alpha_over_sqrt_pi;           // self energy part

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + center_stride * i1];
      float q2 = g_charge[n2];
      float qq = q1 * q2;
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;

      float erfc_r = erfc(charge_para.alpha * d12) * d12inv;
      D_real += q2 * erfc_r;
      s_pe += 0.5f * qq * erfc_r;
      float f2 = erfc_r + charge_para.two_alpha_over_sqrt_pi *
                            exp(-charge_para.alpha * charge_para.alpha * d12 * d12);
      f2 *= -0.5f * K_C_SP * qq * d12inv * d12inv;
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
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    g_virial[n1 + 0 * result_stride] += s_sxx;
    g_virial[n1 + 1 * result_stride] += s_syy;
    g_virial[n1 + 2 * result_stride] += s_szz;
    g_virial[n1 + 3 * result_stride] += s_sxy;
    g_virial[n1 + 4 * result_stride] += s_sxz;
    g_virial[n1 + 5 * result_stride] += s_syz;
    g_virial[n1 + 6 * result_stride] += s_syx;
    g_virial[n1 + 7 * result_stride] += s_szx;
    g_virial[n1 + 8 * result_stride] += s_szy;
    g_D_real[n1] += K_C_SP * D_real;
    g_pe[n1] += K_C_SP * s_pe;
  }
}

static __global__ void find_charge_self_energy(
  const NEP_Charge::Charge_Para charge_para,
  const int N,
  const float* g_charge,
  double* g_pe,
  float* g_D_real)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const float q1 = g_charge[n1];
    const float s_pe = -charge_para.two_alpha_over_sqrt_pi * 0.5f * q1 * q1;
    const float D_real = -q1 * charge_para.two_alpha_over_sqrt_pi;
    g_D_real[n1] += K_C_SP * D_real;
    g_pe[n1] += K_C_SP * s_pe;
  }
}

struct NEP_Charge::View {
  NEP_Charge_Data& data;
  const ANN& ann;
  AtomArrays atoms;
  ManyBodyLayout layout;
};

NEP_Charge::View NEP_Charge::local_view(int p, const LocalPartition& part)
{
  return {
    local_[p].data,
    local_[p].ann,
    part.atoms,
    {part.layout.num_owned(),
     part.layout.num_centers(),
     local_[p].data.NN_radial.size(),
     part.atoms.type.size(),
     part.atoms.potential.size(),
     part.stream}};
}

void NEP_Charge::compute_local_descriptors(
  int p, const LocalPartition& part, const Box& box, int num_atoms)
{
  auto& data = local_[p].data;
  const size_t centers = part.layout.num_centers();
  if (centers > data.NN_radial.size()) {
    const size_t capacity = Partition::grow_capacity(data.NN_radial.size(), centers, num_atoms);
    resize_workspace(data, capacity);
    data.charge.resize(capacity);
    data.D_real.resize(capacity);
    if (need_bec_)
      data.bec.resize(9 * capacity);
  }
  compute_descriptors(
    local_view(p, part),
    box,
    part.neighbors.stride(),
    part.neighbors.NN.data(),
    part.neighbors.NL.data(),
    p);
}

void NEP_Charge::compute_local_real_space(int p, const LocalPartition& part, const Box& box)
{
  local_[p].data.D_real.fill_async(0.0f, part.stream);
  compute_real_space(local_view(p, part), box);
}

void NEP_Charge::compute_descriptors(
  const View& view,
  const Box& box,
  size_t candidate_stride,
  const int* NN,
  const int* NL,
  int partition)
{
  const auto& atoms = view.atoms;
  auto& data = view.data;
  const auto& layout = view.layout;
  const int blocks = (layout.centers - 1) / 64 + 1;
  gpu_find_nep_neighbors_large_box<<<blocks, 64, 0, layout.stream>>>(
    paramb_,
    layout.centers,
    candidate_stride,
    layout.center_stride,
    box,
    atoms.type.data(),
    atoms.position.data(),
    atoms.position.data() + layout.position_stride,
    atoms.position.data() + layout.position_stride * 2,
    NN,
    NL,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    data.neighbor_error.data(),
    partition >= 0);
  GPU_CHECK_KERNEL
  if (partition < 0) {
    check_nep_neighbors(data.neighbor_error, layout.stream);
  }

  static int num_calls = 0;
  if (partition < 0 && num_calls++ % 1000 == 0) {
    data.NN_radial.copy_to_host(data.cpu_NN_radial.data());
    data.NN_angular.copy_to_host(data.cpu_NN_angular.data());
    int radial_actual = 0;
    int angular_actual = 0;
    for (int n = 0; n < layout.centers; ++n) {
      if (radial_actual < data.cpu_NN_radial[n]) {
        radial_actual = data.cpu_NN_radial[n];
      }
      if (angular_actual < data.cpu_NN_angular[n]) {
        angular_actual = data.cpu_NN_angular[n];
      }
    }
    std::ofstream output_file("neighbor.out", std::ios_base::app);
    output_file << "Neighbor info at step " << num_calls - 1 << ": "
                << "radial(max=" << paramb_.MN_radial << ",actual=" << radial_actual
                << "), angular(max=" << paramb_.MN_angular << ",actual=" << angular_actual << ")."
                << std::endl;
    output_file.close();
  }

  find_descriptor<<<blocks, 64, 0, layout.stream>>>(
    paramb_,
    view.ann,
    layout.centers,
    layout.center_stride,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    atoms.type.data(),
    atoms.position.data(),
    atoms.position.data() + layout.position_stride,
    atoms.position.data() + layout.position_stride * 2,
    atoms.potential.data(),
    data.Fp.data(),
    data.charge.data(),
    data.charge_derivative.data(),
    data.sum_fxyz.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge::compute_bec(const View& view, const Box& box)
{
  auto& data = view.data;
  const auto& layout = view.layout;
  const int owned_blocks = (layout.owned - 1) / 64 + 1;
  const int center_blocks = (layout.centers - 1) / 64 + 1;
  const double* x = view.atoms.position.data();
  const double* y = x + layout.position_stride;
  const double* z = y + layout.position_stride;

  find_bec_diagonal<<<owned_blocks, 64, 0, layout.stream>>>(
    layout.owned, data.charge.data(), data.bec.data());
  GPU_CHECK_KERNEL

  find_bec_radial<<<center_blocks, 64, 0, layout.stream>>>(
    paramb_,
    view.ann,
    layout.owned,
    layout.centers,
    layout.center_stride,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    view.atoms.type.data(),
    x,
    y,
    z,
    data.charge_derivative.data(),
    data.bec.data());
  GPU_CHECK_KERNEL

  find_bec_angular<<<center_blocks, 64, 0, layout.stream>>>(
    paramb_,
    view.ann,
    layout.owned,
    layout.centers,
    layout.center_stride,
    box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    view.atoms.type.data(),
    x,
    y,
    z,
    data.charge_derivative.data(),
    data.sum_fxyz.data(),
    data.bec.data());
  GPU_CHECK_KERNEL

  scale_bec<<<owned_blocks, 64, 0, layout.stream>>>(
    layout.owned, view.ann.sqrt_epsilon_inf, data.bec.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge::compute_real_space(const View& view, const Box& box)
{
  const auto& atoms = view.atoms;
  auto& data = view.data;
  const auto& layout = view.layout;
  const int owned_blocks = (layout.owned - 1) / 64 + 1;
  find_force_charge_real_space<<<owned_blocks, 64, 0, layout.stream>>>(
    layout.owned,
    layout.center_stride,
    layout.result_stride,
    charge_para_,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.charge.data(),
    atoms.position.data(),
    atoms.position.data() + layout.position_stride,
    atoms.position.data() + layout.position_stride * 2,
    atoms.force.data(),
    atoms.force.data() + layout.result_stride,
    atoms.force.data() + layout.result_stride * 2,
    atoms.virial.data(),
    atoms.potential.data(),
    data.D_real.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge::compute_forces(const View& view, const Box& box)
{
  const auto& atoms = view.atoms;
  auto& data = view.data;
  const auto& layout = view.layout;
  const int owned_blocks = (layout.owned - 1) / 64 + 1;
  const int center_blocks = (layout.centers - 1) / 64 + 1;
  find_force_radial<<<owned_blocks, 64, 0, layout.stream>>>(
    paramb_,
    view.ann,
    layout.owned,
    layout.center_stride,
    layout.result_stride,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    atoms.type.data(),
    atoms.position.data(),
    atoms.position.data() + layout.position_stride,
    atoms.position.data() + layout.position_stride * 2,
    data.Fp.data(),
    data.charge_derivative.data(),
    data.D_real.data(),
    atoms.force.data(),
    atoms.force.data() + layout.result_stride,
    atoms.force.data() + layout.result_stride * 2,
    atoms.virial.data());
  GPU_CHECK_KERNEL

  find_partial_force_angular<<<center_blocks, 64, 0, layout.stream>>>(
    paramb_,
    view.ann,
    layout.centers,
    layout.center_stride,
    box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    atoms.type.data(),
    atoms.position.data(),
    atoms.position.data() + layout.position_stride,
    atoms.position.data() + layout.position_stride * 2,
    data.Fp.data(),
    data.charge_derivative.data(),
    data.D_real.data(),
    data.sum_fxyz.data(),
    data.f12x.data(),
    data.f12y.data(),
    data.f12z.data());
  GPU_CHECK_KERNEL

  find_properties_many_body(
    layout,
    box,
    data.NN_angular.data(),
    data.NL_angular.data(),
    data.f12x.data(),
    data.f12y.data(),
    data.f12z.data(),
    atoms.position,
    atoms.force,
    atoms.virial);
  GPU_CHECK_KERNEL

  if (zbl_.enabled) {
    find_force_ZBL<<<owned_blocks, 64, 0, layout.stream>>>(
      paramb_,
      layout.owned,
      layout.center_stride,
      layout.result_stride,
      zbl_,
      box,
      data.NN_angular.data(),
      data.NL_angular.data(),
      atoms.type.data(),
      atoms.position.data(),
      atoms.position.data() + layout.position_stride,
      atoms.position.data() + layout.position_stride * 2,
      atoms.force.data(),
      atoms.force.data() + layout.result_stride,
      atoms.force.data() + layout.result_stride * 2,
      atoms.virial.data(),
      atoms.potential.data());
    GPU_CHECK_KERNEL
  }
}

void NEP_Charge::compute_partitioned(
  Partition& partition, int& axis, int num_atoms, Box& box, const AtomArrays& atoms)
{
  if (!box.pbc_x || !box.pbc_y)
    PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
  if (!box.pbc_z) {
    if (axis == 2)
      PRINT_INPUT_ERROR("qNEP slab partition direction must be x or y.");
    slab_.prepare(num_atoms, box, atoms.position);
  }

  Partition::Step step(partition, num_atoms, box, atoms, axis, {rc, 2});
  if (!use_pppm_ && !ewald_reported_) {
    printf(
      "qNEP%d: path=staged P=%d devices=%s axis=%c kspace=ewald split=k\n",
      paramb_.charge_mode,
      partition.num_partitions(),
      partition.is_emulated() ? "logical" : "physical",
      "xyz"[axis]);
    ewald_reported_ = true;
  }
  for (int p = step.first_local(); p >= 0; p = step.next_local(p))
    compute_local_descriptors(p, step.local(p), box, num_atoms);

  if (use_pppm_)
    solve_partitioned_pppm(step, axis, num_atoms, box);
  else
    solve_partitioned_ewald(step, num_atoms, box, atoms);
  finish_partitioned_charge(step, num_atoms, box, atoms);

  for (int p = step.first_local(); p >= 0; p = step.next_local(p))
    compute_forces(local_view(p, step.local(p)), box);
  step.collect();
}

void NEP_Charge::update_partitioned_charges(Partition::Step& step, const Box& box)
{
  if (paramb_.charge_mode == 1 || need_bec_)
    step.scatter_centers(nep_data.charge, local_charge_);

  if (need_bec_) {
    for (int p = step.first_local(); p >= 0; p = step.next_local(p))
      compute_bec(local_view(p, step.local(p)), box);
    step.gather_owned(local_bec_, nep_data.bec, GatherMode::Assign, 9);
  }
}

void NEP_Charge::solve_partitioned_pppm(
  Partition::Step& step, int axis, int num_atoms, const Box& box)
{
  const auto& para = pppm_.update_parameters(num_atoms, box);
  const int fields = pppm_.field_count();
  partitioned_pppm_->find_force(step, box, axis, para, fields, local_charge_, local_D_real_);
  step.gather_owned(local_charge_, nep_data.charge);
  pppm_.report_mesh_once(num_atoms, box, nep_data.charge);
  if (last_mesh_size_ != para.K0K1K2) {
    printf(
      "qNEP%d: path=staged P=%d devices=%s axis=%c kspace=pppm fields=%d mesh=%dx%dx%d\n",
      paramb_.charge_mode,
      step.num_partitions(),
      step.is_emulated() ? "logical" : "physical",
      "xyz"[axis],
      fields,
      para.K[0],
      para.K[1],
      para.K[2]);
    last_mesh_size_ = para.K0K1K2;
  }
  update_partitioned_charges(step, box);
  if (paramb_.charge_mode == 1) {
    for (int p = step.first_local(); p >= 0; p = step.next_local(p))
      compute_real_space(local_view(p, step.local(p)), box);
  } else if (paramb_.charge_mode == 3) {
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      const auto part = step.local(p);
      const int owned = part.layout.num_owned();
      find_charge_self_energy<<<(owned - 1) / 64 + 1, 64, 0, part.stream>>>(
        charge_para_,
        owned,
        local_charge_(p).data(),
        part.atoms.potential.data(),
        local_D_real_(p).data());
      GPU_CHECK_KERNEL
    }
  }
  step.gather_owned(local_D_real_, nep_data.D_real);
}

void NEP_Charge::solve_partitioned_ewald(
  Partition::Step& step, int num_atoms, const Box& box, const AtomArrays& atoms)
{
  step.gather_owned(local_charge_, nep_data.charge);
  zero_total_charge<<<1, 1024>>>(num_atoms, nep_data.charge.data());
  GPU_CHECK_KERNEL

  partitioned_ewald_->find_force(
    num_atoms,
    box.cpu_h,
    nep_data.charge,
    atoms.position,
    nep_data.D_real,
    atoms.force,
    atoms.virial,
    atoms.potential);

  update_partitioned_charges(step, box);
  if (paramb_.charge_mode == 1) {
    for (int p = step.first_local(); p >= 0; p = step.next_local(p))
      compute_local_real_space(p, step.local(p), box);
    step.gather_owned(local_D_real_, nep_data.D_real, GatherMode::Add);
  } else if (paramb_.charge_mode == 3) {
    find_charge_self_energy<<<(num_atoms - 1) / 64 + 1, 64>>>(
      charge_para_,
      num_atoms,
      nep_data.charge.data(),
      atoms.potential.data(),
      nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }
}

void NEP_Charge::finish_partitioned_charge(
  Partition::Step& step, int num_atoms, const Box& box, const AtomArrays& atoms)
{
  if (!box.pbc_z) {
    slab_.add_correction(
      num_atoms,
      box,
      atoms.position,
      nep_data.charge,
      atoms.potential,
      atoms.force,
      atoms.virial,
      nep_data.D_real);
  }

  zero_mean_D_real<<<1, 1024>>>(num_atoms, nep_data.D_real.data());
  GPU_CHECK_KERNEL
  step.scatter_centers(nep_data.D_real, local_D_real_);
}

// large box for MD applications
void NEP_Charge::compute_large_box(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int BLOCK_SIZE = 64;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;
  const View view{
    nep_data,
    annmb_,
    {type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom},
    ManyBodyLayout::full(N)};

  neighbor_manager_.update(N, box, position_per_atom);
  compute_descriptors(
    view,
    box,
    N,
    neighbor_manager_.get_candidate_NN().data(),
    neighbor_manager_.get_candidate_NL().data(),
    -1);

  // enforce charge neutrality
  zero_total_charge<<<1, 1024>>>(N, nep_data.charge.data());
  GPU_CHECK_KERNEL

  if (need_bec_)
    compute_bec(view, box);

  if (use_pppm_) {
    pppm_.find_force(
      N,
      box,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  } else {
    ewald_.find_force(
      N,
      box.cpu_h,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  }

  if (paramb_.charge_mode == 1) {
    compute_real_space(view, box);
  } else if (paramb_.charge_mode == 3) {
    find_charge_self_energy<<<grid_size, BLOCK_SIZE>>>(
      charge_para_, N, nep_data.charge.data(), potential_per_atom.data(), nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }

  if (!box.pbc_z) {
    slab_.add_correction(
      N,
      box,
      position_per_atom,
      nep_data.charge,
      potential_per_atom,
      force_per_atom,
      virial_per_atom,
      nep_data.D_real);
  }

  // Chain rule correction: D_real -= mean(D_real)
  zero_mean_D_real<<<1, 1024>>>(N, nep_data.D_real.data());
  GPU_CHECK_KERNEL

  compute_forces(view, box);
}

// small box possibly used for active learning:
void NEP_Charge::compute_small_box(
  const int N,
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
    paramb_, N, box, ebox_, type, position_per_atom, small_box_data, nep_data.neighbor_error);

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

  find_descriptor_small_box<<<grid_size, BLOCK_SIZE>>>(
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
    nep_data.charge.data(),
    nep_data.charge_derivative.data(),
    virial_per_atom.data(),
    nep_data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  // enforce charge neutrality
  zero_total_charge<<<1, 1024>>>(N, nep_data.charge.data());
  GPU_CHECK_KERNEL

  if (need_bec_) {
    // get BEC (the diagonal part)
    find_bec_diagonal<<<grid_size, BLOCK_SIZE>>>(N, nep_data.charge.data(), nep_data.bec.data());
    GPU_CHECK_KERNEL

    // get BEC (radial descriptor part)
    find_bec_radial_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb_,
      annmb_,
      N,
      small_box_data.NN_radial.data(),
      small_box_data.NL_radial.data(),
      type.data(),
      small_box_data.r12.data(),
      small_box_data.r12.data() + size_x12,
      small_box_data.r12.data() + size_x12 * 2,
      nep_data.charge_derivative.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // get BEC (angular descriptor part)
    find_bec_angular_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb_,
      annmb_,
      N,
      small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(),
      type.data(),
      small_box_data.r12.data() + size_x12 * 3,
      small_box_data.r12.data() + size_x12 * 4,
      small_box_data.r12.data() + size_x12 * 5,
      nep_data.charge_derivative.data(),
      nep_data.sum_fxyz.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // scale q to q * sqrt(epsilon_inf)
    scale_bec<<<grid_size, BLOCK_SIZE>>>(N, annmb_.sqrt_epsilon_inf, nep_data.bec.data());
    GPU_CHECK_KERNEL
  }

  if (use_pppm_) {
    pppm_.find_force(
      N,
      box,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  } else {
    ewald_.find_force(
      N,
      box.cpu_h,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  }

  if (paramb_.charge_mode == 1) {
    find_force_charge_real_space_small_box<<<grid_size, BLOCK_SIZE>>>(
      N,
      charge_para_,
      box,
      small_box_data.NN_radial.data(),
      small_box_data.NL_radial.data(),
      nep_data.charge.data(),
      small_box_data.r12.data(),
      small_box_data.r12.data() + size_x12,
      small_box_data.r12.data() + size_x12 * 2,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data(),
      nep_data.D_real.data());
    GPU_CHECK_KERNEL
  } else if (paramb_.charge_mode == 3) {
    find_charge_self_energy<<<grid_size, BLOCK_SIZE>>>(
      charge_para_, N, nep_data.charge.data(), potential_per_atom.data(), nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }

  if (!box.pbc_z) {
    slab_.add_correction(
      N,
      box,
      position_per_atom,
      nep_data.charge,
      potential_per_atom,
      force_per_atom,
      virial_per_atom,
      nep_data.D_real);
  }

  // Chain rule correction: D_real -= mean(D_real)
  zero_mean_D_real<<<1, 1024>>>(N, nep_data.D_real.data());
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
    nep_data.charge_derivative.data(),
    nep_data.D_real.data(),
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
    nep_data.charge_derivative.data(),
    nep_data.D_real.data(),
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

void NEP_Charge::compute(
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
  if (!box.pbc_x || !box.pbc_y) {
    PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
  }
  if (!box.pbc_z) {
    slab_.prepare(N, box, position_per_atom);
  }

  const bool is_small_box = get_nep_expanded_box(N, paramb_.rc_radial, box, ebox_);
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
    compute_small_box(
      N, box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  } else {
    compute_large_box(
      N, box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
  if (has_dftd3_) {
    dftd3_.compute(
      N, box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

GPU_Vector<float>& NEP_Charge::get_charge_reference() { return nep_data.charge; }

GPU_Vector<float>& NEP_Charge::get_bec_reference() { return nep_data.bec; }
