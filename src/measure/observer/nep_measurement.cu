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

#include "model/atom.cuh"
#include "nep_measurement.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include <fstream>

NEP_Model_File read_nep_measurement(const char* file_potential)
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
  return model;
}

void NEP_Measurement_Parameters::initialize(const NEP_Model_File& model)
{
  num_types = model.num_types;
  for (int n = 0; n < num_types; ++n) {
    rc_radial[n] = model.rc_radial[n];
    rc_angular[n] = model.rc_angular[n];
    if (rc_radial[n] > rc_radial_max) {
      rc_radial_max = rc_radial[n];
    }
  }
  MN_radial = model.max_radial;
  MN_angular = model.max_angular;

  n_max_radial = model.n_max_radial;
  smooth_cutoff = model.smooth_cutoff;
  n_max_angular = model.n_max_angular;
  basis_size_radial = model.basis_size_radial;
  basis_size_angular = model.basis_size_angular;
  L_max = model.L_max;
  has_q_222 = 2 * model.has_q_222;
  has_q_1111 = model.has_q_1111;
  has_q_112 = model.has_q_112;
  has_q_123 = model.has_q_123;
  has_q_233 = model.has_q_233;
  has_q_134 = model.has_q_134;
  num_L = L_max + model.has_q_222 + model.has_q_1111 + model.has_q_112 + model.has_q_123 +
          model.has_q_233 + model.has_q_134;
  dim_angular = model.layout.dim_angular;

  num_types_sq = num_types * num_types;
  num_c_radial = num_types_sq * (n_max_radial + 1) * (basis_size_radial + 1);
}

void NEP_Measurement_Data::initialize(const NEP_Model_File& model)
{
  const int num_para = model.layout.number_of_variables;
  parameters.resize(num_para + model.layout.dim);
  parameters.copy_from_host(model.parameters.data(), model.parameters.size());
  parameters.copy_from_host(model.q_scaler.data(), model.q_scaler.size(), num_para);
}

bool NEP_Measurement_Data::set_types(
  const std::vector<int>& mapped_type,
  const NEP_Measurement_Parameters& params,
  int dim,
  bool distributed)
{
  if (type.size() == mapped_type.size()) {
    type.copy_from_host(mapped_type.data());
    return false;
  }
  const int n = mapped_type.size();
  type.resize(n);
  type.copy_from_host(mapped_type.data());
  if (!distributed) {
    neighbor_error.resize(1, {});
    neighbor.initialize(params.rc_radial_max, n, params.MN_radial);
  }
  NN_radial.resize(n);
  NL_radial.resize(static_cast<size_t>(n) * params.MN_radial);
  NN_angular.resize(n);
  NL_angular.resize(static_cast<size_t>(n) * params.MN_angular);
  Fp.resize(static_cast<size_t>(n) * dim);
  sum_fxyz.resize(
    static_cast<size_t>(n) * (params.n_max_angular + 1) *
    ((params.L_max + 1) * (params.L_max + 1) - 1));
  return true;
}

void NEP_Measurement_Data::find_neighbors(
  const NEP_Measurement_Parameters& paramb,
  int n,
  Box& box,
  const GPU_Vector<double>& position,
  MultiGPU::Partition* part,
  int centers)
{
  if (!part) {
    find_nep_neighbors_large_box(paramb, n, box, type, position, neighbor, *this, neighbor_error);
    return;
  }
  const auto& candidates = part->neighbor_manager;
  gpu_find_nep_neighbors_large_box<<<(centers - 1) / 64 + 1, 64>>>(
    paramb,
    centers,
    candidates.get_candidate_stride(),
    n,
    box,
    type.data(),
    position.data(),
    position.data() + n,
    position.data() + 2 * static_cast<size_t>(n),
    candidates.get_candidate_NN().data(),
    candidates.get_candidate_NL().data(),
    NN_radial.data(),
    NL_radial.data(),
    NN_angular.data(),
    NL_angular.data(),
    nullptr);
  GPU_CHECK_KERNEL
}
