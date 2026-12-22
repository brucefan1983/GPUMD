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
#include "model/atom.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/common.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include <memory>
#include <vector>

NEP_Model_File read_nep_measurement(const char* file_potential);

struct NEP_Measurement_Parameters {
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
  void initialize(const NEP_Model_File& model);
};

struct NEP_Measurement_Data {
  GPU_Vector<float> Fp, sum_fxyz, parameters;
  GPU_Vector<int> NN_radial, NL_radial, NN_angular, NL_angular;
  GPU_Vector<int> type;
  GPU_Vector<NEP_Neighbor_Error> neighbor_error;
  NeighborManager neighbor;
  void initialize(const NEP_Model_File& model);
  bool set_types(
    const std::vector<int>& mapped_type,
    const NEP_Measurement_Parameters& params,
    int dim,
    bool distributed);
  void find_neighbors(
    const NEP_Measurement_Parameters& paramb,
    int n,
    Box& box,
    const GPU_Vector<double>& position,
    MultiGPU::Partition* part,
    int centers);
};

template <class Model>
class NEP_Measurement
{
public:
  void initialize(const std::string& filename, const Atom& atom, MultiGPU* gpu)
  {
    const auto model = read_nep_measurement(filename.c_str());
    const auto mapped = atom.map_types(model.elements);
    type_map_.resize(atom.type_symbols.size());
    for (size_t i = 0; i < mapped.size(); ++i) {
      if (mapped[i] < 0)
        PRINT_INPUT_ERROR(Model::type_error());
      type_map_[atom.cpu_type[i]] = mapped[i];
    }
    const int count = gpu ? gpu->number_of_partitions() : 1;
    models_.clear();
    for (int p = 0; p < count; ++p) {
      gpu_detail::Device_Guard guard(gpu ? gpu->device_id(p) : 0, gpu != nullptr);
      models_.emplace_back(new Model(model));
      if (!gpu) {
        models_.back()->set_types(mapped, false);
      }
    }
  }

  Model& operator[](int p) { return *models_[p]; }

  void prepare(int p, MultiGPU::Partition& part)
  {
    std::vector<int> type(part.num_local);
    part.local_type.copy_to_host(type.data(), type.size());
    for (int& t : type)
      t = type_map_[t];
    models_[p]->set_types(type, true);
  }

private:
  std::vector<std::unique_ptr<Model>> models_;
  std::vector<int> type_map_;
};
