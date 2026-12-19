#pragma once

#include "force/nep/nep_neighbor.cuh"
#include "model/atom.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include <fstream>
#include <memory>
#include <vector>

template <class Model>
class NEP_Measurement
{
public:
  void initialize(const std::string& filename, const Atom& atom, MultiGPU* gpu)
  {
    std::ifstream input(filename);
    if (!input.is_open()) {
      PRINT_INPUT_ERROR(("Cannot open potential file " + filename + ".").c_str());
    }
    NEP_Model_File model;
    std::string error;
    if (!model.read(input, error) || !model.validate_md(error)) {
      PRINT_INPUT_ERROR(error.c_str());
    }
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

template <typename ParaMB, typename Data>
inline void find_nep_measurement_neighbors(
  const ParaMB& paramb,
  int n,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  NeighborManager& neighbor,
  Data& data,
  GPU_Vector<NEP_Neighbor_Error>& error,
  MultiGPU::Partition* part,
  int centers)
{
  if (!part) {
    find_nep_neighbors_large_box(paramb, n, box, type, position, neighbor, data, error);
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
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    nullptr);
  GPU_CHECK_KERNEL
}
