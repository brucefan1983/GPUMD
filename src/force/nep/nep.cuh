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
#include "force/dftd3/dftd3.cuh"
#include "force/nep/nep_model.cuh"
#include "force/potential.cuh"
#include <memory>

class MultiGPU;
struct NEP_Batch;
class RunInput;

class NEP : public Potential
{
public:
  NEP(const char* file_potential, const int num_atoms, const RunInput& run_input);
  NEP(const NEP_Model_File& file, const MultiGPU& devices, const RunInput& run_input);
  double partition_cutoff() const override;
  void compute_partitions(const NEP_Batch& batch);
  NEP(const NEP_Model& model, int num_atoms, const RunInput* input = nullptr);
  virtual ~NEP(void);
  void reset_state() override { neighbor_manager_.invalidate(); }
  void compute(const Force_Input& input) override;

  double domain_cutoff() const override { return has_dftd3_ ? 0.0 : rc; }
  bool is_temperature_dependent() const override { return model_.paramb.model_type == 3; }

private:
  void compute_forces(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const Force_Context& context) override;
  NEP(const NEP_Model_File& file, const RunInput& input);
  std::unique_ptr<const NEP_Model> owned_model_;
  const NEP_Model& model_;
  void initialize(int num_atoms);
  NEP_Workspace workspace_;
  DFTD3 dftd3_;
  bool has_dftd3_ = false;
  NeighborManager neighbor_manager_;
  NEP_Neighbor_Report report_;
  int calls_[2] = {};

  struct Partition {
    std::unique_ptr<NEP_Model> model;
    NEP_Workspace workspace;
    std::unique_ptr<DFTD3> dftd3;
  };
  std::vector<Partition> partitions_;

  void initialize_dftd3(const RunInput& run_input);
};
