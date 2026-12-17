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
#include "force/partition/partition.cuh"
#include "force/potential.cuh"
#include "nep_common.cuh"

class RunInput;

class NEP : public Potential
{
public:
  using ParaMB = NEP_Parameters::ParaMB;
  using ANN = NEP_Parameters::ANN;
  using ZBL = NEP_Parameters::ZBL;

  bool is_temperature_dependent() const override { return paramb_.model_type == 3; }

protected:
  NEP(const Partition& partition, const char* file_potential, const RunInput& run_input);
  PartitionRequirements partition_requirements(const Box& box) const;
  void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature);

private:
  ParaMB paramb_;
  ANN annmb_[Partition::max_partitions];
  ZBL zbl_;
  NEP_Data nep_data_[Partition::max_partitions];
  NEP_Small_Box small_box_;
  std::unique_ptr<DFTD3> dftd3_;

  template <bool use_temperature>
  void compute_partition(int p, const LocalPartition& part, const Box& box, float temperature);
  void resize_center_workspace(int p, size_t center);
  void update_potential(float* parameters, ANN& ann);
};
