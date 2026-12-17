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
Major contributors:
  GPUMD ReaxFF contributors: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once

#include "force/potential.cuh"
#include "reaxff_engine.cuh"
#include <cstdio>
#include <memory>
#include <string>

namespace reaxff
{
template <typename real>
class PartitionReaxFF;
}

class Partition;
class Atom;
class RunInput;

class ReaxFF : public Potential
{
public:
  ReaxFF(
    FILE* fid,
    int num_types,
    const Atom& atom,
    const std::string& potential_file,
    const RunInput& run_input,
    Partition& partition,
    int direction);
  virtual ~ReaxFF(void);

  void compute(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;

  GPU_Vector<float>& get_charge_reference() override;

private:
  std::unique_ptr<reaxff::PartitionReaxFF<float>> split_fp32_;
  std::unique_ptr<reaxff::PartitionReaxFF<double>> split_fp64_;
  std::unique_ptr<reaxff::ReaxFFEngine<float>> engine_fp32_;
  std::unique_ptr<reaxff::ReaxFFEngine<double>> engine_fp64_;
};
