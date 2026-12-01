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

#include "force/potential.cuh"
#include "reaxff_engine.cuh"
#include <cstdio>
#include <memory>
#include <string>

class ReaxFF : public Potential
{
public:
  using Potential::compute;
  ReaxFF(FILE* fid, int num_types, int num_atoms, const std::string& potential_file);
  virtual ~ReaxFF(void);

  virtual void compute(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial) override;

  virtual GPU_Vector<float>& get_charge_reference() override;
  virtual bool is_reaxff() const override { return true; }

private:
  std::unique_ptr<reaxff::ReaxFFEngine<float>> engine_fp32_;
  std::unique_ptr<reaxff::ReaxFFEngine<double>> engine_fp64_;
};
