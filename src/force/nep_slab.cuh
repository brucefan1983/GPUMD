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
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Box;
class RunInput;
class MultiGPU;
struct Reciprocal_Atoms;

class NEP_Slab
{
public:
  void initialize(const RunInput& run_input, double cutoff);
  void prepare(const int N, const Box& box, const GPU_Vector<double>& position);
  void add_correction(
    const int N,
    const Box& box,
    const GPU_Vector<double>& position,
    const GPU_Vector<float>& charge,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    GPU_Vector<float>& D_real);

  void prepare(MultiGPU& devices, const Box& box);
  void add_correction(MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms);

private:
  void check_box(const Box& box) const;
  void check_bounds(const Box& box, const double* bounds) const;
  std::vector<GPU_Vector<double>> partitions_;
  double cutoff_ = 0.0;
  std::string unsupported_command_;
  GPU_Vector<double> partial_;
  GPU_Vector<double> totals_;
};
