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
#include <memory>

class Box;
class MultiGPU;
struct Reciprocal_Atoms;

class Ewald
{
public:
  enum class Channel { Charge, Dispersion };
  explicit Ewald(Channel channel = Channel::Charge);
  ~Ewald();
  void initialize(const float alpha_input);
  void compute(MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms);
  void find_force(
    const int N,
    const double* box,
    const GPU_Vector<float>& source,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& derivative,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);

private:
  const Channel channel_;
  int num_kpoints_ = 0;
  double kpoint_box_[9] = {};
  float alpha_ = 0.5f;        // 1 / (2 Angstrom)
  float alpha_factor_ = 1.0f; // 1 / (4 * alpha * alpha)
  struct Workspace;
  std::unique_ptr<Workspace[]> work_;
  int partitions_ = 0;
  void find_k_and_G(const double* box, MultiGPU* devices);
  void reduce_structure_factor(MultiGPU& devices);
};
