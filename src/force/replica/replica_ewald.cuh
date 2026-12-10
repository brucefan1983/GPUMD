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
#include <vector>

class Replica_Ewald
{
public:
  Replica_Ewald();
  ~Replica_Ewald();
  void initialize(const float alpha_input);
  void find_force(
    const int N,
    const double* box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D_real,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);
  // Stream of all device work; the default stream unless set.
  void set_stream(gpuStream_t stream) { stream_ = stream; }

private:
  gpuStream_t stream_ = nullptr;
  int num_kpoints_max_ = 1;
  int num_kpoints_ = 1;
  float alpha_ = 0.5f;        // 1 / (2 Angstrom)
  float alpha_factor_ = 1.0f; // 1 / (4 * alpha * alpha)
  GPU_Vector<float> kx_;
  GPU_Vector<float> ky_;
  GPU_Vector<float> kz_;
  GPU_Vector<float> G_;
  GPU_Vector<float> S_real_;
  GPU_Vector<float> S_imag_;
  // Host copies of the k-vectors, kept until their upload to the device has completed.
  std::vector<float> cpu_kx_;
  std::vector<float> cpu_ky_;
  std::vector<float> cpu_kz_;
  std::vector<float> cpu_G_;
  void find_k_and_G(const double* box);
};
