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
#include "force/long_range/ewald.cuh"
#include "force/long_range/pppm.cuh"
#include "measure/action.cuh"
#include "utilities/gpu_vector.cuh"

class Compute_es : public Action
{
public:
  Compute_es(const std::vector<std::string>& tokens);

  int sample_interval;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void parse(const std::vector<std::string>& tokens);

private:
  void initialize();
  void find_force(
    const int N,
    Box& box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);
  int num_kpoints_max_ = 1;
  int num_kpoints_ = 1;
  float rc_ = 10.0f;
  float alpha_ = 0.5f;        // 1 / (2 Angstrom)
  float alpha_factor_ = 1.0f; // 1 / (4 * alpha * alpha)
  float two_alpha_over_sqrt_pi_;
  GPU_Vector<float> kx_;
  GPU_Vector<float> ky_;
  GPU_Vector<float> kz_;
  GPU_Vector<float> G_;
  GPU_Vector<float> S_real_;
  GPU_Vector<float> S_imag_;
  void find_k_and_G(const double* box);
};
