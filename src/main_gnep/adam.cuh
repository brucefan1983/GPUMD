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
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_vector.cuh"
#include <curand_kernel.h>
#include <random>
#include <vector>

class Fitness;
class Parameters;
struct Structure;

class Adam
{
public:
  Adam(Parameters&);
  ~Adam();

  void update(float lr, const GPU_Pinned_Vector<float>& gradients);
  void update_device(
    float lr, const double* local_gradient, const double* peer_sum = nullptr, int peers = 0);
  float* get_parameters(); // Refresh the host snapshot.
  const float* device_parameters() const { return gpu_parameters.data(); }
  static bool output_parameters(const std::vector<float>& snapshot);
  void initialize_parameters(
    Parameters& para, const std::vector<Structure>& structures); // Initialize optimizer parameters
#ifdef GNEP_TEST_DIAGNOSTICS
  void copy_moments_to_host(std::vector<float>& first, std::vector<float>& second);
#endif

protected:
  // random number generator
  std::mt19937 rng;

  // ADAM optimizer hyperparameters
  float beta1 = 0.9f;        // first order moment decay rate β₁
  float beta2 = 0.999f;      // second order moment decay rate β₂
  float eps = 1e-8f;         // small constant ε to avoid division by zero
  float weight_decay = 0.0f; // L2 regularization weight

  // training parameters
  int step = 0;            // initial step
  int number_of_variables; // number of variables

  // CPU vectors
  GPU_Vector<curandState> curand_states;
  GPU_Pinned_Vector<float> parameters; // Parameters to be optimized θ
  std::vector<float> m;                // First moment m
  std::vector<float> v;                // Second moment v (adaptive learning rate)
  // GPU vectors
  GPU_Vector<float> gpu_parameters; // Parameters to be optimized θ
  GPU_Vector<float> gpu_m;          // First moment m
  GPU_Vector<float> gpu_v;          // Second moment v
  GPU_Vector<float> gpu_gradient;   // Global gradient before clipping
  GPU_Vector<float> gpu_clipping;   // Moving average of the norm and current scale
};
