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
#include "measure/observer/nep_measurement.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"

class Atom;

class NEP_Response
{
public:
  using ParaMB = NEP_Measurement_Parameters;

  struct ANN {
    int dim = 0;
    int num_neurons1 = 0;
    int num_para = 0;
    const float* w0[NUM_ELEMENTS];
    const float* b0[NUM_ELEMENTS];
    const float* w1[NUM_ELEMENTS];
    const float* b1;
    const float* c_type_pair;
    int pol_offset = 0;
    const float* q_scaler;
  };

  NEP_Response(const char* file_potential, const Atom& atom);
  bool is_dipole() const;
  bool is_polarizability() const;

  const GPU_Vector<double>& compute(Box& box, const GPU_Vector<double>& position);
  void sum(Box& box, const GPU_Vector<double>& position, double* total);

private:
  NEP_Measurement_Data data_;
  NEP_Small_Box_Data small_box_data_;
  GPU_Vector<float> Fp_, sum_fxyz_;
  GPU_Vector<float> f12x_, f12y_, f12z_;
  ParaMB paramb_;
  ANN annmb_;
  NEP_Expanded_Box ebox_;
  GPU_Vector<double> potential_per_atom_;
  GPU_Vector<double> force_per_atom_;
  GPU_Vector<double> virial_per_atom_;
  GPU_Vector<double> sum_;
  int model_type_ = 0;
  int num_atoms_ = 0;

  void update_potential(float* parameters);
  void compute_large_box(Box& box, const GPU_Vector<double>& position);
  void compute_small_box(Box& box, const GPU_Vector<double>& position);
};
