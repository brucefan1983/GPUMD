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
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"
#ifdef USE_HIP
#include <hipfft/hipfft.h>
#else
#include <cufft.h>
#endif

class PPPM
{
public:
  PPPM();
  ~PPPM();
  void initialize(
    const float alpha_input, const bool need_peratom_virial_input, const double mesh_spacing_input);
  void find_force(
    const int N,
    const Box& box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D_real,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);
  struct Para {
    int K0K1K2;             // total number of mesh points
    int K0K1;               // K[0] * K[1]
    int K[3];               // number of mesh points in the box vector directions
    int K_half[3];          // K/2
    float alpha;            // The Ewald parameter
    float alpha_factor;     // 1 / (4 * alpha * alpha)
    float two_pi_over_V;    // 4pi/(2V)
    float potential_factor; // K_C_SP / N
    float b[3][3];          // b-vectors in reciprocal space
    float two_pi_over_K[3]; // 2 * pi ./ K

    bool update_mesh(const Box& box, double mesh_spacing);
    void print_mesh(const Box& box, double mesh_spacing, const char* label) const;
    void print_force_error(
      int number_of_charges,
      const Box& box,
      const GPU_Vector<float>& charge,
      const char* label) const;
  };

  const Para& update_parameters(int N, const Box& box);
  int field_count() const { return need_peratom_virial_ ? 10 : 4; }
  void report_mesh_once(int number_of_charges, const Box& box, const GPU_Vector<float>& charge);

private:
  Para para_ = {};
  double mesh_spacing_ = 1.0;
  GPU_Vector<float> kx_;
  GPU_Vector<float> ky_;
  GPU_Vector<float> kz_;
  GPU_Vector<float> G_;
  GPU_Vector<gpufftComplex> mesh_;
  GPU_Vector<gpufftComplex> mesh_G_;
  GPU_Vector<gpufftComplex> mesh_x_;
  GPU_Vector<gpufftComplex> mesh_y_;
  GPU_Vector<gpufftComplex> mesh_z_;
  gpufftHandle plan_;
  bool plan_initialized_ = false;
  bool plan_virial_initialized_ = false;
  void destroy_plans();
  void allocate_memory();
  bool mesh_reported_ = false;

  bool need_peratom_virial_ = false;
  GPU_Vector<gpufftComplex> mesh_virial_;
  gpufftHandle plan_virial_;
};
