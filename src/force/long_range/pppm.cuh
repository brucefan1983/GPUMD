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
#include "force/force_domain.cuh"
#ifdef USE_HIP
#include <hipfft/hipfft.h>
#else
#include <cufft.h>
#endif

class PPPM
{
public:
  void initialize(float alpha, bool need_peratom_virial, double mesh_spacing, bool verbose = true);
  void find_force(
    const Force_Domain& domain, const GPU_Vector<float>& charge, GPU_Vector<float>& D_real);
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
      const char* label,
      gpuStream_t stream) const;
    void print_force_error(
      int number_of_charges,
      const Box& box,
      double sum_of_squared_charges,
      const char* label) const;
  };

  struct Workspace {
    GPU_Vector<float> kx, ky, kz;
    GPU_Vector<gpufftComplex> mesh_G, mesh_x, mesh_y, mesh_z, mesh_virial;

    ~Workspace();
    void destroy_plans();
    bool prepare(Para& para, const Force_Domain& domain, double spacing, bool peratom_virial);
    bool box_changed() const { return box_changed_; }
    void forward(const Para& para, const GPU_Vector<float>& G, GPU_Vector<gpufftComplex>& mesh);
    void inverse();

  private:
    gpuStream_t stream_ = nullptr;
    gpufftHandle plan_, plan_virial_;
    bool plan_initialized_ = false;
    bool plan_virial_initialized_ = false;
    double kernel_box_[18] = {};
    bool box_changed_ = false;
  };

private:
  Para para_ = {};
  double mesh_spacing_ = 1.0;
  bool need_peratom_virial_ = false;
  bool verbose_ = true;
  GPU_Vector<float> G_;
  GPU_Vector<gpufftComplex> mesh_;
  Workspace work_;
};
