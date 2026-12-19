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
#include "force/pppm.cuh"

class PPPM_VDW
{
public:
  PPPM_VDW();
  ~PPPM_VDW();
  void initialize(
    const float alpha_input,
    const bool has_charge_input,
    const bool need_peratom_virial_input,
    const double mesh_spacing_input);
  // C6 stores the positive amplitude sqrt(C6), as in NEP_Charge_VDW.
  // Empty charge and D_real vectors are allowed when has_charge is false.
  // Energy, force and virial are added; active D_real and D_C6 outputs are overwritten.
  // Dispersion self corrections are included; charge self corrections remain in the caller.
  void find_force(
    const int N,
    const Box& box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<float>& C6,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D_real,
    GPU_Vector<float>& D_C6,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);
  struct Para : PPPM::Para {
    bool has_charge;
  };
  const PPPM::Para& update_parameters(int N, const Box& box);
  int field_count() const { return need_peratom_virial_ ? 10 : 4; }
  void report_mesh_once(int N, const Box& box, const GPU_Vector<float>& charge);

private:
  Para para_ = {};
  double mesh_spacing_ = 1.0;
  double kernel_box_[9] = {};
  bool kernels_initialized_ = false;
  GPU_Vector<float> kx_;
  GPU_Vector<float> ky_;
  GPU_Vector<float> kz_;
  GPU_Vector<float> G_charge_;
  GPU_Vector<float> G_vdw_;
  GPU_Vector<float> G_vdw_virial_;
  GPU_Vector<gpufftComplex> mesh_charge_;
  GPU_Vector<gpufftComplex> mesh_vdw_;
  // The two channels share the FFT plans and the following work arrays.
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
  void find_force_channel(
    const bool is_vdw,
    const int N,
    const Box& box,
    const GPU_Vector<float>& source,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);

  bool need_peratom_virial_ = false;
  GPU_Vector<gpufftComplex> mesh_virial_;
  gpufftHandle plan_virial_;
};
