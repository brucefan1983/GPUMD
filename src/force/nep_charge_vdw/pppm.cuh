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
    const Force_Domain& domain,
    const GPU_Vector<float>& charge,
    const GPU_Vector<float>& C6,
    GPU_Vector<float>& D_real,
    GPU_Vector<float>& D_C6);
  struct Para : PPPM::Para {
    bool has_charge;
  };

private:
  Para para_ = {};
  double mesh_spacing_ = 1.0;
  bool need_peratom_virial_ = false;
  GPU_Vector<float> G_charge_;
  GPU_Vector<float> G_vdw_;
  GPU_Vector<float> G_vdw_virial_;
  GPU_Vector<gpufftComplex> mesh_charge_;
  GPU_Vector<gpufftComplex> mesh_vdw_;
  PPPM::Workspace work_;
  void find_force_channel(
    bool is_vdw, const Force_Domain& domain, const GPU_Vector<float>& source, GPU_Vector<float>& D);
};
