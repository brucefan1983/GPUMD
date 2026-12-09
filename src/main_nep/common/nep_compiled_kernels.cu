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

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "nep_compiled_kernels.cuh"

bool NEP_Compiled_Kernels::load(NEP_Compile& library, bool spin_structural)
{
  bool valid = true;
  if (spin_structural) {
    valid &= descriptor_radial_.load(library, "spin_structural_radial_descriptor", 128, 8);
    valid &= descriptor_angular_.load(library, "spin_structural_angular_descriptor");
    valid &= force_radial_.load(library, "spin_structural_radial_force", 128, 8);
  } else {
    valid &= descriptor_radial_.load(library, "descriptor_radial_jit");
    valid &= descriptor_angular_.load(library, "descriptor_angular_jit");
    valid &= force_radial_.load(library, "force_radial_jit");
  }
  valid &= force_angular_.load(library, "force_angular_jit");
  return valid;
}

void NEP_Compiled_Kernels::launch_descriptor_radial(
  int N,
  const int* NN_sum,
  const int* NN,
  const int* NL,
  const int* type,
  const float* x12,
  const float* y12,
  const float* z12,
  const float* parameters,
  float* descriptors)
{
  descriptor_radial_(N, NN_sum, NN, NL, type, x12, y12, z12, parameters, descriptors);
}

void NEP_Compiled_Kernels::launch_descriptor_angular(
  int N,
  const int* NN_sum,
  const int* NN,
  const int* NL,
  const int* type,
  const float* x12,
  const float* y12,
  const float* z12,
  const float* parameters,
  float* descriptors,
  float* sum_fxyz)
{
  descriptor_angular_(N, NN_sum, NN, NL, type, x12, y12, z12, parameters, descriptors, sum_fxyz);
}

bool NEP_Compiled_BEC::load(NEP_Compile& library)
{
  bool valid = true;
  valid &= bec_radial_.load(library, "bec_radial_jit");
  valid &= bec_angular_.load(library, "bec_angular_jit");
  return valid;
}

void NEP_Compiled_BEC::launch_bec_radial(
  int N,
  const int* NN_sum,
  const int* NN,
  const int* NL,
  const int* type,
  const float* x12,
  const float* y12,
  const float* z12,
  const float* parameters,
  const float* charge_derivative,
  float* bec)
{
  bec_radial_(N, NN_sum, NN, NL, type, x12, y12, z12, parameters, charge_derivative, bec);
}

void NEP_Compiled_BEC::launch_bec_angular(
  int N,
  const int* NN_sum,
  const int* NN,
  const int* NL,
  const int* type,
  const float* x12,
  const float* y12,
  const float* z12,
  const float* parameters,
  const float* charge_derivative,
  const float* sum_fxyz,
  float* bec)
{
  bec_angular_(
    N, NN_sum, NN, NL, type, x12, y12, z12, parameters, charge_derivative, sum_fxyz, bec);
}
