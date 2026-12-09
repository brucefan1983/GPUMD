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
#include "nep_compile.cuh"

struct NEP_Compiled_Kernels {
  using DescriptorRadialFunction = void (*)(
    int,
    const int*,
    const int*,
    const int*,
    const int*,
    const float*,
    const float*,
    const float*,
    const float*,
    float*);
  using DescriptorAngularFunction = void (*)(
    int,
    const int*,
    const int*,
    const int*,
    const int*,
    const float*,
    const float*,
    const float*,
    const float*,
    float*,
    float*);
  using ForceRadialFunction = void (*)(
    int,
    const int*,
    const int*,
    const int*,
    const int*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    int,
    float*,
    float*,
    float*,
    float*);
  using ForceAngularFunction = void (*)(
    int,
    const int*,
    const int*,
    const int*,
    const int*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    int,
    float*,
    float*,
    float*,
    float*);
  NEP_Compiled_Function<DescriptorRadialFunction> descriptor_radial_;
  NEP_Compiled_Function<DescriptorAngularFunction> descriptor_angular_;
  NEP_Compiled_Function<ForceRadialFunction> force_radial_;
  NEP_Compiled_Function<ForceAngularFunction> force_angular_;
  bool load(NEP_Compile& library, bool spin_structural = false);
  void launch_descriptor_radial(
    int N,
    const int* NN_sum,
    const int* NN,
    const int* NL,
    const int* type,
    const float* x12,
    const float* y12,
    const float* z12,
    const float* parameters,
    float* descriptors);
  void launch_descriptor_angular(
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
    float* sum_fxyz);
};

struct NEP_Compiled_BEC {
  using BecRadialFunction = void (*)(
    int,
    const int*,
    const int*,
    const int*,
    const int*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    float*);
  using BecAngularFunction = void (*)(
    int,
    const int*,
    const int*,
    const int*,
    const int*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    const float*,
    float*);
  NEP_Compiled_Function<BecRadialFunction> bec_radial_;
  NEP_Compiled_Function<BecAngularFunction> bec_angular_;
  bool load(NEP_Compile& library);
  void launch_bec_radial(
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
    float* bec);
  void launch_bec_angular(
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
    float* bec);
};
