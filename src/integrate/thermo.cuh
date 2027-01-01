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

class Thermo
{
public:
  void compute(
    const int number_of_atoms_for_temperature,
    const double volume,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& potential_per_atom,
    const GPU_Vector<double>& velocity_per_atom,
    const GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& thermo,
    const gpuStream_t stream = nullptr,
    int properties = 8);

  static void compute_batch(
    const int count,
    const int atoms_per_system,
    const int degrees_of_freedom,
    const double volume,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& potential,
    const GPU_Vector<double>& velocity,
    const GPU_Vector<double>& virial,
    GPU_Vector<double>& thermo,
    const gpuStream_t stream);

private:
  GPU_Vector<double> partial_;
  int number_of_sms_ = 0;
};
