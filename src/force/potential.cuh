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
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"

class Potential
{
public:
  double rc;
  Potential(void);
  virtual ~Potential(void);
  virtual double partition_cutoff() const { return rc; }

  virtual void compute(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>& group,
    const float temperature) = 0;

  virtual bool is_temperature_dependent() const { return false; }

  virtual GPU_Vector<float>& get_charge_reference()
  {
    static GPU_Vector<float> dummy_charge;
    return dummy_charge;
  }

  virtual GPU_Vector<float>& get_bec_reference()
  {
    static GPU_Vector<float> dummy_bec;
    return dummy_bec;
  }

  template <typename T>
  static void find_properties_many_body(
    const Force_Domain& domain,
    const int* NN,
    const int* NL,
    const T* f12x,
    const T* f12y,
    const T* f12z);

protected:
  void find_properties_many_body(
    const int number_of_atoms,
    Box& box,
    const int* NN,
    const int* NL,
    const double* f12x,
    const double* f12y,
    const double* f12z,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    size_t center_stride = 0,
    size_t position_stride = 0,
    gpuStream_t stream = nullptr);

  void find_properties_many_body(
    const int number_of_atoms,
    Box& box,
    const int* NN,
    const int* NL,
    const float* f12x,
    const float* f12y,
    const float* f12z,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    size_t center_stride = 0,
    size_t position_stride = 0,
    gpuStream_t stream = nullptr);
};
