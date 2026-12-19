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
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"

class Partition;
struct PartitionRequirements;
struct LocalPartition;

class Potential
{
public:
  double rc;
  Potential(void);
  virtual ~Potential(void);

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
    GPU_Vector<double>& virial_per_atom);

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
    GPU_Vector<double>& virial_per_atom);

  struct ManyBodyLayout {
    int owned;
    int centers;
    size_t center_stride;
    size_t position_stride;
    size_t result_stride;
    gpuStream_t stream;

    static ManyBodyLayout full(int n)
    {
      const size_t stride = n;
      return {n, n, stride, stride, stride, 0};
    }

    static ManyBodyLayout local(const LocalPartition& part, size_t center_stride);
  };

  void find_properties_many_body(
    const ManyBodyLayout& layout,
    const Box& box,
    const int* NN,
    const int* NL,
    const float* f12x,
    const float* f12y,
    const float* f12z,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
};

class LocalPotential : public Potential
{
public:
  LocalPotential(Partition& partition, int direction);

  void compute(
    int num_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>& group,
    float temperature) final;

protected:
  virtual PartitionRequirements partition_requirements(const Box& box) const = 0;
  virtual void compute_local(
    int p, const LocalPartition& local, const Box& box, int num_atoms, float temperature) = 0;

private:
  Partition& partition_;
  int direction_;
};
