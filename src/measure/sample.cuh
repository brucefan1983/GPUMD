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
#include "structure/structure_partition.cuh"
#include <deque>
#include <memory>
#include <vector>

class Sample_Field
{
public:
  void begin()
  {
    source_ = nullptr;
    host_ = nullptr;
  }
  const std::vector<double>&
  get(GPU_Vector<double>& source, std::vector<double>& host, bool enabled = true);
  const std::vector<double>& get(GPU_Vector<double>& source, bool enabled = true)
  {
    return get(source, data_, enabled);
  }

private:
  const double* source_ = nullptr;
  const double* host_ = nullptr;
  std::vector<double> data_;
};

class Measure_Sample
{
public:
  void begin();
  void invalidate_forces();
  void prepare_cells(int n);
  Structure_Cells& cells() { return *cells_; }

  void prepare_virial(MultiGPU* gpu, int components);
  const std::vector<double>& virial(MultiGPU* gpu, GPU_Vector<double>& data, size_t components);
  const std::vector<double>& virial(MultiGPU* gpu, GPU_Vector<double>& data)
  {
    return virial(gpu, data, total_.size());
  }
  Sample_Field position, velocity, force, spin, mforce, spin_velocity, potential, unwrapped,
    atom_virial;

  const std::vector<double>&
  get(MultiGPU& gpu, GPU_Vector<double> Atom::* field, int method = -1, int group = -1);
  const std::vector<float>&
  get(MultiGPU& gpu, GPU_Vector<float> Atom::* field, int method, int group);
  Structure_Partition&
  structure(MultiGPU& gpu, const Atom& atom, const Box& box, double cutoff, int p);

private:
  using Number = GPU_Vector<double> Atom::*;
  using Scalar = GPU_Vector<float> Atom::*;
  struct Field {
    Number number = nullptr;
    Scalar scalar = nullptr;
    int method = -1;
    int group = -1;
    bool valid = false;
    std::vector<double> values;
    std::vector<float> floats;
  };
  Field&
  find(GPU_Vector<double> Atom::* number, GPU_Vector<float> Atom::* scalar, int method, int group);
  std::deque<Field> fields_;
  std::vector<GPU_Vector<double>> packed_double_;
  std::vector<GPU_Vector<float>> packed_float_;
  std::vector<int> group_index_;
  int method_ = -1;
  std::unique_ptr<Structure_Cells> cells_;
  size_t virial_ready_ = 0;
  bool structure_ready_ = false;
  std::vector<double> total_;
  std::vector<GPU_Vector<double>> partial_;
  Structure_Sample structure_;
  std::vector<Structure_Partition> parts_;
};
