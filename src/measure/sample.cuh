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
#include "utilities/gpu_scan.cuh"
#include <memory>
#include <vector>

class Box;

struct Structure_Cells {
  GPU_Exclusive_Scan scan;
  GPU_Vector<int> counts, offsets, contents;
  static void checked_grid(Box& box, double cutoff, int num_atoms, int bins[3], const char* name);
  void build(
    int n,
    double width,
    const int* bins,
    Box& box,
    const GPU_Vector<double>& position,
    gpuStream_t stream = nullptr);
  void neighbors(
    int n,
    double cutoff,
    Box& box,
    const GPU_Vector<double>& position,
    GPU_Vector<int>& NN,
    GPU_Vector<int>& NL);
};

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
  void prepare_virial(int components);
  const std::vector<double>& virial(GPU_Vector<double>& data, size_t components);
  const std::vector<double>& virial(GPU_Vector<double>& data)
  {
    return virial(data, total_.size());
  }
  Sample_Field position, velocity, force, spin, mforce, spin_velocity, potential, unwrapped,
    atom_virial;

private:
  std::unique_ptr<Structure_Cells> cells_;
  size_t virial_ready_ = 0;
  std::vector<double> total_;
  GPU_Vector<double> partial_;
};
