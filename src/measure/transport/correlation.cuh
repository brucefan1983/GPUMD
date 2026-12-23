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

#include "multigpu/multigpu.cuh"
#include "utilities/gpu_vector.cuh"
#include <initializer_list>
#include <vector>

struct Correlation_Series {
  int count;
  double *x, *y, *z;
  double *sum_x, *sum_y, *sum_z;

  void store(int step, const GPU_Vector<double>& values, const int* ids) const;
  void find_msd(int steps, int step) const;
  void find_vac(int steps, int step, const double* mass = nullptr) const;
};

class CorrelationHistory
{
public:
  void initialize(
    MultiGPU& devices,
    int steps,
    const std::vector<Group>& groups,
    int method,
    int group,
    const std::vector<double>* mass = nullptr,
    int direction = -1);
  void initialize(MultiGPU& devices, int steps, const std::vector<int>& ids);
  void sample_position(MultiGPU& devices, int sample);
  void sample_velocity(MultiGPU& devices, int sample);

  struct Component {
    GPU_Vector<double>& single;
    std::vector<double>& output;
  };
  void read(std::initializer_list<Component> components);

private:
  struct Block {
    int device;
    int group;
    size_t count;
    GPU_Vector<double> mass;
    GPU_Vector<double> frame[6];
    GPU_Vector<double> sum;

    Correlation_Series series(size_t steps);
    void find_k(int steps, int step);
  };

  MultiGPU::Atom_Samples samples_;
  std::vector<Block> blocks_;
  std::vector<double> partial_;
  int steps_ = 0;
  int direction_ = -1;
  int groups_ = 1;
  void
  add_group(MultiGPU& devices, int group, int n, const int* ids, const std::vector<double>* mass);
};
