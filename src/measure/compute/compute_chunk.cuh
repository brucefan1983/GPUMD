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
#include "measure/action.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class ComputeChunk : public Action
{
public:
  ComputeChunk(const std::vector<std::string>& tokens, Box& box);

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void post_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    Atom& atom,
    Box& box) override;

private:
  enum Quantity { Temperature, NumberDensity, MassDensity, Vx, Vy, Vz, Fx, Fy, Fz };
  std::vector<Quantity> quantities_;
  int sample_interval_;
  int output_interval_;
  int num_samples_ = 0;

  int dim_;
  int axis_[3];
  int nlayers_[3];
  double bins_per_fraction_[3];
  int nchunk_ = 1;
  bool count_fixed_ = false;
  std::vector<double> volume_fraction_;
  std::vector<double> center_fraction_;
  double thickness_sum_[3] = {};

  struct Workspace {
    GPU_Vector<int> chunk, count;
    GPU_Vector<double> values;
  };
  std::vector<Workspace> work_;
  std::vector<int> cpu_count_;
  std::vector<double> cpu_values_;
  std::vector<long long> count_sum_;
  std::vector<double> values_sum_;
  FILE* fid_ = nullptr;

  void sample(
    const Atom& atom, const Box& box, Workspace& work, gpuStream_t stream, Fixed_Components fixed);
  void accumulate(Workspace& work, double volume);
  void output_results();
};
