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
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <string>
#include <vector>

class Dump_Shock_NEMD : public Action
{
public:
  Dump_Shock_NEMD(const std::vector<std::string>& tokens);
  void parse(const std::vector<std::string>& tokens);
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
  bool dump_ = false;
  int dump_interval_ = -1;
  int direction_ = 0;
  int bins_;
  double slice_vol_ = 1;
  double bin_size_ = 10.0;
  FILE *temp_file_, *pxx_file_, *pyy_file_, *pzz_file_, *density_file_, *com_vx_file_;
  std::vector<GPU_Vector<double>> momentum_, properties_;
  std::vector<double> profile_;
  void reduce_profile(std::vector<GPU_Vector<double>>& profile, bool broadcast);
  void sample_momentum(const Atom& atom, GPU_Vector<double>& momentum, gpuStream_t stream);
  void sample_properties(
    const Atom& atom,
    GPU_Vector<double>& momentum,
    GPU_Vector<double>& properties,
    gpuStream_t stream);
};
