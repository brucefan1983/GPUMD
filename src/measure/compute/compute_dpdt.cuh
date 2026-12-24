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
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_vector.cuh"

class Compute_dpdt : public Action
{
public:
  Compute_dpdt(const std::vector<std::string>& tokens, bool is_nep_charge);

  int sample_interval;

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

  void parse(const std::vector<std::string>& tokens, bool is_nep_charge);

private:
  struct Workspace {
    GPU_Vector<float> per_atom, total;
  };
  std::vector<Workspace> work_;
  GPU_Pinned_Vector<float> partial_;
  void sample(const Atom& atom, const GPU_Vector<float>& bec, Workspace& work, gpuStream_t stream);
  double p_integral_[3];
  double p_integral_dt_;
  double p_integral_time_;
  FILE* fid_;
};
