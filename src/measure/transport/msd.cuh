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
#include "measure/transport/correlation.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
class Group;
class Atom;

class MSD : public Action
{
public:
  int sample_interval_ = 1;
  int num_correlation_steps_ = 100;
  int grouping_method_ = -1;
  int group_id_ = -1;
  bool msd_over_all_groups_ = false;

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

  virtual void write(const char* filename);

  MSD(const std::vector<std::string>& tokens, const std::vector<Group>& groups, Atom& atom);
  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);

private:
  // Called on sampling steps. Check partition errors before publishing a snapshot.
  bool save_due(int step) const
  {
    return save_output_every_ > 0 && due(step, save_output_every_) &&
           step / sample_interval_ >= num_correlation_steps_ - 1;
  }
  bool needs_atom_sync(int step) const override { return save_due(step); }

  CorrelationHistory history_;
  int num_atoms_;
  int num_groups_;
  std::vector<int> num_atoms_per_group_;
  int save_output_every_ = -1;
  double dt_in_natural_units_;
  double dt_in_ps_;
  std::vector<double> msdx_out_, msdy_out_, msdz_out_;
  double cpu_h_[9];
};
