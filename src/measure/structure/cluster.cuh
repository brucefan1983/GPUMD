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
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;
class Integrate;

class Cluster : public Action
{
public:
  Cluster(
    const std::vector<std::string>& tokens, const std::vector<Group>& groups, const Atom& atom);

  virtual void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  virtual void end_of_step(
    const int number_of_steps,
    int step,
    const int fixed_group,
    const int move_group,
    const double global_time,
    const double temperature,
    Integrate& integrate,
    Box& box,
    std::vector<Group>& group,
    GPU_Vector<double>& thermo,
    Atom& atom,
    Force& force);

  virtual void post_run(
    Atom& atom,
    Box& box,
    Integrate& integrate,
    const int number_of_steps,
    const double time_step,
    const double temperature);

private:
  static constexpr int MAX_HISTO_BINS = 1024;

  int sampling_interval_ = 100;
  double rc_ = 3.0;
  int min_size_ = 1;
  int histo_bins_ = 0;
  int grouping_method_ = -1;
  int group_id_ = -1;
  bool use_type_filter_ = false;
  int num_global_types_ = 0;
  std::vector<int> h_active_types_;
  FILE* fid_ = nullptr;

  GPU_Vector<int> active_types_gpu_;
  GPU_Vector<int> parent_;
  GPU_Vector<int> cluster_size_;
  GPU_Vector<int> out_ints_;
  GPU_Vector<unsigned long long> out_ulls_;
  GPU_Vector<int> histo_counts_;
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_;
  GPU_Vector<int> cell_count_sum_;
  GPU_Vector<int> cell_contents_;

  void parse(
    const std::vector<std::string>& tokens, const std::vector<Group>& groups, const Atom& atom);
  void find_clusters(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const int* group_label);
};
