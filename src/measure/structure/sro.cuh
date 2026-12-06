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

class SRO : public Action
{
public:
  SRO(const std::vector<std::string>& tokens, const Atom& atom);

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
  static constexpr int MAX_TYPES = 89;
  static constexpr int MAX_SHELLS = 16;

  struct SRO_Para {
    int num_types = 0;
    int num_shells = 0;
    double rc_max = 0.0;
    double rc_square[MAX_SHELLS];
    int global_to_active[MAX_TYPES];
  };

  int sampling_interval_ = 100;
  FILE* fid_ = nullptr;
  SRO_Para para_;
  std::vector<double> cutoffs_;
  std::vector<std::string> type_symbols_;
  GPU_Vector<double> rc_square_gpu_;
  GPU_Vector<int> global_to_active_gpu_;
  GPU_Vector<int> type_counts_;
  GPU_Vector<unsigned long long> pair_counts_;
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_;
  GPU_Vector<int> cell_count_sum_;
  GPU_Vector<int> cell_contents_;

  void parse(const std::vector<std::string>& tokens, const Atom& atom);
  void find_sro(Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& position);
};
