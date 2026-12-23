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
#include "structure_partition.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Group;
class Atom;

class ADF : public Action
{

public:
  bool compute_ = false;
  bool global_ = true; // global ADF or local triple ADF
  int adf_bins_ = 30;
  int num_interval_ = 100;

  ADF(const std::vector<std::string>& tokens, Box& box, const int number_of_types);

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

  void parse(const std::vector<std::string>& tokens, Box& box, const int number_of_types);

private:
  struct Workspace {
    GPU_Vector<unsigned long long> histogram;
    GPU_Vector<int> itype, jtype, ktype;
    GPU_Vector<double> rc_min_j, rc_max_j, rc_min_k, rc_max_k;
    GPU_Vector<int> NN, NL;
  };

  void initialize_buffers(Workspace& work, size_t n);
  void accumulate(
    Workspace& work,
    Box& box,
    Structure_Cells& cells,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& type,
    int num_centers,
    const int* centers);
  FILE* fid_;
  int num_atoms_;
  int num_triples_ = 0;
  double rc_min_ = 0.0;
  double rc_max_ = 3.0;

  std::vector<unsigned long long> adf_;
  std::vector<double> angle_;
  std::vector<int> itype_cpu_;
  std::vector<int> jtype_cpu_;
  std::vector<int> ktype_cpu_;
  std::vector<double> rc_min_j_cpu_;
  std::vector<double> rc_max_j_cpu_;
  std::vector<double> rc_min_k_cpu_;
  std::vector<double> rc_max_k_cpu_;

  std::vector<Workspace> work_;
  std::vector<unsigned long long> partial_;
  std::vector<double> normalization_;
};
