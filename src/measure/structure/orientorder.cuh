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

class OrientOrder : public Action
{

public:
  bool compute_ = false;
  int num_interval_ = 100;

  OrientOrder(const std::vector<std::string>& tokens);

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

  void parse(const std::vector<std::string>& tokens);

private:
  void initialize_buffers(size_t n);
  void compute_order(
    Box& box, Structure_Cells& cells, const GPU_Vector<double>& position, double* values);
  int num_atoms_;
  FILE* fid_;
  std::string mode_ = "cutoff";
  double rc_ = 6.0; // default cutoff for nnn mode.
  int nnn_ = 0;
  bool wl_ = false;
  bool wlhat_ = false;
  int ndegrees_;
  bool average_ = false;
  int lmax_;
  int ncol_;

  std::vector<int> llist_;
  std::vector<double> qnarray_;
  std::vector<double> cglist_;

  GPU_Vector<int> llist_gpu_;
  GPU_Vector<double> qlm_r_gpu_;
  GPU_Vector<double> qlm_i_gpu_;
  GPU_Vector<double> aqlm_r_gpu_;
  GPU_Vector<double> aqlm_i_gpu_;
  GPU_Vector<double> cglist_gpu_;
  GPU_Vector<double> qnarray_gpu_;

  Structure_Cells cells_;
  GPU_Vector<int> NN_;
  GPU_Vector<int> NL_;
  GPU_Vector<double> NLD_; // Neighbor distance
};
