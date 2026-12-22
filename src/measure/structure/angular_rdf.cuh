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
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

struct Structure_Cells;

class AngularRDF : public Action
{
public:
  bool compute_ = false;

  double r_cut_ = 8.0;

  int rdf_r_bins_ = 100;

  int rdf_theta_bins_ = 100;

  double r_step_;

  double theta_step_; // angular step size

  int num_interval_ = 100; // sampling interval step

  int atom_id1_[6] = {-1, -1, -1, -1, -1, -1};
  int atom_id2_[6] = {-1, -1, -1, -1, -1, -1};

  AngularRDF(const std::vector<std::string>& tokens, Box& box, const int number_of_types);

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
  int num_atoms_;
  int rdf_atom_count_ = 1;
  int rdf_N_;
  int num_repeat_ = 0;

  std::vector<int> atom_id1_typesize_;
  std::vector<int> atom_id2_typesize_;

  std::vector<double> density1_;
  std::vector<double> density2_;

  std::vector<double> rdf_;

  GPU_Vector<double> rdf_g_;

  // Core function to calculate angular-dependent RDF
  void find_angular_rdf(
    int pair,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position_per_atom,
    const Structure_Cells& workspace,
    const int* num_bins,
    double rc_inv_cell_list);
};
