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
#include "action.cuh"
#include "measure/transport/correlation.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
class Group;

class DOS : public Action
{
public:
  bool compute_ = false;
  int sample_interval_ = 1;
  int num_correlation_steps_ = 100;
  double omega_max_ = 400.0;
  int grouping_method_ = -1;
  int group_id_ = -1;
  int num_dos_points_ = -1;

  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);

  DOS(const std::vector<std::string>& tokens, const std::vector<Group>& groups);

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
  CorrelationHistory history_;
  int num_atoms_;
  int num_groups_;
  double dt_in_natural_units_;
  double dt_in_ps_;
  const Group* group_;

  GPU_Vector<double> mass_;
  GPU_Vector<double> vx_, vy_, vz_;
  GPU_Vector<double> vacx_, vacy_, vacz_;
  std::vector<double> dosx_;
  std::vector<double> dosy_;
  std::vector<double> dosz_;

  void parse_num_dos_points(const std::vector<std::string>& tokens, int& k);
  void initialize_parameters(const double time_step, const std::vector<Group>& groups, int n);
  void allocate_memory();
  void copy_mass(const GPU_Vector<double>& mass);
  void copy_velocity(const int correlation_step, const GPU_Vector<double>& velocity_per_atom);
  void find_vac(const int correlation_step);
  void
  normalize_vac(std::vector<double>& vacx, std::vector<double>& vacy, std::vector<double>& vacz);
  void output_vac(
    const std::vector<double>& vacx,
    const std::vector<double>& vacy,
    const std::vector<double>& vacz);
  void find_dos(std::vector<double>& vacx, std::vector<double>& vacy, std::vector<double>& vacz);
  void output_dos();
};
