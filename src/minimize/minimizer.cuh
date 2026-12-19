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
#include "utilities/gpu_vector.cuh"
#include <vector>
class Box;
class Group;
class Force;
class Atom;

class Minimizer
{
public:
  Minimizer(
    const int fixed_group,
    const int fixed_grouping_method,
    const int number_of_atoms,
    const int number_of_steps,
    const double force_tolerance)
    : fixed_group_(fixed_group),
      fixed_grouping_method_(fixed_grouping_method),
      number_of_atoms_(number_of_atoms),
      number_of_steps_(number_of_steps),
      force_tolerance_(force_tolerance)
  {
    force_square_max_.resize(1);
    total_potential_.resize(2);

    cpu_force_square_max_.resize(1);
    cpu_total_potential_.resize(2);
  }

  virtual ~Minimizer() = default;

  virtual void compute(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group) = 0;

protected:
  void evaluate(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group);

  double power() const;
  void update_velocity(double dt, double mass, double alpha, double threshold);

  std::vector<double> cpu_position_;
  std::vector<double> cpu_force_;
  std::vector<double> cpu_velocity_;
  std::vector<double> cpu_energy_;

  void calculate_total_potential(
    const GPU_Vector<double>& potential_per_atom, bool include_trial = false);

  void calculate_force_square_max(const GPU_Vector<double>& force_per_atom);

  int fixed_group_ = -1;
  int fixed_grouping_method_ = 0;
  int number_of_steps_ = 1000;
  int number_of_atoms_ = 0;
  double force_tolerance_ = 1.0e-6;

  GPU_Vector<double> position_per_atom_temp_;
  GPU_Vector<double> potential_per_atom_temp_;
  GPU_Vector<double> force_per_atom_temp_;
  GPU_Vector<double> force_square_max_;
  GPU_Vector<double> total_potential_;
  std::vector<double> cpu_force_square_max_;
  std::vector<double> cpu_total_potential_;
};
