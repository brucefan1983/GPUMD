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
#include "force/force.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <string>
#include <vector>

class Atom;
class Box;
class Group;
class Integrate;
class MultiGPU;
struct Auxiliary_Force;
class RunInput;

std::vector<std::unique_ptr<Potential>> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input,
  Force& force);

class Potential_Evaluator
{
public:
  void begin()
  {
    output_ = nullptr;
    wrapped_ = nullptr;
  }
  void resize(int number_of_atoms, const Force& force);
  const GPU_Vector<double>& prepare_positions(const Force& force, const Box& box, const Atom& atom);
  void compute(
    Force& force,
    const std::vector<std::unique_ptr<Potential>>& potentials,
    int index,
    Box& box,
    const GPU_Vector<double>& positions,
    const Atom& atom,
    const std::vector<Group>& group);
  void sum_virial(double* total);
  void copy_force(std::vector<double>& force);
  void find_thermo(
    Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group);

  GPU_Vector<double>& get_force_per_atom(int p);
  const double* get_thermo() const { return host_thermo_; }

private:
  const GPU_Vector<double>* wrapped_ = nullptr;
  std::vector<double> host_force_;
  MultiGPU* multigpu_ = nullptr;
  Auxiliary_Force* output_ = nullptr;
  std::vector<GPU_Vector<double>> virial_sums_;
  GPU_Vector<float> charge_, bec_;
  GPU_Vector<double> position_per_atom_;
  GPU_Vector<double> potential_per_atom_;
  GPU_Vector<double> force_per_atom_;
  GPU_Vector<double> virial_per_atom_;
  GPU_Vector<double> thermo_;
  double host_thermo_[8];
};
