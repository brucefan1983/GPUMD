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
#include <memory>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;
class Integrate;
class Potential;
class RunInput;

std::vector<std::unique_ptr<Potential>> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input);

class Potential_Evaluator
{
public:
  void resize(const int number_of_atoms);
  const GPU_Vector<double>& prepare_positions(const Force& force, const Box& box, const Atom& atom);
  void compute(
    Potential& potential,
    Box& box,
    const GPU_Vector<double>& positions,
    const Atom& atom,
    const std::vector<Group>& group,
    const float temperature,
    bool primary);
  void find_thermo(
    Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group);
  void sum_virial(double* total);

  GPU_Vector<double>& get_force_per_atom() { return force_per_atom_; }
  GPU_Vector<double>& get_thermo() { return thermo_; }

private:
  GPU_Vector<float> charge_, bec_;
  GPU_Vector<double> position_per_atom_;
  GPU_Vector<double> potential_per_atom_;
  GPU_Vector<double> force_per_atom_;
  GPU_Vector<double> virial_per_atom_;
  GPU_Vector<double> total_virial_;
  GPU_Vector<double> thermo_;
};
