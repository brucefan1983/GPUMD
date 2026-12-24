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

#include "potential.cuh"
#include <memory>
#include <string>

class Atom;
class RunInput;

struct Potential_Model {
  std::string name;
  bool is_nep;
  bool supports_local_batch() const;
};

Potential_Model read_potential_model(const std::string& filename, const Atom& atom);

std::unique_ptr<Potential> create_single_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& run_input);

std::string read_nep_model_if_present(const std::string& filename, const Atom& atom);

std::unique_ptr<Potential> create_single_gpu_nep(
  const std::string& model,
  const std::string& filename,
  const int number_of_atoms,
  const RunInput& run_input);

std::unique_ptr<Potential> create_external_potential(
  const char* potential_name, const std::vector<std::string>& tokens, int number_of_atoms);

void clear_force_properties(
  const int number_of_atoms,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  gpuStream_t stream = nullptr);

void check_force_array_sizes(
  const int number_of_atoms,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& potential,
  const GPU_Vector<double>& force,
  const GPU_Vector<double>& virial);

void compute_single_potential(Potential& potential, Force_Input input);
