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
class MultiGPU;
class RunInput;

struct Potential_Model {
  enum Type {
    Unknown,
    Nep,
    Temperature,
    Spin,
    Charge,
    Vdw,
    LJ,
    SW,
    Tersoff1988,
    Tersoff1989,
    Eam,
    Alloy,
    Adp,
    Meam,
    IlpNep,
    IlpTersoff,
    IlpSw,
    Fcp,
    Molecular,
    Reaxff,
    External
  };
  enum Layout { Single, Domain, Layers, AllRows, Collective, Topology };
  enum Replica { Disabled, Slot, Batch };
  using Factory = std::unique_ptr<Potential> (*)(const std::vector<std::string>&, int);

  std::string name;
  bool is_nep = false;
  Type type = Unknown;
  Layout layout = Single;
  Replica replica = Disabled;
  bool second_file = false;
  Factory create = nullptr;

  bool uses_local_domains() const
  {
    return layout == Domain || layout == Layers || layout == AllRows;
  }
  bool needs_atom_ids() const { return layout == Layers || layout == Topology || type == Reaxff; }
  bool needs_all_rows() const { return layout == AllRows || type == Reaxff; }
  bool supports_partitions() const { return layout != Single && type != Fcp; }
  bool is_energy_nep() const { return is_nep && type != Spin && type != Unknown; }
  bool uses_reciprocal_space() const { return type == Charge || type == Vdw; }
};

Potential_Model external_potential(const std::string& name);

Potential_Model read_potential_model(const std::string& filename, const Atom* atom = nullptr);

inline Potential_Model read_potential_model(const std::string& filename, const Atom& atom)
{
  return read_potential_model(filename, &atom);
}

std::unique_ptr<Potential> create_single_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& run_input,
  MultiGPU* devices = nullptr);

std::unique_ptr<Potential> create_nep(
  const Potential_Model& model,
  const std::string& filename,
  const int number_of_atoms,
  const RunInput& run_input,
  MultiGPU* devices = nullptr);

inline __device__ void
clear_atom_properties(int n, int count, double* potential, double* force, double* virial)
{
  potential[n] = 0.0;
  for (int d = 0; d < 3; ++d)
    force[n + d * count] = 0.0;
  for (int d = 0; d < 9; ++d)
    virial[n + static_cast<size_t>(d) * count] = 0.0;
}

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
