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

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/nep_spin/nep_spin.cuh"
#include "model/atom.cuh"
#include "single_potential.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_file.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <fstream>

static Force_Model nep_model(const std::string& name)
{
  using Model = Potential_Model;
  if (name == "nep")
    return {{name, true, Model::Nep, Model::Domain, Model::Batch}, create_nep_partitions};
  if (name == "nep_temperature")
    return {{name, true, Model::Temperature, Model::Domain}, create_nep_partitions};
  if (name == "nep_spin")
    return {{name, true, Model::Spin, Model::Domain}, create_spin_partitions};
  if (name == "qnep1" || name == "qnep2" || name == "qnep3")
    return {{name, true, Model::Charge, Model::Collective, Model::Slot}, create_charge_partitions};
  if (name == "nep_vdw" || name == "qnep3_vdw")
    return {{name, true, Model::Vdw, Model::Collective, Model::Slot}, create_vdw_partitions};
  return {{name, true, Model::Unknown}};
}

static Force_Model non_nep_model(const std::string& name)
{
  using Model = Potential_Model;
  if (name == "lj")
    return {{name, false, Model::LJ, Model::Domain, Model::Batch}};
  if (name == "sw")
    return {{name, false, Model::SW, Model::Domain, Model::Batch}};
  if (name == "tersoff_1988")
    return {{name, false, Model::Tersoff1988, Model::Domain, Model::Batch}};
  if (name == "tersoff_1989")
    return {{name, false, Model::Tersoff1989, Model::Domain, Model::Batch}};
  if (name == "eam_zhou_2004" || name == "eam_dai_2006")
    return {{name, false, Model::Eam, Model::Domain, Model::Batch}};
  if (name == "eam/alloy")
    return {{name, false, Model::Alloy, Model::Domain, Model::Batch}};
  if (name == "adp")
    return {{name, false, Model::Adp, Model::Domain, Model::Batch}};
  if (name == "meam")
    return {{name, false, Model::Meam, Model::AllRows, Model::Slot}};
  if (name == "nep_ilp")
    return {{name, false, Model::IlpNep, Model::Layers, Model::Slot, true}};
  if (name == "tersoff_ilp")
    return {{name, false, Model::IlpTersoff, Model::Layers, Model::Slot, true}};
  if (name == "sw_ilp")
    return {{name, false, Model::IlpSw, Model::Layers, Model::Slot, true}};
  if (name == "fcp")
    return {{name, false, Model::Fcp, Model::Collective, Model::Slot}};
  if (name == "reaxff")
    return {{name, false, Model::Reaxff, Model::Collective, Model::Slot}};
  if (name == "molecular")
    return {
      {name, false, Model::Molecular, Model::Topology, Model::Slot, true},
      create_molecular_partitions};
  return {external_potential(name)};
}

static Force_Model
read_force_model(const std::string& filename, const std::string& header, float* radial_cutoff)
{
  if (!NEP_File::is_nep_header(header)) {
    if (radial_cutoff)
      *radial_cutoff = 0.0f;
    return non_nep_model(header);
  }
  std::ifstream input(filename);
  std::string model;
  std::string error;
  if (!NEP_File::read_model_name(input, model, error, radial_cutoff)) {
    PRINT_INPUT_ERROR(error.c_str());
  }
  return nep_model(model);
}

Force_Model read_force_model(const std::string& filename, const Atom& atom, float* radial_cutoff)
{
  const auto header = get_potential_header(filename);
  if (!std::equal(
        header.begin() + 2, header.end(), atom.type_symbols.begin(), atom.type_symbols.end())) {
    PRINT_INPUT_ERROR(("The atomic species and/or the order of the species are not consistent "
                       "between the multiple potentials: " +
                       filename)
                        .c_str());
  }
  return read_force_model(filename, header.front(), radial_cutoff);
}

Potential_Model
read_potential_model(const std::string& filename, const Atom& atom, float* radial_cutoff)
{
  return read_force_model(filename, atom, radial_cutoff).model;
}

Potential_Model
read_potential_model(const std::string& filename, const std::string& header, float* radial_cutoff)
{
  return read_force_model(filename, header, radial_cutoff).model;
}

std::unique_ptr<Potential> create_nep(
  const Potential_Model& model,
  const std::string& filename,
  const int number_of_atoms,
  const RunInput& run_input)
{
  if (model.type == Potential_Model::Nep || model.type == Potential_Model::Temperature) {
    return std::make_unique<NEP>(filename.c_str(), number_of_atoms, run_input);
  }
  if (model.type == Potential_Model::Spin)
    return std::make_unique<NEP_Spin>(filename.c_str(), number_of_atoms, run_input);
  if (model.type == Potential_Model::Charge) {
    return std::make_unique<NEP_Charge>(filename.c_str(), number_of_atoms, run_input);
  }
  if (model.type == Potential_Model::Vdw) {
    return std::make_unique<NEP_Charge_VDW>(filename.c_str(), number_of_atoms, run_input);
  }
  PRINT_INPUT_ERROR("illegal potential model.\n");
}

static __global__ void
initialize_properties(int count, double* potential, double* force, double* virial)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < count)
    clear_atom_properties(n, count, potential, force, virial);
}

void clear_force_properties(
  const int number_of_atoms,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  gpuStream_t stream)
{
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128, 0, stream>>>(
    number_of_atoms, potential_per_atom.data(), force_per_atom.data(), virial_per_atom.data());
  GPU_CHECK_KERNEL
}

void check_force_array_sizes(
  const int number_of_atoms,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& potential,
  const GPU_Vector<double>& force,
  const GPU_Vector<double>& virial)
{
  const auto N = static_cast<size_t>(number_of_atoms);
  if (
    number_of_atoms <= 0 || type.size() != N || position.size() != 3 * N || potential.size() != N ||
    force.size() != 3 * N || virial.size() != 9 * N) {
    PRINT_INPUT_ERROR("Force input and output arrays must match the current atom count.");
  }
}

void compute_single_potential(Potential& potential, Force_Input input)
{
  check_force_array_sizes(
    input.number_of_atoms, input.type, input.position, input.potential, input.force, input.virial);
  clear_force_properties(
    input.number_of_atoms, input.potential, input.force, input.virial, input.stream);
  if (!potential.is_temperature_dependent())
    input.temperature = 0.0f;
  potential.compute(input);
}
