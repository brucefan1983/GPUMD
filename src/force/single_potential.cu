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
#include "force/eam/adp.cuh"
#include "force/eam/eam.cuh"
#include "force/eam/eam_alloy.cuh"
#include "force/fcp/fcp.cuh"
#include "force/ilp/ilp_nep.cuh"
#include "force/ilp/ilp_tersoff.cuh"
#include "force/ilp/ilp_tmd_sw.cuh"
#include "force/lj/lj.cuh"
#include "force/meam/meam.cuh"
#include "force/molecular/input.cuh"
#include "force/molecular/molecular.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/nep_spin/nep_spin.cuh"
#include "force/reaxff/reaxff.cuh"
#include "force/sw/sw.cuh"
#include "force/tersoff/tersoff1988.cuh"
#include "force/tersoff/tersoff1989.cuh"
#include "model/atom.cuh"
#include "single_potential.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_file.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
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
      create_molecular_partitions,
      check_molecular_partitions};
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

static std::unique_ptr<Potential> create_non_nep_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  FILE* file,
  char* name,
  int num_types,
  const Box& box,
  Atom& atom,
  const RunInput& run_input)
{
  const int n = atom.number_of_atoms;
  using Model = Potential_Model;
  switch (model.type) {
    case Model::Tersoff1989:
      return std::make_unique<Tersoff1989>(file, num_types);
    case Model::Tersoff1988:
      return std::make_unique<Tersoff1988>(file, num_types);
    case Model::SW:
      return std::make_unique<SW>(file, num_types);
    case Model::LJ:
      return std::make_unique<LJ>(file, num_types);
    case Model::Eam:
      return std::make_unique<EAM>(file, name, num_types);
    case Model::Meam:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("MEAM expects only the potential descriptor filename.");
      return std::make_unique<MEAM>(tokens[1].c_str(), num_types);
    case Model::Fcp:
      return std::make_unique<FCP>(file, num_types, atom.number_of_atoms, box);
    case Model::Reaxff:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("ReaxFF requires exactly one potential file.\n");
      return std::make_unique<ReaxFF>(file, num_types, atom, tokens[1], run_input);
    case Model::IlpNep:
    case Model::IlpTersoff:
    case Model::IlpSw: {
      if (tokens.size() != 3) {
        if (model.type == Model::IlpNep)
          PRINT_INPUT_ERROR("potential should contain an ILP potential file and a NEP map file.\n");
        if (model.type == Model::IlpTersoff)
          PRINT_INPUT_ERROR(
            "potential should contain ILP potential file and Tersoff potential file.\n");
        PRINT_INPUT_ERROR("potential should contain ILP potential file and SW potential file.\n");
      }
      FILE* secondary = my_fopen(tokens[2].c_str(), "r");
      std::unique_ptr<Potential> potential;
      if (model.type == Model::IlpNep)
        potential = std::make_unique<ILP_NEP>(file, secondary, num_types, n);
      else if (model.type == Model::IlpTersoff)
        potential = std::make_unique<ILP_TERSOFF>(file, secondary, num_types, n);
      else
        potential = std::make_unique<ILP_TMD_SW>(file, secondary, num_types, n);
      fclose(secondary);
      return potential;
    }
    default:
      PRINT_INPUT_ERROR("illegal potential model.\n");
  }
}

void check_nep_parameters(const std::vector<std::string>& tokens)
{
  if (tokens.size() != 2)
    PRINT_INPUT_ERROR(
      "NEP potentials expect only the potential filename. Remove the partition direction.");
}

std::unique_ptr<Potential> create_single_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& run_input)
{
  if (model.is_nep) {
    check_nep_parameters(tokens);
    return create_nep(model, tokens[1], atom.number_of_atoms, run_input);
  }
  if (run_input.contains("dftd3"))
    PRINT_INPUT_ERROR("The dftd3 command requires a supported NEP potential.");
  if (model.create)
    return model.create(tokens, atom.number_of_atoms);
  using Model = Potential_Model;
  switch (model.type) {
    case Model::Alloy:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("EAM/alloy expects only the potential filename.");
      return std::make_unique<EAMAlloy>(tokens[1].c_str());
    case Model::Adp:
      return std::make_unique<ADP>(tokens[1].c_str());
    case Model::Molecular:
      if (tokens.size() != 3)
        PRINT_INPUT_ERROR(
          "The molecular potential requires a force-field file and a topology file.");
      return std::make_unique<Molecular>(
        read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom), atom);
    default:
      break;
  }
  FILE* file = my_fopen(tokens[1].c_str(), "r");
  char name[100];
  int num_types;
  const int count = fscanf(file, "%99s%d", name, &num_types);
  PRINT_SCANF_ERROR(count, 2, "Reading error for potential header.");
  auto potential =
    create_non_nep_potential(model, tokens, file, name, num_types, box, atom, run_input);
  fclose(file);
  return potential;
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
