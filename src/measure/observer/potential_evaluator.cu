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

/*--------------------------------------------------------------------------------------------------
Single-potential evaluation for active learning and observer output.

Major contributors:
  Zheyong Fan: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "force/single_potential.cuh"
#include "integrate/integrate.cuh"
#include "measure/transport/reduction.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "potential_evaluator.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"

std::vector<std::unique_ptr<Potential>> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input)
{
#ifdef GPUMD_WPE_ENABLED
  PRINT_INPUT_ERROR((tokens[0] + " is not supported with WPE.").c_str());
#endif
  const auto primary = read_potential_model(get_first_potential_filename(run_input), atom);
  if (!primary.is_energy_nep()) {
    PRINT_INPUT_ERROR(
      (tokens[0] + " requires a NEP energy model as the primary potential.").c_str());
  }

  std::vector<std::unique_ptr<Potential>> potentials;
  for (size_t i = first_model; i < tokens.size(); ++i) {
    const auto filename = prepare_auxiliary_nep_file(tokens[i], atom.type_symbols);
    const auto model = read_potential_model(filename, atom);
    if (!model.is_energy_nep()) {
      PRINT_INPUT_ERROR((tokens[0] + " requires a NEP energy model: " + tokens[i]).c_str());
    }
    potentials.push_back(create_nep(model, filename, atom.number_of_atoms, run_input));
  }
  return potentials;
}

void Potential_Evaluator::resize(const int number_of_atoms)
{
  const auto N = static_cast<size_t>(number_of_atoms);
  if (potential_per_atom_.size() == N) {
    return;
  }
  potential_per_atom_.resize(N);
  force_per_atom_.resize(3 * N);
  virial_per_atom_.resize(9 * N);
  total_virial_.resize(6);
  thermo_.resize(8);
}

const GPU_Vector<double>&
Potential_Evaluator::prepare_positions(const Force& force, const Box& box, const Atom& atom)
{
  return force.apply_pbc(box, atom.position_per_atom, position_per_atom_);
}

void Potential_Evaluator::compute(
  Potential& potential,
  Box& box,
  const GPU_Vector<double>& positions,
  const Atom& atom,
  const std::vector<Group>& group,
  const float temperature,
  bool primary)
{
  auto& charge = potential.get_charge_reference();
  auto& bec = potential.get_bec_reference();
  const bool preserve = primary && charge.size();
  if (preserve) {
    if (charge_.size() != charge.size())
      charge_.resize_reuse(charge.size());
    if (bec_.size() != bec.size())
      bec_.resize_reuse(bec.size());
    std::swap(charge_, charge);
    std::swap(bec_, bec);
  }
  compute_single_potential(
    potential,
    {atom.number_of_atoms,
     box,
     atom.type,
     positions,
     potential_per_atom_,
     force_per_atom_,
     virial_per_atom_,
     group,
     temperature});
  if (preserve) {
    std::swap(charge_, charge);
    std::swap(bec_, bec);
  }
}

void Potential_Evaluator::find_thermo(
  Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group)
{
  integrate.find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    potential_per_atom_,
    atom.velocity_per_atom,
    virial_per_atom_,
    thermo_);
}

void Potential_Evaluator::sum_virial(double* total)
{
  sum_components(potential_per_atom_.size(), 6, virial_per_atom_.data(), total_virial_.data());
  total_virial_.copy_to_host(total);
}
