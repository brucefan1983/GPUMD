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
#include "multigpu/multigpu.cuh"
#include "potential_evaluator.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"

std::vector<std::unique_ptr<Potential>> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input,
  Force& force)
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
    potentials.push_back(
      create_nep(model, filename, atom.number_of_atoms, run_input, force.multigpu()));
  }
  return potentials;
}

void Potential_Evaluator::resize(int number_of_atoms, const Force& force)
{
  multigpu_ = force.multigpu();
  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  virial_sums_.resize(count);
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    virial_sums_[p].resize(6);
  }
  if (!multigpu_) {
    thermo_.resize(8);
    const auto n = static_cast<size_t>(number_of_atoms);
    potential_per_atom_.resize(n);
    force_per_atom_.resize(3 * n);
    virial_per_atom_.resize(9 * n);
  }
}

const GPU_Vector<double>&
Potential_Evaluator::prepare_positions(const Force& force, const Box& box, const Atom& atom)
{
  if (multigpu_)
    return atom.position_per_atom;
  if (!wrapped_)
    wrapped_ = &force.apply_pbc(box, atom.position_per_atom, position_per_atom_);
  return *wrapped_;
}

void Potential_Evaluator::compute(
  Force& force,
  const std::vector<std::unique_ptr<Potential>>& potentials,
  int index,
  Box& box,
  const GPU_Vector<double>& positions,
  const Atom& atom,
  const std::vector<Group>& group)
{
  auto& model = index ? *potentials[index - 1] : force.get_potential(0);
  const float temperature = static_cast<float>(force.get_temperature());
  if (multigpu_) {
    output_ = &force.compute_auxiliary_nep(model, box, temperature, output_);
    return;
  }
  auto& charge = model.get_charge_reference();
  auto& bec = model.get_bec_reference();
  const bool preserve = index == 0 && charge.size();
  if (preserve) {
    if (charge_.size() != charge.size())
      charge_.resize_reuse(charge.size());
    if (bec_.size() != bec.size())
      bec_.resize_reuse(bec.size());
    std::swap(charge_, charge);
    std::swap(bec_, bec);
  }
  compute_single_potential(
    model,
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

GPU_Vector<double>& Potential_Evaluator::get_force_per_atom(int p)
{
  return multigpu_ ? output_->force[p] : force_per_atom_;
}

void Potential_Evaluator::find_thermo(
  Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group)
{
  if (multigpu_) {
    multigpu_->find_thermo(
      integrate.get_number_of_atoms_for_temperature(atom.number_of_atoms, group),
      box.get_volume(),
      thermo_,
      output_->virial.data(),
      output_->potential.data(),
      host_thermo_,
      8,
      false);
    return;
  }
  integrate.find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    potential_per_atom_,
    atom.velocity_per_atom,
    virial_per_atom_,
    thermo_);
  thermo_.copy_to_host(host_thermo_, 8);
}

void Potential_Evaluator::copy_force(std::vector<double>& force)
{
  if (multigpu_)
    multigpu_->gather(&Atom::force_per_atom, force, output_->force.data(), &host_force_, true);
  else
    force_per_atom_.copy_to_host(force.data());
}

void Potential_Evaluator::sum_virial(double* total)
{
  for (size_t p = 0; p < virial_sums_.size(); ++p) {
    auto* part = multigpu_ ? &multigpu_->partition(p) : nullptr;
    auto& virial = part ? output_->virial[p] : virial_per_atom_;
    if (!virial.size())
      continue;
    gpu_detail::Device_Guard guard(part ? part->device_id : 0, part != nullptr);
    sum_components(
      virial.size() / 9,
      6,
      virial.data(),
      virial_sums_[p].data(),
      1,
      part ? part->stream.get() : nullptr);
  }
  if (multigpu_)
    multigpu_->reduce_sum(virial_sums_.data(), total, 6);
  else if (virial_per_atom_.size())
    virial_sums_[0].copy_to_host(total);
  else
    std::fill_n(total, 6, 0.0);
}
