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

std::vector<Force::Auxiliary_NEP> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input,
  Force& force)
{
#ifdef GPUMD_WPE_ENABLED
  PRINT_INPUT_ERROR((tokens[0] + " is not supported with WPE.").c_str());
#endif
  const auto primary = read_nep_model_if_present(get_first_potential_filename(run_input), atom);
  if (primary.empty() || primary == "nep_spin") {
    PRINT_INPUT_ERROR(
      (tokens[0] + " requires a NEP energy model as the primary potential.").c_str());
  }

  std::vector<Force::Auxiliary_NEP> potentials;
  for (size_t i = first_model; i < tokens.size(); ++i) {
    const auto filename = prepare_auxiliary_nep_file(tokens[i], atom.type_symbols);
    const auto model = read_nep_model_if_present(filename, atom);
    if (model.empty() || model == "nep_spin") {
      PRINT_INPUT_ERROR((tokens[0] + " requires a NEP energy model: " + tokens[i]).c_str());
    }
    potentials.push_back(
      force.create_auxiliary_nep(model, filename, atom.number_of_atoms, run_input));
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
  const std::vector<Force::Auxiliary_NEP>& potentials,
  int index,
  Box& box,
  const GPU_Vector<double>& positions,
  const Atom& atom,
  const std::vector<Group>& group)
{
  const auto* auxiliary = index ? &potentials[index - 1] : nullptr;
  const float temperature = static_cast<float>(force.get_temperature());
  if (multigpu_) {
    output_ = &force.compute_auxiliary_nep(auxiliary, box, temperature, output_);
    return;
  }
  compute_single_potential(
    auxiliary ? *auxiliary->potential : force.get_potential(0),
    {atom.number_of_atoms,
     box,
     atom.type,
     positions,
     potential_per_atom_,
     force_per_atom_,
     virial_per_atom_,
     group,
     temperature});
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
