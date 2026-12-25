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
NEP-spin initialization, input validation, and force dispatch.

Major contributors:
  Chengbing Chen: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/single_potential.cuh"
#include "integrate/spin/spin_ensemble.cuh"
#include "multigpu/multigpu.cuh"
#include "nep_spin.cuh"
#include "runtime.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
#include "utilities/run_input.cuh"
#include <climits>
#include <cmath>
#include <fstream>

Spin_Runtime::Spin_Runtime(const RunInput& input)
{
  for (const auto& line : input.lines()) {
    if (!line.tokens.empty()) {
      check_command(line.tokens);
    }
  }
}

void Spin_Runtime::check_command(const std::vector<std::string>& tokens) const
{
  bool unsupported = false;
  for (const char* name :
       {"dump_observer",
        "compute_hac",
        "compute_viscosity",
        "compute_ic",
        "compute_hnemd",
        "compute_hnemdec",
        "compute_shc",
        "compute_gkma",
        "compute_hnema",
        "deform",
        "compute_lsqt",
        "compute_phonon",
        "compute_cohesive",
        "compute_elastic",
        "kspace",
        "dftd3"}) {
    unsupported = unsupported || tokens[0] == name;
  }
  if (tokens[0] == "ensemble") {
    unsupported = tokens.size() < 2 || (tokens[1] != "nve" && tokens[1] != "nvt_nhc" &&
                                        !Spin_Ensemble::supports(tokens[1]));
  }
  if (tokens[0] == "minimize")
    unsupported = tokens.size() < 2 || tokens[1] != "spin_fire";
  if (unsupported) {
    PRINT_INPUT_ERROR(("NEP-spin does not support command " + tokens[0] + ".").c_str());
  }
}

void Spin_Runtime::initialize(Atom& atom) const
{
  if (types_.empty())
    return;
  if (!atom.has_spin)
    PRINT_INPUT_ERROR("NEP-spin requires spin:R:3 in model.xyz.");
  const int n = atom.number_of_atoms;
  for (int i = 0; i < n; ++i) {
    const int type = atom.cpu_type[i];
    for (int d = 0; d < 3; ++d) {
      double& velocity = atom.cpu_spin_velocity_per_atom[i + n * d];
      if (!types_[type])
        velocity = 0.0;
      else if (atom.spin_velocity_initialized && !std::isfinite(velocity))
        PRINT_INPUT_ERROR("Active spin velocity components must be finite.");
      double& spin = atom.cpu_spin_per_atom[i + n * d];
      if (!types_[type])
        spin = 0.0;
      else if (!std::isfinite(spin))
        PRINT_INPUT_ERROR("Active spin components must be finite.");
    }
  }
  if (domains_.empty()) {
    atom.spin_per_atom.copy_from_host(atom.cpu_spin_per_atom.data());
    atom.spin_velocity_per_atom.copy_from_host(atom.cpu_spin_velocity_per_atom.data());
  }
}

std::unique_ptr<Potential>
Spin_Runtime::create_potential(const std::string& filename, int atoms, MultiGPU* devices)
{
  std::ifstream input(filename);
  NEP_Spin_Model_File file;
  std::string error;
  if (!file.read(input, error))
    PRINT_INPUT_ERROR(error.c_str());
  if (devices && file.enable_zbl && file.zbl_rc_outer > file.rc_angular)
    PRINT_INPUT_ERROR(
      "Multi-GPU NEP-spin requires the ZBL outer cutoff to fit the angular cutoff.");
  auto potential = std::make_unique<NEP_Spin>(file, devices ? 0 : atoms, true);
  if (devices) {
    domains_.resize(devices->number_of_partitions());
    for (int p = 1; p < devices->number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(devices->device_id(p));
      domains_[p] = std::make_unique<NEP_Spin>(file, 0, false);
    }
  } else {
    neighbors_.initialize_auto(potential->rc, atoms);
  }
  types_ = potential->spin_types();
  return potential;
}

void Spin_Runtime::compute(Potential& potential, Box& box, Atom& atom, gpuStream_t stream)
{
  auto* model = dynamic_cast<NEP_Spin*>(&potential);
  if (!model)
    PRINT_INPUT_ERROR("Spin runtime requires a NEP_Spin potential.");
  const int n = atom.number_of_atoms;
  if (
    n <= 0 || n > INT_MAX / 9 || neighbors_.get_candidate_stride() != static_cast<size_t>(n) ||
    atom.type.size() != static_cast<size_t>(n) ||
    atom.position_per_atom.size() != static_cast<size_t>(3 * n) ||
    atom.spin_per_atom.size() != static_cast<size_t>(3 * n))
    PRINT_INPUT_ERROR("NEP_Spin input sizes do not match the initialized atom count.");
  const auto domain = make_force_domain(
    n,
    n,
    n,
    box,
    atom.type,
    atom.position_per_atom,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom,
    stream);
  if (box.is_small_box(model->rc + NEIGHBOR_SKIN)) {
    neighbors_.invalidate();
    model->compute_small_box(domain, atom.spin_per_atom.data(), atom.mforce_per_atom.data());
  } else {
    neighbors_.update(n, box, atom.position_per_atom, stream);
    model->compute_large_box(
      domain,
      candidate_list(neighbors_, n),
      atom.spin_per_atom.data(),
      atom.mforce_per_atom.data());
  }
  model->save_force_snapshot(atom, 0, stream);
}

void Spin_Potential::save_force_snapshot(Atom& atom, int p, gpuStream_t stream)
{
  if (!snapshots_)
    return;
  auto& snapshot = (*snapshots_)[p];
  const size_t n = atom.number_of_atoms;
  if (snapshot.size() != 16 * n)
    snapshot.resize_reuse(16 * n);
  if (n) {
    atom.force_per_atom.copy_to_device_async(snapshot.data(), stream);
    atom.mforce_per_atom.copy_to_device_async(snapshot.data() + 3 * n, stream);
    atom.potential_per_atom.copy_to_device_async(snapshot.data() + 6 * n, stream);
    atom.virial_per_atom.copy_to_device_async(snapshot.data() + 7 * n, stream);
  }
  if (static_cast<size_t>(p) + 1 == snapshots_->size())
    snapshots_ = nullptr;
}

void Spin_Runtime::compute_partitions(Potential& potential, MultiGPU& devices, Box& box)
{
  auto& primary = static_cast<NEP_Spin&>(potential);
  for (int p = 0; p < devices.number_of_partitions(); ++p) {
    auto& part = devices.partition(p);
    gpu_detail::Device_Guard guard(part.device_id);
    auto& atom = part.atom;
    if (atom.number_of_atoms) {
      auto& model = p ? static_cast<NEP_Spin&>(*domains_[p]) : primary;
      const auto domain = part.force_domain(box);
      const size_t local = part.local_type.size();
      const size_t owned = atom.number_of_atoms;
      if (local > INT_MAX / 3 || owned > INT_MAX / 9)
        PRINT_INPUT_ERROR("Too many local and ghost atoms.");
      if (
        part.num_local != static_cast<int>(local) || domain.num_owned > domain.num_centers ||
        domain.num_centers > domain.num_local || part.local_position.size() != 3 * local ||
        part.local_spin.size() != 3 * local || atom.potential_per_atom.size() != owned ||
        atom.force_per_atom.size() != 3 * owned || atom.virial_per_atom.size() != 9 * owned ||
        atom.mforce_per_atom.size() != 3 * owned)
        PRINT_INPUT_ERROR("NEP_Spin input sizes do not match the initialized atom count.");
      clear_force_properties(
        domain.num_owned,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        domain.stream);
      atom.mforce_per_atom.fill_async(0.0, domain.stream);
      model.compute_large_box(
        domain,
        candidate_list(part.neighbor_manager, domain.num_centers),
        part.local_spin.data(),
        atom.mforce_per_atom.data());
    }
    primary.save_force_snapshot(atom, p, part.stream.get());
  }
}
