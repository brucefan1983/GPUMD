#include "force/force.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_spin/nep_spin.cuh"
#include "force/nep_spin/runtime.cuh"
#include "model/local_atoms.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"
#include <climits>
#include <cmath>

void Potential::compute_partitions(const Force_Batch&)
{
  PRINT_INPUT_ERROR("Missing partitioned potential implementation.");
}

void Force::initialize_partitions(const Box& box, double requested)
{
  request_neighbors(requested);
  if (potentials_.empty())
    PRINT_INPUT_ERROR("A potential must be specified before the first run.");
  if (!multigpu_)
    return;
  double cutoff = 0.0;
  for (const auto& potential : potentials_)
    cutoff = std::max(cutoff, potential->rc);
  if (!multigpu_->initialized() && !has_non_nep_ && !spin_runtime_) {
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      auto& part = multigpu_->partition(p);
      gpu_detail::Device_Guard guard(part.device_id);
      part.neighbor_error.resize(1, {});
      part.host_neighbor_error.resize(1);
      part.host_neighbor_error.fill({});
    }
  }
  multigpu_->initialize(box, cutoff);
}

void Force::compute_on_partition_streams(Box& box, bool stream_verlet)
{
  auto& multigpu = *multigpu_;
  multigpu.check_box(box);

  for (auto local_atoms : make_atom_range(multigpu_)) {
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms)
      apply_pbc(
        box,
        atom.position_per_atom,
        atom.position_per_atom,
        atom.position_image.data(),
        local_atoms.stream);
  }
  const bool rebuilt = multigpu.update_partitions(box);
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int p = local_atoms.index;
    auto& part = multigpu.partition(p);
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms) {
      clear_force_properties(
        atom.number_of_atoms,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        local_atoms.stream);
      if (spin_runtime_)
        atom.mforce_per_atom.fill_async(0.0, local_atoms.stream);
    }
    if (!rebuilt && part.num_local > atom.number_of_atoms)
      part.stream.wait_on_current_device(part.ghost_ready);
  }
  if (spin_runtime_) {
    compute_spin_partitions(box);
    multigpu.synchronize();
    return;
  }
  for (size_t i = 0; i < potentials_.size(); ++i) {
    auto& copies = domain_potentials_[i];
    if (copies.empty()) {
      potentials_[i]->compute_partitions({multigpu, box, i == 0, rebuilt});
      continue;
    }
    for (auto local_atoms : make_atom_range(multigpu_)) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      auto& part = multigpu.partition(p);
      auto& model = *(p ? copies[p - 1] : potentials_[i]);
      part.neighbor_manager.check_cutoff(model.domain_cutoff());
      auto domain = part.force_domain(box);
      domain.pending_error = part.neighbor_error.data();
      model.compute_domain(
        domain,
        candidate_list(part.neighbor_manager, part.num_centers),
        {part.group, static_cast<float>(temperature_)});
      if (domain.pending_error && i + 1 == potentials_.size())
        part.neighbor_error.copy_to_host_async(part.host_neighbor_error.data(), local_atoms.stream);
    }
  }
  if (potential_mode_ == PotentialMode::Average) {
    for (auto local_atoms : make_atom_range(multigpu_)) {
      auto& atom = local_atoms.atom;
      if (atom.number_of_atoms)
        average_properties(
          atom.number_of_atoms,
          atom.potential_per_atom,
          atom.force_per_atom,
          atom.virial_per_atom,
          local_atoms.stream);
    }
  }
  if (
    stream_verlet && !rebuilt &&
    (is_short_range_nep_ || (has_non_nep_ && !domain_potentials_.front().empty())))
    multigpu.wait_for_ghost_reads();
  else
    multigpu.synchronize();
}

std::unique_ptr<Potential> Force::create_domain_partitions(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& input)
{
  NEP_Model_File file;
  if (model.is_nep)
    file = NEP_Model::read(tokens[1].c_str());
  std::unique_ptr<Potential> primary;
  for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
    auto& part = multigpu_->partition(p);
    gpu_detail::Device_Guard guard(part.device_id);
    std::unique_ptr<Potential> local;
    if (model.is_nep) {
      if (!p || part.device_id != multigpu_->device_id(0))
        nep_models_.push_back(std::make_unique<NEP_Model>(file, p == 0));
      local = std::make_unique<NEP>(*nep_models_.back(), 1);
      CHECK(gpuStreamSynchronize(nullptr));
    } else {
      local = create_non_nep_potential(model, tokens, box, atom, input, 1);
    }
    if (!local)
      PRINT_INPUT_ERROR("Potential creation failed.");
    const double cutoff = local->domain_cutoff();
    if (!p) {
      if (!(cutoff > 0.0 && local->rc >= cutoff && std::isfinite(local->rc)))
        PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
      primary = std::move(local);
    } else {
      if (cutoff != primary->domain_cutoff() || local->rc != primary->rc)
        PRINT_INPUT_ERROR("Potential cutoffs differ between partitions.");
      domain_potentials_.back().push_back(std::move(local));
    }
  }
  return primary;
}

std::unique_ptr<Potential> Force::create_spin_partitions(const NEP_Spin_Model_File& file)
{
  if (file.enable_zbl && file.zbl_rc_outer > file.rc_angular)
    PRINT_INPUT_ERROR(
      "Multi-GPU NEP-spin requires the ZBL outer cutoff to fit the angular cutoff.");
  auto potential = spin_runtime_->create_potential(file, 0);
  for (int p = 1; p < multigpu_->number_of_partitions(); ++p) {
    gpu_detail::Device_Guard guard(multigpu_->device_id(p));
    domain_potentials_.back().push_back(std::make_unique<NEP_Spin>(file, 0, false));
  }
  return potential;
}

void Force::compute_spin_partitions(Box& box)
{
  auto& primary = static_cast<NEP_Spin&>(*potentials_.front());
  auto& copies = domain_potentials_.front();
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int p = local_atoms.index;
    auto& part = multigpu_->partition(p);
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms) {
      auto& model = p ? static_cast<NEP_Spin&>(*copies[p - 1]) : primary;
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
      model.compute_large_box(
        domain,
        candidate_list(part.neighbor_manager, domain.num_centers),
        part.local_spin.data(),
        atom.mforce_per_atom.data());
    }
    primary.save_force_snapshot(atom, p, local_atoms.stream);
  }
}
