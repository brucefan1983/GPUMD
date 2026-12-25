#include "force.cuh"
#include "force/nep_spin/runtime.cuh"
#include "force/single_potential.cuh"
#include "model/local_atoms.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"

void Potential::compute_partitions(const Force_Batch&)
{
  PRINT_INPUT_ERROR("Missing partitioned potential implementation.");
}

void MultiGPU::Partition::update_labels(const std::vector<Group>& global)
{
  const int owned = atom.number_of_atoms;
  std::vector<int> ghosts(num_local - owned);
  if (!ghosts.empty()) {
    stream.synchronize();
    local_id.copy_to_host(ghosts.data(), ghosts.size(), owned);
  }
  local_group.resize(global.size());
  for (size_t m = 0; m < global.size(); ++m) {
    auto& g = local_group[m];
    g.number = global[m].number;
    g.cpu_label.reserve(num_local);
    g.cpu_label = group[m].cpu_label;
    for (int id : ghosts)
      g.cpu_label.push_back(global[m].cpu_label[id]);
    g.label.resize_reuse(num_local);
    g.label.copy_from_host_async(g.cpu_label.data(), stream.get());
  }
}

void Force::initialize_partitions(const Box& box, double requested)
{
  request_neighbors(requested);
  if (potentials_.empty())
    PRINT_INPUT_ERROR("A potential must be specified before the first run.");
  if (!multigpu_)
    return;
  neighbor_cutoff_ = requested;
  double halo_cutoff = 0.5 * requested;
  for (const auto& potential : potentials_) {
    const double cutoff = potential->partition_cutoff();
    halo_cutoff = std::max(halo_cutoff, cutoff);
    neighbor_cutoff_ = std::max(neighbor_cutoff_, uses_nep_neighbors() ? potential->rc : cutoff);
  }
  multigpu_->initialize(box, halo_cutoff);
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
  const bool use_neighbors = potentials_.front()->use_neighbor_list(box);
  const bool layers = layout_ == Potential_Model::Layers;
  const bool all_rows = layout_ == Potential_Model::AllRows;
  const bool rebuilt = multigpu.update_partitions(
    box,
    use_neighbors ? neighbor_cutoff_ : request_.cutoff,
    layers || layout_ == Potential_Model::Topology,
    all_rows);
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int p = local_atoms.index;
    auto& part = multigpu.partition(p);
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms && !spin_runtime_)
      clear_force_properties(
        atom.number_of_atoms,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        local_atoms.stream);
    if (!rebuilt && part.num_local > atom.number_of_atoms)
      part.stream.wait_on_current_device(part.ghost_ready);
  }
  if (spin_runtime_) {
    spin_runtime_->compute_partitions(*potentials_.front(), multigpu, box);
  } else {
    if (rebuilt && layout_ == Potential_Model::Topology)
      multigpu.synchronize();
    for (size_t i = 0; i < potentials_.size(); ++i) {
      auto& copies = domain_potentials_[i];
      if (copies.empty()) {
        potentials_[i]->compute_partitions(
          {multigpu, box, static_cast<float>(temperature_), i == 0, rebuilt, use_neighbors});
        continue;
      }
      for (auto local_atoms : make_atom_range(multigpu_)) {
        if (!local_atoms.atom.number_of_atoms)
          continue;
        const int p = local_atoms.index;
        auto& part = multigpu.partition(p);
        auto& model = *(p ? copies[p - 1] : potentials_[i]);
        if (layers && rebuilt)
          part.update_labels(multigpu.groups());
        const int rows = all_rows ? part.num_local : part.num_centers;
        part.neighbor_manager.check_cutoff(model.domain_cutoff());
        auto domain = part.force_domain(box);
        domain.pending_error = part.neighbor_error.data();
        model.compute_domain(
          domain,
          candidate_list(part.neighbor_manager, rows),
          {part.local_group,
           static_cast<float>(temperature_),
           layers ? part.local_id.data() : nullptr,
           rebuilt});
        if (
          domain.pending_error &&
          (i + 1 == potentials_.size() || domain_potentials_[i + 1].empty()))
          part.neighbor_error.copy_to_host_async(
            part.host_neighbor_error.data(), local_atoms.stream);
      }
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
