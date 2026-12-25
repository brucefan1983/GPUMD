#include "force.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_spin/runtime.cuh"
#include "force/single_potential.cuh"
#include "model/local_atoms.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"

void Potential::compute_partitions(const Force_Batch&)
{
  PRINT_INPUT_ERROR("Missing partitioned potential implementation.");
}

NEP::NEP(const NEP_Model_File& file, const MultiGPU& devices, const RunInput& run_input)
  : NEP(file, run_input)
{
  partitions_.resize(devices.number_of_partitions());
  CHECK(gpuStreamSynchronize(nullptr));
  for (int p = 1; p < devices.number_of_partitions(); ++p) {
    const int device = devices.device_id(p);
    gpu_detail::Device_Guard guard(device);
    auto& local = partitions_[p];
    if (device != devices.device_id(0))
      local.model = std::make_unique<NEP_Model>(file, false);
    if (has_dftd3_) {
      local.dftd3 = std::make_unique<DFTD3>();
      local.dftd3->initialize_partition(dftd3_);
    }
    CHECK(gpuStreamSynchronize(nullptr));
  }
}

double NEP::partition_cutoff() const { return has_dftd3_ ? dftd3_.partition_cutoff(rc) : rc; }

void NEP::compute_partitions(const Force_Batch& batch)
{
  for (auto part : make_atom_range(&batch.devices)) {
    if (!part.atom.number_of_atoms)
      continue;
    const int p = part.index;
    auto& local = partitions_[p];
    const auto& model = local.model ? *local.model : model_;
    const auto domain = batch.domain(p);
    model.compute_large_box(domain, batch.candidates(p), local.workspace, batch.temperature);
    if (has_dftd3_) {
      auto& d3 = p ? *local.dftd3 : dftd3_;
      d3.compute_large_box(domain);
    }
  }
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
    if (atom.number_of_atoms && !domain_potentials_.empty()) {
      auto& model = *(p ? domain_potentials_[p - 1] : potentials_.front());
      if (layers && rebuilt)
        part.update_labels(multigpu.groups());
      const int rows = all_rows ? part.num_local : part.num_centers;
      part.neighbor_manager.check_cutoff(model.domain_cutoff());
      model.compute_domain(
        part.force_domain(box),
        candidate_list(part.neighbor_manager, rows),
        {part.local_group,
         static_cast<float>(temperature_),
         layers ? part.local_id.data() : nullptr,
         rebuilt});
    }
  }
  if (spin_runtime_) {
    spin_runtime_->compute_partitions(*potentials_.front(), multigpu, box);
  } else if (domain_potentials_.empty()) {
    if (rebuilt && has_non_nep_)
      multigpu.synchronize();
    for (size_t i = 0; i < potentials_.size(); ++i)
      potentials_[i]->compute_partitions(
        {multigpu, box, static_cast<float>(temperature_), i == 0, rebuilt, use_neighbors});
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
  if (stream_verlet && !rebuilt && (is_short_range_nep_ || !domain_potentials_.empty()))
    multigpu.wait_for_ghost_reads();
  else
    multigpu.synchronize();
}
