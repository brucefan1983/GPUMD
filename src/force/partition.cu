#include "force.cuh"
#include "force/fcp/fcp.cuh"
#include "force/molecular/molecular.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/nep_spin/runtime.cuh"
#include "force/reaxff/reaxff.cuh"
#include "force/single_potential.cuh"
#include "multigpu/local_atoms.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"

std::unique_ptr<Potential> Force::create_nep(
  const std::string& model,
  const std::string& filename,
  int number_of_atoms,
  const RunInput& run_input) const
{
  if (multigpu_ && (model == "nep" || model == "nep_temperature")) {
    gpu_detail::Device_Guard guard(multigpu_->device_id(0));
    return std::make_unique<NEP>(NEP_Model::read(filename.c_str()), *multigpu_, run_input);
  }
  return create_single_gpu_nep(model, filename, multigpu_ ? 1 : number_of_atoms, run_input);
}

NEP::NEP(const NEP_Model_File& file, const MultiGPU& devices, const RunInput& run_input)
  : model_(file, true), partitions_(devices.number_of_partitions())
{
  rc = model_.paramb.rc_radial_max;
  initialize_dftd3(run_input);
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

void NEP::compute_partitions(const NEP_Batch& batch)
{
  for (auto part : local_atoms(&batch.devices)) {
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

Force::Partitioned_NEP::Partitioned_NEP(Potential& potential)
{
  nep = dynamic_cast<NEP*>(&potential);
  if (!nep)
    charge = dynamic_cast<NEP_Charge*>(&potential);
  if (!nep && !charge) {
    vdw = dynamic_cast<NEP_Charge_VDW*>(&potential);
    if (!vdw)
      PRINT_INPUT_ERROR("Unsupported partitioned NEP model.");
  }
}

void Force::Partitioned_NEP::compute(const NEP_Batch& batch) const
{
  if (nep)
    nep->compute_partitions(batch);
  else if (charge)
    charge->compute_partitions(batch);
  else
    vdw->compute_partitions(batch);
}

Force::Auxiliary_NEP Force::create_auxiliary_nep(
  const std::string& model,
  const std::string& filename,
  int number_of_atoms,
  const RunInput& run_input) const
{
  Auxiliary_NEP auxiliary;
  auxiliary.potential = create_nep(model, filename, number_of_atoms, run_input);
  if (multigpu_)
    auxiliary.partition = Partitioned_NEP(*auxiliary.potential);
  return auxiliary;
}

Auxiliary_Force& Force::compute_auxiliary_nep(
  const Auxiliary_NEP* auxiliary, Box& box, float temperature, Auxiliary_Force* previous)
{
  auto& devices = *multigpu_;
  const auto& potential = auxiliary ? *auxiliary->potential : get_potential(0);
  const auto& model = auxiliary ? auxiliary->partition : partitioned_neps_.front();
  const double radius = potential.partition_cutoff();
  const bool exchange = !model.nep;
  const bool reuse = previous && previous->cutoff == potential.rc && previous->radius == radius &&
                     previous->exchange_fields == exchange;
  auto& output = reuse ? *previous : devices.prepare_auxiliary(box, potential.rc, radius, exchange);
  const int count = devices.number_of_partitions();
  output.potential.resize(count);
  output.force.resize(count);
  output.virial.resize(count);
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const int n = devices.local_atom(p).number_of_atoms;
    if (output.potential[p].size() != size_t(n)) {
      output.potential[p].resize_reuse(n);
      output.force[p].resize_reuse(3 * n);
      output.virial[p].resize_reuse(9 * n);
    }
    if (n)
      clear_force_properties(
        n, output.potential[p], output.force[p], output.virial[p], devices.stream(p));
  }
  model.compute({devices, box, temperature, false, &output});
  devices.synchronize();
  return output;
}

void Force::initialize_partitions(const Box& box)
{
  if (!multigpu_ || multigpu_->initialized())
    return;
  if (potentials_.empty())
    PRINT_INPUT_ERROR("A potential must be specified before the first run.");
  double rc = 0.0;
  for (const auto& potential : potentials_) {
    rc = std::max(rc, potential->partition_cutoff());
    if (uses_nep_neighbors()) {
      partitioned_neps_.emplace_back(*potential);
      neighbor_cutoff_ = std::max(neighbor_cutoff_, potential->rc);
    }
  }
  if (!uses_nep_neighbors() && !fcp_)
    neighbor_cutoff_ = rc;
  multigpu_->initialize(box, rc);
}

void Force::compute_on_partition_streams(Box& box, bool stream_verlet)
{
  auto& multigpu = *multigpu_;
  multigpu.check_box(box);
  if (!fcp_) {
    for (auto local : local_atoms(multigpu_)) {
      auto& atom = local.atom;
      if (atom.number_of_atoms)
        apply_pbc(
          box,
          atom.position_per_atom,
          atom.position_per_atom,
          atom.position_image.data(),
          local.stream);
    }
  }
  const bool use_neighbors = !molecular_ || molecular_->use_neighbor_list(box);
  const bool rebuilt = multigpu.update_partitions(
    box, use_neighbors ? neighbor_cutoff_ : 0.0, has_non_nep_, all_local_rows_);
  for (int p = 0; p < multigpu.number_of_partitions(); ++p) {
    auto& part = multigpu.partition(p);
    auto& atom = part.atom;
    gpu_detail::Device_Guard guard(part.device_id);
    if (atom.number_of_atoms && !spin_runtime_)
      clear_force_properties(
        atom.number_of_atoms,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        part.stream.get());
    if (!rebuilt && part.num_local > atom.number_of_atoms)
      part.stream.wait_on_current_device(part.ghost_ready);
    if (atom.number_of_atoms && !domain_potentials_.empty()) {
      auto& model = *(p ? domain_potentials_[p - 1] : potentials_.front());
      if (use_labels_ && rebuilt)
        part.update_labels(multigpu.groups());
      const int rows = all_local_rows_ ? part.num_local : part.num_centers;
      part.neighbor_manager.check_cutoff(model.domain_cutoff());
      model.compute_domain(
        part.force_domain(box),
        candidate_list(part.neighbor_manager, rows),
        {part.local_group, static_cast<float>(temperature_), part.local_id.data(), rebuilt});
    }
  }
  if (spin_runtime_) {
    spin_runtime_->compute_partitions(*potentials_.front(), multigpu, box);
  } else if (!partitioned_neps_.empty()) {
    for (size_t i = 0; i < partitioned_neps_.size(); ++i)
      partitioned_neps_[i].compute({multigpu, box, static_cast<float>(temperature_), i == 0});
  } else if (domain_potentials_.empty()) {
    if (reaxff_ || rebuilt)
      multigpu.synchronize();
    if (fcp_)
      fcp_->compute_partitions(multigpu, box, rebuilt);
    else if (molecular_)
      molecular_->compute_partitions(multigpu, box, rebuilt, use_neighbors);
    else if (reaxff_)
      reaxff_->compute_partitions(multigpu, box, rebuilt);
    else
      PRINT_INPUT_ERROR("Unsupported partitioned potential.");
  }
  if (potential_mode_ == PotentialMode::Average) {
    for (auto local : local_atoms(multigpu_)) {
      auto& atom = local.atom;
      if (atom.number_of_atoms)
        average_properties(
          atom.number_of_atoms,
          atom.potential_per_atom,
          atom.force_per_atom,
          atom.virial_per_atom,
          local.stream);
    }
  }
  if (stream_verlet && !rebuilt && (is_short_range_nep_ || !domain_potentials_.empty()))
    multigpu.wait_for_ghost_reads();
  else
    multigpu.synchronize();
}
