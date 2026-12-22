#include "force.cuh"
#include "force/nep/nep.cuh"
#include "force/single_potential.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"
#include <utility>

NEP::NEP(const char* file_potential, const MultiGPU& devices, const RunInput& run_input)
  : instances_(devices.number_of_partitions())
{
  const auto file = NEP_Model::read(file_potential);
  for (int p = 0; p < devices.number_of_partitions(); ++p) {
    const int device = devices.device_id(p);
    gpu_detail::Device_Guard guard(device);
    auto& model = instances_[p].model;
    for (int prior = 0; prior < p; ++prior) {
      if (devices.device_id(prior) == device) {
        model = instances_[prior].model;
        break;
      }
    }
    if (!model)
      model = std::make_shared<NEP_Model>(file, p == 0);
    if (p == 0) {
      rc = model->paramb.rc_radial_max;
      initialize_dftd3(run_input, devices.number_of_partitions());
    } else if (dftd3_) {
      dftd3_[p].initialize_partition(dftd3_[0]);
    }
    CHECK(gpuStreamSynchronize(nullptr));
  }
}

void NEP::compute_partitions(MultiGPU& devices, Box& box, float temperature)
{
  for (int p = 0; p < devices.number_of_partitions(); ++p) {
    auto& part = devices.partition(p);
    auto& atom = part.atom;
    if (!atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    auto& instance = instances_[p];
    const auto domain = part.force_domain(box);
    instance.model->compute_large_box(
      domain,
      candidate_list(part.neighbor_manager, part.num_centers),
      instance.workspace,
      temperature);
    if (dftd3_) {
      dftd3_[p].compute_large_box(
        part.num_local,
        part.num_centers,
        atom.number_of_atoms,
        box,
        part.local_type,
        part.local_position,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        domain.stream);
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

Partition_Evaluation::Partition_Evaluation(
  Force& force, Potential& potential, Box& box, float temperature)
  : devices_(*force.multigpu()), original_(new Atom[devices_.number_of_partitions()])
{
  devices_.prepare_auxiliary(
    box, potential.rc, potential.partition_cutoff(), !dynamic_cast<NEP*>(&potential));
  for (int p = 0; p < devices_.number_of_partitions(); ++p) {
    auto& part = devices_.partition(p);
    auto& atom = part.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    original_[p].number_of_atoms = n;
    exchange(p);
    atom.potential_per_atom.resize(n);
    atom.force_per_atom.resize(3 * n);
    atom.virial_per_atom.resize(9 * n);
    clear_force_properties(
      n, atom.potential_per_atom, atom.force_per_atom, atom.virial_per_atom, part.stream.get());
  }
  compute_partitioned_nep(potential, devices_, box, temperature, false);
  devices_.synchronize();
}

void Partition_Evaluation::exchange(int p)
{
  auto& atom = devices_.local_atom(p);
  auto& saved = original_[p];
  std::swap(atom.potential_per_atom, saved.potential_per_atom);
  std::swap(atom.force_per_atom, saved.force_per_atom);
  std::swap(atom.virial_per_atom, saved.virial_per_atom);
}

Atom& Partition_Evaluation::original(int p) { return original_[p]; }

Partition_Evaluation::~Partition_Evaluation()
{
  devices_.synchronize();
  for (int p = 0; p < devices_.number_of_partitions(); ++p)
    if (original_[p].number_of_atoms)
      exchange(p);
}
