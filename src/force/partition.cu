#include "force.cuh"
#include "force/nep/nep.cuh"
#include "force/single_potential.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"
#include <utility>

static __global__ void copy_owned_properties(
  int n,
  int local,
  const double* potential,
  const double* force,
  const double* virial,
  const double* mforce,
  double* owned_potential,
  double* owned_force,
  double* owned_virial,
  double* owned_mforce)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    owned_potential[i] = potential[i];
    for (int d = 0; d < 3; ++d) {
      owned_force[i + d * n] = force[i + d * local];
      owned_mforce[i + d * n] = mforce[i + d * local];
    }
    for (int d = 0; d < 9; ++d)
      owned_virial[i + d * n] = virial[i + d * local];
  }
}

void MultiGPU::Partition::copy_properties(const Atom& local)
{
  const int owned = atom.number_of_atoms;
  copy_owned_properties<<<(owned - 1) / 128 + 1, 128>>>(
    owned,
    num_local,
    local.potential_per_atom.data(),
    local.force_per_atom.data(),
    local.virial_per_atom.data(),
    local.mforce_per_atom.data(),
    atom.potential_per_atom.data(),
    atom.force_per_atom.data(),
    atom.virial_per_atom.data(),
    atom.mforce_per_atom.data());
  GPU_CHECK_KERNEL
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
