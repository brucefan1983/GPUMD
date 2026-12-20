#include "force.cuh"
#include "force/nep/nep.cuh"
#include "force/single_potential.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <climits>
#include <utility>

static __global__ void order_atoms(
  int n,
  const int* order,
  const int* type,
  const double* position,
  const double* spin,
  int* sorted_type,
  double* sorted_position,
  double* sorted_spin)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int j = order[i];
    sorted_type[j] = type[i];
    for (int d = 0; d < 3; ++d) {
      sorted_position[j + d * n] = position[i + d * n];
      if (spin)
        sorted_spin[j + d * n] = spin[i + d * n];
    }
  }
}

static __global__ void copy_owned_properties(
  int n,
  int local,
  const int* order,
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
    const int j = order[i];
    owned_potential[i] = potential[j];
    for (int d = 0; d < 3; ++d) {
      owned_force[i + d * n] = force[j + d * local];
      if (mforce)
        owned_mforce[i + d * n] = mforce[j + d * local];
    }
    for (int d = 0; d < 9; ++d)
      owned_virial[i + d * n] = virial[j + d * local];
  }
}

void MultiGPU::Partition::sort_atoms(Atom& local, GPU_Vector<int>& order, std::vector<int>* ids)
{
  const int n = num_local;
  if (n > INT_MAX / 9)
    PRINT_INPUT_ERROR("Too many local and ghost atoms.");
  stream.synchronize();
  std::vector<int> positions(n);
  local_id.copy_to_host(positions.data());
  std::vector<std::pair<int, int>> sorted(n);
  for (int i = 0; i < n; ++i)
    sorted[i] = std::make_pair(positions[i], i);
  std::sort(sorted.begin(), sorted.end());
  if (ids)
    ids->resize(n);
  for (int i = 0; i < n; ++i) {
    positions[sorted[i].second] = i;
    if (ids)
      (*ids)[i] = sorted[i].first;
  }
  if (local.number_of_atoms != n) {
    local.number_of_atoms = n;
    local.type.resize(n);
    local.position_per_atom.resize(3 * n);
    local.potential_per_atom.resize(n);
    local.force_per_atom.resize(3 * n);
    local.virial_per_atom.resize(9 * n);
    if (atom.has_spin) {
      local.spin_per_atom.resize(3 * n);
      local.mforce_per_atom.resize(3 * n);
    }
    order.resize(n);
  }
  order.copy_from_host(positions.data());
  order_atoms<<<(n - 1) / 128 + 1, 128>>>(
    n,
    order.data(),
    local_type.data(),
    local_position.data(),
    local_spin.data(),
    local.type.data(),
    local.position_per_atom.data(),
    local.spin_per_atom.data());
  GPU_CHECK_KERNEL
  clear_force_properties(n, local.potential_per_atom, local.force_per_atom, local.virial_per_atom);
  if (atom.has_spin)
    local.mforce_per_atom.fill(0.0);
}

void MultiGPU::Partition::copy_properties(const Atom& local, const GPU_Vector<int>& order)
{
  const int owned = atom.number_of_atoms;
  copy_owned_properties<<<(owned - 1) / 128 + 1, 128>>>(
    owned,
    num_local,
    order.data(),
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

void Force::compute_classical(int p, Box& box)
{
  auto& part = multigpu_->partition(p);
  const int n = part.num_local;
  Atom local;
  GPU_Vector<int> order;
  std::vector<int> ids;
  part.sort_atoms(local, order, use_labels_ ? &ids : nullptr);
  std::vector<Group> groups;
  if (use_labels_) {
    const auto& global = multigpu_->groups();
    groups.resize(global.size());
    for (size_t m = 0; m < groups.size(); ++m) {
      auto& g = groups[m];
      g.number = global[m].number;
      g.cpu_label.resize(n);
      for (int i = 0; i < n; ++i)
        g.cpu_label[i] = global[m].cpu_label[ids[i]];
      g.label.resize(n);
      g.label.copy_from_host(g.cpu_label.data());
    }
  }
  auto& model = p ? classical_[p - 1] : potentials_.front();
  model->compute(
    n,
    box,
    local.type,
    local.position_per_atom,
    local.potential_per_atom,
    local.force_per_atom,
    local.virial_per_atom,
    groups,
    temperature_);
  part.copy_properties(local, order);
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
