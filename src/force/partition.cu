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
  int* sorted_type,
  double* sorted_position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int j = order[i];
    sorted_type[j] = type[i];
    for (int d = 0; d < 3; ++d)
      sorted_position[j + d * n] = position[i + d * n];
  }
}

static __global__ void copy_owned_properties(
  int n,
  int local,
  const int* order,
  const double* potential,
  const double* force,
  const double* virial,
  double* owned_potential,
  double* owned_force,
  double* owned_virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int j = order[i];
    owned_potential[i] = potential[j];
    for (int d = 0; d < 3; ++d)
      owned_force[i + d * n] = force[j + d * local];
    for (int d = 0; d < 9; ++d)
      owned_virial[i + d * n] = virial[j + d * local];
  }
}

void Force::compute_classical(int p, Box& box)
{
  auto& part = multigpu_->partition(p);
  auto& atom = part.atom;
  const int n = part.num_local;
  if (n > INT_MAX / 9)
    PRINT_INPUT_ERROR("Too many local and ghost atoms.");
  part.stream.synchronize();
  std::vector<int> ids(n);
  part.local_id.copy_to_host(ids.data());
  std::vector<std::pair<int, int>> sorted(n);
  for (int i = 0; i < n; ++i)
    sorted[i] = std::make_pair(ids[i], i);
  std::sort(sorted.begin(), sorted.end());
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i)
    order[sorted[i].second] = i;

  std::vector<Group> groups;
  if (use_labels_) {
    const auto& global = multigpu_->groups();
    groups.resize(global.size());
    for (size_t m = 0; m < groups.size(); ++m) {
      auto& g = groups[m];
      g.number = global[m].number;
      g.cpu_label.resize(n);
      for (int i = 0; i < n; ++i)
        g.cpu_label[i] = global[m].cpu_label[sorted[i].first];
      g.label.resize(n);
      g.label.copy_from_host(g.cpu_label.data());
    }
  }

  GPU_Vector<int> index(n), type(n);
  GPU_Vector<double> position(3 * n);
  index.copy_from_host(order.data());
  order_atoms<<<(n - 1) / 128 + 1, 128>>>(
    n,
    index.data(),
    part.local_type.data(),
    part.local_position.data(),
    type.data(),
    position.data());
  GPU_CHECK_KERNEL

  GPU_Vector<double> potential(n), force(3 * n), virial(9 * n);
  clear_force_properties(n, potential, force, virial);
  auto& model = p ? classical_[p - 1] : potentials_.front();
  model->compute(n, box, type, position, potential, force, virial, groups, temperature_);
  const int owned = atom.number_of_atoms;
  copy_owned_properties<<<(owned - 1) / 128 + 1, 128>>>(
    owned,
    n,
    index.data(),
    potential.data(),
    force.data(),
    virial.data(),
    atom.potential_per_atom.data(),
    atom.force_per_atom.data(),
    atom.virial_per_atom.data());
  GPU_CHECK_KERNEL
}

Partition_Evaluation::Partition_Evaluation(
  Force& force, Potential& potential, Box& box, float temperature)
  : devices_(*force.multigpu()), original_(new Atom[devices_.number_of_partitions()])
{
  auto* nep = dynamic_cast<NEP*>(&potential);
  if (!nep)
    PRINT_INPUT_ERROR("MultiGPU auxiliary evaluation requires a short-range NEP.");
  devices_.prepare_auxiliary(box, nep->rc, nep->partition_cutoff());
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
    nep->compute_partition(p, part, box, temperature);
  }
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
