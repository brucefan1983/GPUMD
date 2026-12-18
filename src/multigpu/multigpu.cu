#include "multigpu.cuh"

#ifdef USE_MULTIGPU

#include "model/box.cuh"
#include "model/read_xyz.cuh"
#include <algorithm>
#include <climits>
#include <cmath>

MultiGPU::~MultiGPU()
{
  for (int p = 0; p < number_of_partitions_; ++p) {
    partitions_[p].stream.synchronize();
  }
}

static int find_partition_direction(const Box& box)
{
  const double area_x = box.get_area(0);
  const double area_y = box.get_area(1);
  const double area_z = box.get_area(2);
  if (area_y <= area_x && area_y <= area_z) {
    return 1;
  }
  return area_x <= area_z ? 0 : 2;
}

void MultiGPU::partition_atoms(const Box& box, const Atom& atom)
{
  const size_t N = atom.number_of_atoms;
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double* h = box.cpu_h + 9 + 3 * partition_direction_;
  const double* r = atom.cpu_position_per_atom.data();
  const int bins_per_partition = 256;
  const int num_bins = bins_per_partition * number_of_partitions_;
  std::vector<int> bin(N);
  std::vector<int> offset(num_bins, 0);

  for (size_t n = 0; n < N; ++n) {
    double s = h[0] * r[n] + h[1] * r[n + N] + h[2] * r[n + 2 * N];
    if (!std::isfinite(s)) {
      PRINT_INPUT_ERROR("Invalid fractional coordinate in multi-GPU initialization.");
    }
    if (periodic[partition_direction_]) {
      s -= floor(s);
    } else {
      s = std::max(0.0, std::min(s, 1.0));
    }
    bin[n] = std::min(static_cast<int>(s * num_bins), num_bins - 1);
    ++offset[bin[n]];
  }

  for (int p = 0; p < number_of_partitions_; ++p) {
    int count = 0;
    for (int b = p * bins_per_partition; b < (p + 1) * bins_per_partition; ++b) {
      const int size = offset[b];
      offset[b] = count;
      count += size;
    }
    partitions_[p].cpu_global_id.resize(count);
  }

  for (size_t n = 0; n < N; ++n) {
    const int b = bin[n];
    partitions_[b / bins_per_partition].cpu_global_id[offset[b]++] = static_cast<int>(n);
  }
}

static void
initialize_partition(MultiGPU::Partition& part, const Atom& atom, const std::vector<Group>& group)
{
  const size_t N = atom.number_of_atoms;
  const int n = static_cast<int>(part.cpu_global_id.size());
  if (n > INT_MAX / 9) {
    PRINT_INPUT_ERROR("Too many atoms in one GPU partition.");
  }
  Atom& local = part.atom;
  local.number_of_atoms = n;
  local.type_symbols = atom.type_symbols;
  local.cpu_type.resize(n);
  local.cpu_mass.resize(n);
  local.cpu_charge.resize(n);
  local.cpu_position_per_atom.resize(3 * n);
  local.cpu_velocity_per_atom.resize(3 * n);
  for (int i = 0; i < n; ++i) {
    const int id = part.cpu_global_id[i];
    local.cpu_type[i] = atom.cpu_type[id];
    local.cpu_mass[i] = atom.cpu_mass[id];
    local.cpu_charge[i] = atom.cpu_charge[id];
    for (int d = 0; d < 3; ++d) {
      local.cpu_position_per_atom[i + d * n] = atom.cpu_position_per_atom[id + d * N];
      local.cpu_velocity_per_atom[i + d * n] = atom.cpu_velocity_per_atom[id + d * N];
    }
  }
  local.update_type_size();

  part.group.resize(group.size());
  for (size_t m = 0; m < group.size(); ++m) {
    Group& g = part.group[m];
    g.number = group[m].number;
    g.cpu_label.resize(n);
    for (int i = 0; i < n; ++i) {
      g.cpu_label[i] = group[m].cpu_label[part.cpu_global_id[i]];
    }
    g.find_size(n, m);
    g.find_contents(n);
  }

  gpu_detail::Device_Guard guard(part.device_id);
  part.stream.create(part.device_id);
  allocate_memory_gpu(part.group, local, part.thermo);
  part.global_id.resize(n);
  part.global_id.copy_from_host(part.cpu_global_id.data());
  CHECK(gpuStreamSynchronize(nullptr));
}

void MultiGPU::initialize(
  const Box& box,
  const Atom& atom,
  const std::vector<Group>& group,
  int number_of_partitions,
  int partition_direction)
{
  if (number_of_partitions_ != 0) {
    PRINT_INPUT_ERROR("MultiGPU is already initialized.");
  }
  if (number_of_partitions < 1 || number_of_partitions > max_partitions) {
    PRINT_INPUT_ERROR("The number of GPU partitions must be between 1 and 8.");
  }
  if (partition_direction < -1 || partition_direction > 2) {
    PRINT_INPUT_ERROR("Invalid GPU partition direction.");
  }
  if (atom.has_spin || atom.number_of_beads != 0) {
    PRINT_INPUT_ERROR("MultiGPU does not support spins or beads.");
  }

  int number_of_devices;
  CHECK(gpuGetDeviceCount(&number_of_devices));
  for (int p = 0; p < number_of_partitions; ++p) {
#ifdef ZHEYONG
    partitions_[p].device_id = 0;
#else
    partitions_[p].device_id = p;
#endif
    if (partitions_[p].device_id >= number_of_devices) {
      PRINT_INPUT_ERROR("Not enough visible GPUs for the requested partitions.");
    }
  }

  number_of_partitions_ = number_of_partitions;
  partition_direction_ =
    partition_direction < 0 ? find_partition_direction(box) : partition_direction;
  partition_atoms(box, atom);
  for (int p = 0; p < number_of_partitions_; ++p) {
    initialize_partition(partitions_[p], atom, group);
  }
}

#endif
