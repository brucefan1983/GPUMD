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

#include "partition.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cstdlib>
#include <string>

PartitionRequirements
PartitionRequirements::large_box(const Box& box, double cutoff, int depth, const char* model)
{
  const PartitionRequirements requirements{cutoff, depth};
  if (box.is_small_box(requirements.neighbor_radius())) {
    const std::string message = std::string("Cannot use small box for ") + model + ".";
    PRINT_INPUT_ERROR(message.c_str());
  }
  return requirements;
}

bool PartitionRequirements::set_grid(Box& box, SlabGrid& grid) const
{
  const int direction = grid.direction();
  const int count = grid.num_partitions();
  const double width = get_buffered_cell_size(neighbor_radius());
  int bins[3];
  box.get_num_bins(width, bins);
  grid.set_bins(bins, width);
  const long long min_width = 4LL * depth;
  if (grid.min_width() >= min_width)
    return true;
  const long long min_bins = min_width * count;
  if (bins[grid.direction()] != min_bins - 1 || min_bins > INT_MAX)
    return false;

  const double half_radius = 0.5 * neighbor_radius();
  int nominal_bins[3];
  if (box.is_orthogonal) {
    for (int d = 0; d < 3; ++d) {
      nominal_bins[d] = bins[d];
      if (bins[d] == min_bins - 1 && box.cpu_h[4 * d] >= min_bins * half_radius)
        ++nominal_bins[d];
    }
  } else {
    box.get_num_bins(half_radius, nominal_bins);
  }
  const SlabGrid nominal(nominal_bins, direction, count, half_radius);
  if (nominal.min_width() < min_width)
    return false;
  grid = SlabGrid(bins, nominal.direction(), count, width);
  return true;
}

SlabGrid PartitionRequirements::make_grid(Box& box, int count, int& direction) const
{
  if (box.is_small_box(neighbor_radius()))
    PRINT_INPUT_ERROR("Small boxes require a single partition.");

  SlabGrid grid(direction, count);
  if (!set_grid(box, grid)) {
    const std::string message = "Using " + std::to_string(count) + " partitions along " +
                                "xyz"[grid.direction()] + " requires at least " +
                                std::to_string(4LL * depth) +
                                " bins per partition. "
                                "Reduce the number of partitions or increase the box length.";
    PRINT_INPUT_ERROR(message.c_str());
  }
  direction = grid.direction();
  return grid;
}

void PartitionMap::reserve(size_t num_atoms) { cells_.reserve(num_atoms); }

static __global__ void find_layouts(
  SlabGrid grid, int num_atoms, const int* prefix, int inner, int halo, PartitionLayout* layouts)
{
  const int p = threadIdx.x;
  layouts[p] = grid.layout(p, num_atoms, prefix, inner, halo);
}

void PartitionMap::build(
  const SlabGrid& grid,
  int inner,
  int halo,
  const Box& box,
  int num_atoms,
  const GPU_Vector<double>& position,
  PartitionData* data)
{
  const int count = grid.num_partitions();
  const int num_cells = grid.num_cells();
  if (
    count < 2 || count > Partition::max_partitions || num_cells <= 0 || inner < 0 || inner > halo ||
    halo > grid.min_width() - inner) {
    PRINT_INPUT_ERROR("Invalid slab grid or ghost widths for atom partitioning.");
  }

  const gpuStream_t stream = data[0].stream;
  if (layouts_.size() < static_cast<size_t>(count))
    layouts_.resize(count);
  if (!status_.size())
    status_.resize(3);
  status_.fill_async(0, stream);
  cells_.build(
    stream,
    data[0].scan,
    grid.direction(),
    0,
    num_cells,
    grid.cell_size(),
    grid.num_bins(),
    box,
    num_atoms,
    position,
    status_.data(),
    status_.data() + 1);
  find_layouts<<<1, count, 0, stream>>>(
    grid, num_atoms, cells_.prefix.data(), inner, halo, layouts_.data());
  GPU_CHECK_KERNEL
  PartitionLayout layouts[Partition::max_partitions];
  int status[3];
  status_.copy_to_host_async(status, stream);
  layouts_.copy_to_host_async(layouts, count, stream);
  CHECK(gpuStreamSynchronize(stream));
  if (status[0])
    report_neighbor_error("Non-finite position in cell list.");
  first_image_ = status[1];
  last_image_ = status[2];
  for (int p = 0; p < count; ++p)
    data[p].layout = layouts[p];
}

void Partition::initialize(int num_atoms)
{
  if (num_partitions() != 0) {
    return;
  }
#ifdef ZHEYONG
  const char* value = std::getenv("GPUMD_ZHEYONG_PARTITIONS");
  const long count = value ? std::strtol(value, nullptr, 10) : 3;
  if (count < 1 || count > max_partitions || (value && std::to_string(count) != value)) {
    PRINT_INPUT_ERROR("GPUMD_ZHEYONG_PARTITIONS must be an integer from 1 to 16.");
  }
  initialize(static_cast<int>(count), true, num_atoms);
#else
  int count;
  CHECK(gpuGetDeviceCount(&count));
  if (count < 1 || count > max_partitions) {
    PRINT_INPUT_ERROR("Spatial partitioning requires between 1 and 16 visible GPUs.");
  }
  initialize(count, false, num_atoms);
#endif
}

void Partition::initialize(int count, bool emulate, int num_atoms)
{
  if (count < 1 || count > max_partitions) {
    PRINT_INPUT_ERROR("Invalid partition count.");
  }
  if (num_partitions() != 0) {
    if (count != num_partitions() || (count > 1 && emulate != emulate_)) {
      PRINT_INPUT_ERROR("All potentials must use the same partition count and devices.");
    }
    return;
  }
  grid_ = SlabGrid(-1, count);
  emulate_ = emulate;
  if (count > 1) {
    for (int p = 0; p < count; ++p) {
      set_device(p);
      auto& d = data_[p];
      d.device = emulate_ ? 0 : p;
      CHECK(gpuStreamCreate(&d.stream));
      CHECK(gpuHostAlloc(reinterpret_cast<void**>(&d.required), sizeof(int), gpuHostAllocDefault));
      CHECK(gpuEventCreateWithFlags(&d.ready, gpuEventDisableTiming));
      if (d.device) {
        set_device(0);
        CHECK(gpuStreamCreateWithFlags(&d.transfer, gpuStreamNonBlocking));
      } else {
        d.transfer = d.stream;
      }
      CHECK(gpuEventCreateWithFlags(&d.done, gpuEventDisableTiming));
    }
    set_device(0);
    map_.reserve(num_atoms);
  }
}

Partition::~Partition()
{
  if (num_partitions() < 2) {
    return;
  }
  set_device(0);
  CHECK(gpuStreamSynchronize(0));
  for (int p = 0; p < num_partitions(); ++p) {
    auto& d = data_[p];
    set_device(0);
    CHECK(gpuEventDestroy(d.done));
    if (d.device) {
      CHECK(gpuStreamDestroy(d.transfer));
      set_device(p);
    }
    CHECK(gpuEventDestroy(d.ready));
    CHECK(gpuStreamDestroy(d.stream));
    CHECK(gpuFreeHost(d.required));
  }
  CHECK(gpuSetDevice(0));
}

void Partition::print_info(const char* model) const
{
  const int count = num_partitions();
  if (emulate_) {
    printf("Using %d logical %s partition%s on GPU 0.\n", count, model, count == 1 ? "" : "s");
  } else if (count > 1) {
    printf("Try to use %d GPUs for the %s part.\n", count, model);
  }
}

void Partition::set_device(int p) const
{
  if (p < 0 || p >= num_partitions())
    PRINT_INPUT_ERROR("Partition index out of range.");
  CHECK(gpuSetDevice(emulate_ ? 0 : p));
}

size_t Partition::grow_capacity(size_t current, size_t required, size_t limit)
{
  if (required > limit) {
    PRINT_INPUT_ERROR("Partition workspace exceeds the available atom count.");
  }
  if (required <= current) {
    return current;
  }
  const size_t extra = current == 0 ? required / 50 : required / 10;
  return required + std::min(extra, limit - required);
}

void Partition::reserve(int num_atoms)
{
  for (int p = 0; p < num_partitions(); ++p) {
    PartitionData& data = data_[p];
    if (data.layout.num_owned() == 0) {
      continue;
    }
    const size_t local = grow_capacity(data.type.size(), data.layout.num_local(), num_atoms);
    const size_t centers = grow_capacity(data.potential.size(), data.layout.num_centers(), local);
    if (data.device) {
      set_device(0);
      if (local > data.types.size())
        data.types.resize(local);
      const size_t size = std::max(local * 3, size_t(data.layout.num_owned()) * 13);
      if (size > data.buffer.size())
        data.buffer.resize(grow_capacity(data.buffer.size(), size, size_t(num_atoms) * 13));
    }
    set_device(p);
    if (local > data.type.size()) {
      data.cells.reserve(local);
      data.type.resize(local);
      data.position.resize(local * 3);
    }
    if (centers > data.potential.size()) {
      data.potential.resize(centers);
      data.force.resize(centers * 3);
      data.virial.resize(centers * 9);
    }
  }

  set_device(0);
}

static void check_global_arrays(int num_atoms, const AtomArrays& global)
{
  const size_t n = num_atoms;
  if (
    num_atoms <= 0 || global.type.size() != n || global.position.size() != 3 * n ||
    global.potential.size() != n || global.force.size() != 3 * n || global.virial.size() != 9 * n)
    PRINT_INPUT_ERROR("Global partition arrays require N types, 3N positions, N energies, 3N "
                      "forces and 9N virials.");
  if (
    global.type.device_id() != 0 || global.position.device_id() != 0 ||
    global.potential.device_id() != 0 || global.force.device_id() != 0 ||
    global.virial.device_id() != 0)
    PRINT_INPUT_ERROR("Global partition arrays must reside on GPU 0.");
}

Partition::Step::Step(
  Partition& partition,
  int num_atoms,
  Box& box,
  const AtomArrays& global,
  int& direction,
  const PartitionRequirements& requirements)
  : partition_(partition), num_atoms_(num_atoms), global_(global), order_(nullptr)
{
  partition_.prepare(num_atoms, box, global, direction, requirements);
  if (num_partitions() > 1) {
    order_ = partition_.map_.order().data();
    const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
    margin_ = 0.5 * (partition_.radius_at_build_ - requirements.cutoff) / thickness[direction];
  }
}

void Partition::Step::fractional_bounds(int p, int axis, double& lower, double& upper) const
{
  const auto& grid = partition_.grid_;
  if (num_partitions() == 1 || axis != grid.direction()) {
    lower = 0.0;
    upper = 1.0;
    return;
  }
  const auto& box = partition_.box_at_build_;
  const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
  const double width = grid.cell_size() / thickness[axis];
  const double remainder = std::max(0.0, 1.0 - grid.num_bins()[axis] * width);
  const int last = std::max(partition_.map_.last_image(), p == 0 ? 1 : 0);
  lower = grid.boundary(p) * width - last * remainder - margin_;
  upper = grid.boundary(p + 1) * width - partition_.map_.first_image() * remainder + margin_;
}

template <bool deformed>
static __global__ void check_displacement(
  int n,
  const Box box,
  const BoxDeformation deformation,
  double limit_squared,
  const double* position,
  const double* reference,
  int* changed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t j = i + static_cast<size_t>(n);
  const size_t k = j + n;
  double dx = position[i] - reference[i];
  double dy = position[j] - reference[j];
  double dz = position[k] - reference[k];
  if (deformed)
    deformation.subtract(reference[i], reference[j], reference[k], dx, dy, dz);
  apply_mic(box, dx, dy, dz);
  if (!(dx * dx + dy * dy + dz * dz < limit_squared))
    atomicExch(changed, 1);
}

bool Partition::needs_rebuild(
  const Box& box,
  const GPU_Vector<double>& position,
  int direction,
  const PartitionRequirements& requirements)
{
  const double radius = radius_at_build_;
  if (
    depth_ != requirements.depth || requirements.neighbor_radius() > radius ||
    (num_partitions() > 1 && direction != grid_.direction()) ||
    position.size() != reference_.size() || box.pbc_x != box_at_build_.pbc_x ||
    box.pbc_y != box_at_build_.pbc_y || box.pbc_z != box_at_build_.pbc_z)
    return true;

  const double skin = radius - requirements.cutoff;
  const bool deformed = !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
  BoxDeformation deformation{};
  const double limit =
    deformed ? deformation.displacement_limit(box, box_at_build_, radius, skin) : 0.5 * skin;
  if (!(limit > 0.0))
    return true;

  const int n = position.size() / 3;
  const int blocks = (n - 1) / 128 + 1;
  if (deformed) {
    check_displacement<true><<<blocks, 128>>>(
      n, box, deformation, limit * limit, position.data(), reference_.data(), changed_.data());
  } else {
    check_displacement<false><<<blocks, 128>>>(
      n, box, deformation, limit * limit, position.data(), reference_.data(), changed_.data());
  }
  GPU_CHECK_KERNEL
  int changed;
  changed_.copy_to_host(&changed);
  return changed != 0;
}

void Partition::save_reference(
  const Box& box, const GPU_Vector<double>& position, const PartitionRequirements& requirements)
{
  if (reference_.size() != position.size())
    reference_.resize(position.size());
  if (changed_.size() == 0)
    changed_.resize(1);
  changed_.fill(0);
  reference_.copy_from_device(position.data());
  box_at_build_ = box;
  depth_ = requirements.depth;
  radius_at_build_ = requirements.neighbor_radius();
  ++generation_;
}

void Partition::prepare(
  int num_atoms,
  Box& box,
  const AtomArrays& global,
  int& direction,
  const PartitionRequirements& requirements)
{
  if (requirements.depth == 0) {
    if (num_partitions() != 1)
      PRINT_INPUT_ERROR("Small boxes require a single partition.");
    check_global_arrays(num_atoms, global);
    set_device(0);
    depth_ = 0;
    data_[0].layout = PartitionLayout::full(num_atoms);
    return;
  }
  if (
    num_partitions() == 0 || direction < -1 || direction > 2 || requirements.depth < 1 ||
    !(requirements.cutoff > 0.0)) {
    PRINT_INPUT_ERROR("Invalid partition count, direction or neighbor requirements.");
  }
  check_global_arrays(num_atoms, global);
  CHECK(gpuSetDevice(0));
  if (num_partitions() == 1) {
    if (!needs_rebuild(box, global.position, direction, requirements))
      return;
    auto& data = data_[0];
    data.layout = PartitionLayout::full(num_atoms);
    data.neighbors.build_single(
      num_atoms, requirements.neighbor_radius(), box, global.position, data.scan, data.cells);
    save_reference(box, global.position, requirements);
    return;
  }

  const SlabGrid grid = requirements.make_grid(box, num_partitions(), direction);
  const bool rebuild = needs_rebuild(box, global.position, direction, requirements);
  if (rebuild) {
    grid_ = grid;
    const int halo = 2 * requirements.depth;
    map_.build(grid_, halo - 2, halo, box, num_atoms, global.position, data_);
    reserve(num_atoms);
    save_reference(box, global.position, requirements);
  }
  transfer_.distribute(num_atoms, num_partitions(), map_.order(), global, data_);
  prepare_local(box, rebuild);
}

static __global__ void clear_local_properties(
  int num_centers, size_t stride, double* potential, double* force, double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_centers) {
    potential[i] = 0.0;
    for (size_t d = 0; d < 3; ++d) {
      force[i + d * stride] = 0.0;
    }
    for (size_t d = 0; d < 9; ++d) {
      virial[i + d * stride] = 0.0;
    }
  }
}

LocalPartition Partition::local_view(int p, const AtomArrays& global)
{
  PartitionData& data = data_[p];
  if (depth_ == 0) {
    static const PartitionNeighbors empty{};
    return {global, data.layout, empty, data.stream, true, true};
  }
  const AtomArrays atoms =
    num_partitions() == 1
      ? global
      : AtomArrays{data.type, data.position, data.potential, data.force, data.virial};
  return {
    atoms, data.layout, data.neighbors, data.stream, num_partitions() == 1, false, generation_};
}

void Partition::wait() const
{
  if (num_partitions() > 1) {
    for (int p = 0; p < num_partitions(); ++p) {
      set_device(p);
      CHECK(gpuEventRecord(data_[p].ready, data_[p].stream));
    }
    set_device(0);
    for (int p = 0; p < num_partitions(); ++p)
      CHECK(gpuStreamWaitEvent(0, data_[p].ready, 0));
  }
  CHECK(gpuStreamSynchronize(0));
}

void Partition::prepare_local(const Box& box, bool rebuild)
{
  const float cutoff = get_buffered_cutoff_square(radius_at_build_);
  for (int pass = rebuild ? 0 : 1; pass < 2; ++pass) {
    if (rebuild && pass)
      wait();
    for (int p = 0; p < num_partitions(); ++p) {
      auto& d = data_[p];
      const auto& layout = d.layout;
      if (!layout.num_owned())
        continue;
      set_device(p);
      if (!pass) {
        d.cells.build(
          d.stream,
          d.scan,
          grid_.direction(),
          layout.first_bin,
          layout.num_cells,
          grid_.cell_size(),
          grid_.num_bins(),
          box,
          layout.num_local(),
          d.position);
        d.neighbors.build(d.stream, grid_, layout, d.cells, box, d.position, cutoff, d.required);
        continue;
      }
      if (rebuild) {
        d.neighbors.finish(d.stream, grid_, layout, d.cells, box, d.position, cutoff, *d.required);
      }
      const int centers = layout.num_centers();
      clear_local_properties<<<(centers - 1) / 128 + 1, 128, 0, d.stream>>>(
        centers, d.potential.size(), d.potential.data(), d.force.data(), d.virial.data());
      GPU_CHECK_KERNEL
    }
  }
  set_device(0);
}

void Partition::collect(int num_atoms, const AtomArrays& global)
{
  transfer_.collect(num_atoms, num_partitions(), map_.order(), data_, global);
}
