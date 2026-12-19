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

// Zheyong Fan: Initial implementation.

#include "force/partition/partition.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "Run the partition checks with assertions enabled."
#endif

static __global__ void sum_labels(
  double length,
  int owned,
  int centers,
  bool check_reverse,
  size_t neighbor_stride,
  int stride,
  const int* type,
  const double* x,
  const int* NN,
  const int* NL,
  double* energy,
  double* force,
  double* virial)
{
  const int i = threadIdx.x;
  if (i >= centers)
    return;
  int value = type[i];
  for (int k = 0; k < NN[i]; ++k) {
    const int j = NL[k * neighbor_stride + i];
    assert(k == 0 || NL[(k - 1) * neighbor_stride + i] < j);
    if (check_reverse && i < owned) {
      assert(j >= 0 && j < centers);
      int reverse = 0;
      while (reverse < NN[j] && NL[reverse * neighbor_stride + j] < i)
        ++reverse;
      assert(reverse < NN[j] && NL[reverse * neighbor_stride + j] == i);
    }
    const double r = fabs(x[i] - x[j]);
    if (r < 1 || r > length - 1)
      value += type[j];
  }
  if (i >= owned)
    value = -1000;
  energy[i] += value;
  for (int d = 0; d < 3; ++d) {
    force[i + d * stride] += (2 + d) * value;
  }
  for (int d = 0; d < 9; ++d) {
    virial[i + d * stride] += (5 + d) * value;
  }
}

static void check(int count, int depth)
{
  constexpr int n = 5;
  Box box{};
  box.cpu_h[0] = 30.00001;
  box.cpu_h[4] = box.cpu_h[8] = 5;
  box.get_inverse();

  const int labels[n] = {1, 2, 4, 8, 16};
  double xyz[3 * n] = {19.75, 10.25, 20.25, 29.75, 24.25};
  GPU_Vector<int> type(n);
  type.copy_from_host(labels);
  GPU_Vector<double> position(3 * n), energy(n, 7.0), force(3 * n, 7.0), virial(9 * n, 7.0);

  Partition partition;
  assert(partition.num_partitions() == 0);
  partition.initialize(count, true, n);
  int direction = -1;
  assert(partition.num_partitions() == count);
  const AtomArrays global{type, position, energy, force, virial};

  size_t capacity[3] = {};
  int resizes[3] = {};
  int expected[n] = {};
  for (double x : {24.25, 23.25, 20.75, 0.25, 0.25, 24.25}) {
    xyz[n - 1] = x;
    position.copy_from_host(xyz);
    int active = 0;
    const PartitionRequirements requirements{1., depth};
    Partition::Step step(partition, n, box, global, direction, requirements);
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      const auto part = step.local(p);
      const AtomArrays& atoms = part.atoms;
      const int num_owned = part.layout.num_owned();
      const int num_centers = part.layout.num_centers();
      const int num_local = part.layout.num_local();
      const size_t size = atoms.potential.size();
      if (size > capacity[p]) {
        ++resizes[p];
        capacity[p] = size;
      }
      assert(!(active & (1 << p)));
      active |= 1 << p;
      assert(part.single_partition == (count == 1) && !part.direct);
      assert(part.neighbors.stride() >= static_cast<size_t>(num_centers));
      assert((part.stream == 0) == (count == 1));
      assert((&atoms.position == &position) == (count == 1));
      assert((&atoms.potential == &energy) == (count == 1));
      assert((&atoms.type == &type) == (count == 1));
      assert((&atoms.force == &force) == (count == 1));
      assert((&atoms.virial == &virial) == (count == 1));
      assert(num_owned <= num_centers && num_centers <= num_local);
      assert(atoms.type.size() >= static_cast<size_t>(num_local));
      assert(atoms.potential.size() >= static_cast<size_t>(num_centers));
      assert(atoms.potential.size() == capacity[p]);
      if (p == 1 && depth == 2) {
        assert(num_owned == 2);
        assert(num_centers == 3 + (x == 20.75));
        assert(num_local == 3 + (x == 23.25 || x == 20.75));
      }
      sum_labels<<<1, n, 0, part.stream>>>(
        box.cpu_h[0],
        num_owned,
        num_centers,
        depth == 2,
        part.neighbors.stride(),
        atoms.potential.size(),
        atoms.type.data(),
        atoms.position.data(),
        part.neighbors.NN.data(),
        part.neighbors.NL.data(),
        atoms.potential.data(),
        atoms.force.data(),
        atoms.virial.data());
      GPU_CHECK_KERNEL
    }
    step.collect();
    assert(direction == (count == 1 ? -1 : 0));
    assert(active == (count == 1 ? 1 : (x == 0.25 ? 7 : 6)));

    double e[n], f[3 * n], w[9 * n];
    energy.copy_to_host(e);
    force.copy_to_host(f);
    virial.copy_to_host(w);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        if (fabs(remainder(xyz[i] - xyz[j], box.cpu_h[0])) < 1)
          expected[i] += labels[j];
      }
      assert(e[i] == 7 + expected[i]);
      for (int d = 0; d < 3; ++d)
        assert(f[i + n * d] == 7 + (2 + d) * expected[i]);
      for (int d = 0; d < 9; ++d)
        assert(w[i + n * d] == 7 + (5 + d) * expected[i]);
    }
  }
  assert(resizes[0] == 1 && resizes[1] == (count == 1 ? 0 : depth));
}

static void check_grid_limit(PartitionRequirements requirements, double length, double a, double b)
{
  for (int d = 0; d < 3; ++d) {
    Box box{};
    box.cpu_h[4 * ((d + 1) % 3)] = a;
    box.cpu_h[4 * ((d + 2) % 3)] = b;
    for (double delta : {-1.e-8, 0., 1.e-8}) {
      box.cpu_h[4 * d] = length + delta;
      box.get_inverse();
      for (int direction : {-1, d}) {
        SlabGrid grid(direction, 2);
        assert(requirements.set_grid(box, grid) == (delta >= 0.));
        assert(grid.direction() == d && grid.num_bins()[d] == 8 * requirements.depth - 1);
      }
    }
  }
}

static void check_grid()
{
  check_grid_limit({2., 1}, 12., 7.1, 7.7);
  check_grid_limit({5., 2}, 48., 14.1, 14.5);
  Box box{};
  box.cpu_h[4] = box.cpu_h[8] = 16;
  for (int depth : {1, 2, 3, 4, 5}) {
    const PartitionRequirements requirements{6., depth};
    for (int p = 1; p <= Partition::max_partitions; ++p) {
      const int bins = 4 * depth * p;
      box.cpu_h[0] = 3.5 * bins;
      SlabGrid grid(p == 1 ? 0 : -1, p);
      assert(requirements.set_grid(box, grid));
      assert(grid.direction() == 0 && grid.num_bins()[0] == bins - 1);
      box.cpu_h[0] -= 1.e-6;
      assert(!requirements.set_grid(box, grid));
    }
  }
  const PartitionRequirements requirements{6., 2};
  int automatic = -1, manual = 1;
  box.cpu_h[0] = 63;
  box.cpu_h[4] = 57;
  requirements.make_grid(box, 2, automatic);
  assert(automatic == 0);
  requirements.make_grid(box, 2, manual);
  assert(manual == 1);
  box.cpu_h[4] = 70;
  requirements.make_grid(box, 2, automatic);
  assert(automatic == 0);
  box.cpu_h[0] = 55;
  SlabGrid narrow(automatic, 2);
  assert(!requirements.set_grid(box, narrow) && narrow.direction() == 0);
  requirements.make_grid(box, 2, manual);
  assert(manual == 1);
  box.cpu_h[0] = 63;
  requirements.make_grid(box, 2, automatic);
  assert(automatic == 0);

  SlabGrid grid(0, 2);
  const PartitionRequirements large{6., INT_MAX};
  assert(!large.set_grid(box, grid));
}

static __global__ void check_ring(
  int n, int local, size_t stride, const int* ids, const int* nn, const int* nl, double* energy)
{
  const int i = threadIdx.x;
  assert(nn[i] == 6);
  for (int k = 0; k < nn[i]; ++k) {
    const int j = nl[k * stride + i];
    assert(j >= 0 && j < local);
    assert(k == 0 || nl[(k - 1) * stride + i] < j);
    const int d = abs(ids[j] - ids[i]);
    assert(d > 0 && (d <= 3 || d >= n - 3));
  }
  energy[i] = ids[i] + 1;
}

struct CheckDepth {
  int n;
  int depth;
  size_t generation;

  void operator()(int, const LocalPartition& part) const
  {
    const int centers = part.layout.num_centers();
    const int local = part.layout.num_local();
    assert(part.generation == generation);
    assert(part.layout.num_owned() == n / 2);
    assert(centers == n / 2 + 8 * (depth - 1));
    assert(local == centers + 8);
    check_ring<<<1, centers, 0, part.stream>>>(
      n,
      local,
      part.neighbors.stride(),
      part.atoms.type.data(),
      part.neighbors.NN.data(),
      part.neighbors.NL.data(),
      part.atoms.potential.data());
    GPU_CHECK_KERNEL
  }
};

static void check_depth_changes()
{
  constexpr int n = 80;
  Box box{};
  box.cpu_h[0] = 40.125;
  box.cpu_h[4] = box.cpu_h[8] = 6;
  box.get_inverse();
  int ids[n];
  double xyz[3 * n] = {};
  for (int i = 0; i < n; ++i) {
    ids[i] = i;
    xyz[i] = (i + 0.5) * box.cpu_h[0] / n;
  }
  GPU_Vector<int> type(n);
  GPU_Vector<double> position(3 * n), energy(n, 0.), force(3 * n, 0.), virial(9 * n, 0.);
  type.copy_from_host(ids);
  position.copy_from_host(xyz);
  const AtomArrays atoms{type, position, energy, force, virial};
  Partition partition;
  partition.initialize(2, true, n);
  int direction = 0;
  const int depths[] = {2, 3, 4, 4, 5, 1, 2};
  const size_t generations[] = {1, 2, 3, 3, 4, 5, 6};
  for (int step = 0; step < 7; ++step) {
    const int depth = depths[step];
    Partition::Step evaluation(partition, n, box, atoms, direction, {1., depth});
    CheckDepth check{n, depth, generations[step]};
    for (int p = evaluation.first_local(); p >= 0; p = evaluation.next_local(p))
      check(p, evaluation.local(p));
    evaluation.collect();
    double result[n];
    energy.copy_to_host(result);
    for (int i = 0; i < n; ++i)
      assert(result[i] == (step + 1) * (i + 1));
  }
}

struct CheckPair {
  size_t generation;
  int expected;
  int owned = 0;

  void operator()(int, const LocalPartition& part)
  {
    assert(part.generation == generation);
    const int n = part.layout.num_owned();
    assert(n > 0 && n <= 2);
    owned += n;
    int counts[2], indices[2];
    CHECK(gpuStreamSynchronize(part.stream));
    CHECK(gpuMemcpy(counts, part.neighbors.NN.data(), n * sizeof(int), gpuMemcpyDeviceToHost));
    if (expected)
      CHECK(gpuMemcpy(indices, part.neighbors.NL.data(), n * sizeof(int), gpuMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      assert(counts[i] == expected);
      if (expected)
        assert(indices[i] == 1 - i);
    }
  }
};

static void check_buffered_pair(int count)
{
  Box box{};
  box.cpu_h[0] = 128;
  box.cpu_h[4] = box.cpu_h[8] = 16;
  box.get_inverse();
  GPU_Vector<int> type(2, 0);
  GPU_Vector<double> position(6), energy(2, 0.), force(6, 0.), virial(18, 0.);
  const AtomArrays atoms{type, position, energy, force, virial};
  Partition partition;
  partition.initialize(count, true, 2);
  int direction = 0;
  const double shifts[] = {0., 0., 0.499, 0.5, 1.};
  const size_t generations[] = {1, 2, 2, 3, 4};
  for (int step = 0; step < 5; ++step) {
    double xyz[6] = {59.5 - 1.e-8 + shifts[step], 66.5 + 1.e-8 + shifts[step]};
    if (step == 0)
      xyz[1] += 1.;
    if (step == 4)
      xyz[1] += 4.e-7;
    position.copy_from_host(xyz);
    CheckPair check{generations[step], step > 0 && step < 4};
    Partition::Step evaluation(partition, 2, box, atoms, direction, {6., 2});
    for (int p = evaluation.first_local(); p >= 0; p = evaluation.next_local(p))
      check(p, evaluation.local(p));
    evaluation.collect();
    assert(check.owned == 2);
  }
}

struct CheckSingle {
  int n;
  double cutoff;
  size_t generation;
  bool seen = false;

  void operator()(int p, const LocalPartition& part)
  {
    assert(!seen && part.layout.num_cells == 0);
    seen = true;
    assert(p == 0 && part.single_partition && part.stream == 0);
    assert(part.layout.num_owned() == n && part.layout.num_centers() == n);
    assert(part.layout.num_local() == n && part.generation == generation);
    assert(part.direct == (generation == 0));
    const auto& list = part.neighbors;
    if (part.direct) {
      assert(list.NN.size() == 0 && list.NL.size() == 0);
      return;
    }
    assert(list.stride() == static_cast<size_t>(n));
    std::vector<int> counts(n), indices(n * (n - 1));
    CHECK(gpuMemcpy(counts.data(), list.NN.data(), n * sizeof(int), gpuMemcpyDeviceToHost));
    if (n > 1)
      CHECK(gpuMemcpy(
        indices.data(), list.NL.data(), indices.size() * sizeof(int), gpuMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      assert(counts[i] == n - 1);
      for (int j = 0; j < n - 1; ++j)
        assert(indices[i + j * n] == j + (j >= i));
    }
  }
};

static void check_invalid_size(int path, int field)
{
  assert(path >= 0 && path <= 2 && field >= -5 && field <= 5 && field != 0);
  constexpr int n = 4;
  int sizes[] = {n, 3 * n, n, 3 * n, 9 * n};
  sizes[std::abs(field) - 1] += field < 0 ? -1 : 1;
  GPU_Vector<int> type(sizes[0]);
  GPU_Vector<double> position(sizes[1]), energy(sizes[2]), force(sizes[3]), virial(sizes[4]);
  const AtomArrays atoms{type, position, energy, force, virial};
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = 24;
  box.get_inverse();
  Partition partition;
  partition.initialize(path == 2 ? 2 : 1, true, n);
  int direction = 0;
  Partition::Step step(partition, n, box, atoms, direction, {1., path ? 1 : 0});
  CheckSingle check{n, 1., 1};
  for (int p = step.first_local(); p >= 0; p = step.next_local(p))
    check(p, step.local(p));
  step.collect();
}

static void check_single()
{
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = 24;
  box.get_inverse();
  Partition partition;
  partition.initialize(1, false, 4);
  int direction = -1;
  CheckSingle cases[] = {
    {4, 3., 1}, {4, 2., 1}, {4, 4., 2}, {4, 0., 0}, {4, 3., 3}, {1, 3., 4}, {7, 3., 5}};
  for (auto& check : cases) {
    const int n = check.n;
    std::vector<double> xyz(3 * n);
    for (int i = 0; i < n; ++i)
      xyz[i] = 0.5 * (n - i);
    GPU_Vector<int> type(n, 0);
    GPU_Vector<double> position(3 * n), energy(n), force(3 * n), virial(9 * n);
    position.copy_from_host(xyz.data());
    const AtomArrays atoms{type, position, energy, force, virial};
    const PartitionRequirements requirements{check.cutoff, check.cutoff > 0. ? 2 : 0};
    Partition::Step step(partition, n, box, atoms, direction, requirements);
    for (int p = step.first_local(); p >= 0; p = step.next_local(p))
      check(p, step.local(p));
    step.collect();
    assert(check.seen && direction == -1);
  }
}

static void check_models()
{
  constexpr int n = 8;
  Box box{};
  box.cpu_h[0] = box.cpu_h[8] = 72;
  box.cpu_h[4] = 24;
  box.get_inverse();

  const double xyz[3 * n] = {36.001, 34.4, 29.7, 38.3, 1.1,  68.6, 16., 16.,  8., 8.5, 9.1, 8.4,
                             7.,     8.,   9.,   9.,   34.6, 36.3, 37., 36.8, 8., 8.4, 2.,  69.5};
  GPU_Vector<int> type(n, 0);
  GPU_Vector<double> position(3 * n), energy(n, 0.), force(3 * n, 0.), virial(9 * n, 0.);
  position.copy_from_host(xyz);
  const AtomArrays global{type, position, energy, force, virial};
  Partition partition;
  int direction[2] = {-1, 2};
  gpuStream_t stream = 0;
  const double* results = nullptr;
  for (int step = 0; step < 3; ++step) {
    const int model = step % 2;
    if (step < 2) {
      partition.initialize(2, true, n);
    } else {
      box.cpu_h[8] = 78;
      box.get_inverse();
    }
    bool seen = false;
    const PartitionRequirements requirements{model == 0 ? 4.0 : 6.0, 2};
    Partition::Step evaluation(partition, n, box, global, direction[model], requirements);
    for (int p = evaluation.first_local(); p >= 0; p = evaluation.next_local(p)) {
      const auto part = evaluation.local(p);
      if (p != 1)
        continue;
      seen = true;
      assert(part.layout.num_owned() == (model == 0 ? 3 : 4));
      assert(part.layout.num_centers() == (model == 0 ? 5 : 6));
      assert(part.layout.num_local() == (model == 0 ? 6 : 8));
      if (step == 0)
        stream = part.stream;
      assert(stream && stream == part.stream);
      if (step == 1)
        results = part.atoms.potential.data();
      if (step == 2) {
        assert(results == part.atoms.potential.data());
        assert(part.atoms.type.size() == 8 && part.atoms.potential.size() == 6);
      }
    }
    evaluation.collect();
    assert(seen && direction[model] == 2 * model);
  }
}

struct StagedFields {
  GPU_Vector<float> data[Partition::max_partitions];
  GPU_Vector<float>& operator()(int p) { return data[p]; }
};

static __global__ void
start_stage(int owned, int shift, const int* type, float* field, float* bec, double* energy)
{
  const int i = threadIdx.x;
  if (i < owned) {
    field[i] = type[i] + shift;
    for (int d = 0; d < 9; ++d)
      bec[i + d * owned] = type[i] + shift + 100 * d;
    energy[i] += type[i];
  }
}

static __global__ void global_stage(float* field, double* energy)
{
  const int i = threadIdx.x;
  field[i] += 37;
  energy[i] += 5;
}

static __global__ void check_stage(
  int owned, int centers, int shift, const int* type, float* field, double* energy, bool final)
{
  const int i = threadIdx.x;
  if (i >= centers) {
    assert(field[i] == -1);
    return;
  }
  const int value = type[i] + shift + 37;
  assert(field[i] == (final ? 2 * value + 6 : value));
  if (i < owned) {
    if (final)
      energy[i] += field[i];
    else
      field[i] += 6;
  } else {
    field[i] = -1;
  }
}

static void check_staged(int count, bool emulate, int start_device, const char* probe = nullptr)
{
  constexpr int n = 6;
  Box box{};
  box.cpu_h[0] = 10.0 * (count < 3 ? 3 : count) + 0.0001;
  box.cpu_h[4] = box.cpu_h[8] = 6;
  box.get_inverse();

  const int labels[n] = {13, 11, 5, 7, 17, 3};
  double xyz[3 * n] = {19.75, 10.25, 20.25, 29.75, 17.25, 24.25};
  if (count > 3)
    xyz[3] += 10.0 * (count - 3);
  GPU_Vector<int> type(n);
  type.copy_from_host(labels);
  GPU_Vector<double> position(3 * n), energy(n, 7.), force(3 * n, 0.), virial(9 * n, 0.);
  const AtomArrays atoms{type, position, energy, force, virial};
  Partition partition;
  partition.initialize(count, emulate, n);
  for (int p = 0; p < count; ++p)
    assert(partition.num_owned(p) == 0);
  GPU_Vector<float> global(n, -100.f), tensor(9 * n, -100.f);
  StagedFields field, bec;
  int direction = -1;
  int shift = 0;
  int expected[n] = {};
  for (double x : {24.25, 0.25, 0.35, 24.25}) {
    xyz[n - 1] = x;
    position.copy_from_host(xyz);
    shift += 10;
    int active = 0;
    gpuStream_t streams[Partition::max_partitions] = {};
    {
      Partition::Step step(partition, n, box, atoms, direction, {1., 2});
      assert(direction == (count == 1 ? -1 : 0));
      assert((step.order() == nullptr) == (count == 1));
      if (probe)
        step.local(std::atoi(probe));
      for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
        const auto part = step.local(p);
        active |= 1 << p;
        streams[p] = part.stream;
        if (!field(p).size()) {
          field(p).resize(n + 1);
          bec(p).resize(9 * (n + 1));
        }
        assert(field(p).device_id() == (emulate ? 0 : p));
        field(p).fill_async(-1, part.stream);
        bec(p).fill_async(-1, part.stream);
        start_stage<<<1, n, 0, part.stream>>>(
          part.layout.num_owned(),
          shift,
          part.atoms.type.data(),
          field(p).data(),
          bec(p).data(),
          part.atoms.potential.data());
        GPU_CHECK_KERNEL
      }
      int device;
      CHECK(gpuSetDevice(start_device));
      step.gather_owned(field, global);
      CHECK(gpuGetDevice(&device));
      assert(device == 0);
      step.gather_owned(bec, tensor, GatherMode::Assign, 9);
      global_stage<<<1, n>>>(global.data(), energy.data());
      GPU_CHECK_KERNEL
      for (bool final : {false, true}) {
        CHECK(gpuSetDevice(start_device));
        step.scatter_centers(global, field);
        CHECK(gpuGetDevice(&device));
        assert(device == 0);
        for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
          const auto part = step.local(p);
          assert(part.stream == streams[p]);
          check_stage<<<1, n + 1, 0, part.stream>>>(
            part.layout.num_owned(),
            part.layout.num_centers(),
            shift,
            part.atoms.type.data(),
            field(p).data(),
            part.atoms.potential.data(),
            final);
          GPU_CHECK_KERNEL
        }
        if (!final)
          step.gather_owned(field, global, GatherMode::Add);
      }
      partition.set_device(0);
      step.collect();
    }
    const int mask = count < 3 ? (1 << count) - 1 : (x > 20 ? 6 : 7) | (1 << (count - 1));
    assert(active == mask);
    int device;
    CHECK(gpuGetDevice(&device));
    assert(device == 0);
    float values[n], components[9 * n];
    double energies[n];
    global.copy_to_host(values);
    tensor.copy_to_host(components);
    energy.copy_to_host(energies);
    for (int i = 0; i < n; ++i) {
      const int value = 2 * (labels[i] + shift + 37) + 6;
      expected[i] += labels[i] + 5 + value;
      assert(values[i] == value);
      for (int d = 0; d < 9; ++d)
        assert(components[i + d * n] == labels[i] + shift + 100 * d);
      assert(energies[i] == 7 + expected[i]);
    }
  }
}

int main(int argc, char** argv)
{
  CHECK(gpuSetDevice(0));
  if (argc == 3) {
    check_invalid_size(std::atoi(argv[1]), std::atoi(argv[2]));
    return 0;
  }
  if (argc == 2) {
    check_staged(3, true, 0, argv[1]);
    return 0;
  }
  check_grid();
  check_single();
  check_depth_changes();
  check_buffered_pair(1);
  check_buffered_pair(2);
  check(1, 2);
  check(3, 1);
  check(3, 2);
  check_models();
  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  for (int count = 1; count <= 8; ++count) {
    check_staged(count, true, devices > 1 ? 1 : 0);
    if (count > 1 && count <= devices)
      check_staged(count, false, count - 1);
  }
  std::printf("Staged partition: PASS (1-8 logical partitions, %d visible GPUs).\n", devices);
  std::printf(
    "Partition: PASS (direct accumulation, halos, growth, activation, shared buffers).\n");
}
