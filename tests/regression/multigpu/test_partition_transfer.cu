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

// Zheyong Fan: single-device checks for partition transfers.
#include "force/partition/partition.cuh"
#include <cassert>
#include <cstdio>
#include <vector>

#ifdef NDEBUG
#error "Run the partition checks with assertions enabled."
#endif

static void prepare(
  GPU_Vector<double>& field,
  int start,
  int count,
  int pitch,
  int owned,
  const std::vector<int>& ids)
{
  std::vector<double> values(pitch * count, -99999.0);
  for (int d = 0; d < count; ++d)
    for (int i = 0; i < owned; ++i)
      values[d * pitch + i] = 100 * (start + d) + ids[i];
  field.resize(values.size());
  field.copy_from_host(values.data());
}

static void check(GPU_Vector<double>& field, int start, int count, int n, int pass)
{
  std::vector<double> values(count * n);
  assert(field.size() == values.size());
  field.copy_to_host(values.data());
  for (int d = 0; d < count; ++d)
    for (int i = 0; i < n; ++i)
      assert(values[d * n + i] == 0.25 + pass * (100 * (start + d) + i));
}

int main()
{
  CHECK(gpuSetDevice(0));
  constexpr int n = 11;
  const int bins[] = {16, 1, 1};
  const int prefix[] = {0, 1, 2, 3, 4, 4, 4, 4, 4, 5, 5, 6, 7, 8, 9, 10};
  const int order[n] = {8, 3, 10, 5, 1, 2, 6, 9, 4, 0, 7};
  const int owned[] = {4, 0, 3, 4};
  const std::vector<int> ids[] = {
    {8, 3, 10, 5, 7, 0}, {5, 1, 10}, {1, 2, 6, 9, 4}, {9, 4, 0, 7, 6, 8, 2, 3}};

  int types[n];
  double xyz[3 * n];
  for (int i = 0; i < n; ++i) {
    types[i] = 100 + i;
    for (int d = 0; d < 3; ++d)
      xyz[d * n + i] = 100 * (d + 1) + i + 1.0 / (1 << 30);
  }
  GPU_Vector<int> cells(n), type(n);
  GPU_Vector<double> position(3 * n);
  cells.copy_from_host(order);
  type.copy_from_host(types);
  position.copy_from_host(xyz);

  const SlabGrid grid(bins, 0, 4, 1.0);
  PartitionData atoms[4];
  for (int p = 0; p < 4; ++p) {
    atoms[p].layout = grid.layout(p, n, prefix, 1, 2);
    auto& a = atoms[p];
    assert(
      a.layout.num_owned() == owned[p] && a.layout.num_local() == static_cast<int>(ids[p].size()));
    if (owned[p] == 0)
      continue;
    CHECK(gpuStreamCreateWithFlags(&a.stream, gpuStreamNonBlocking));
    CHECK(gpuEventCreateWithFlags(&a.done, gpuEventDisableTiming));
    a.transfer = a.stream;
    const int stride = a.layout.num_local() + 1;
    a.type.resize(stride, -1);
    a.position.resize(3 * stride, -1.0);

    const int pitch = a.layout.num_centers() + 1;
    prepare(a.potential, 1, 1, pitch, owned[p], ids[p]);
    prepare(a.force, 2, 3, pitch, owned[p], ids[p]);
    prepare(a.virial, 5, 9, pitch, owned[p], ids[p]);
  }

  PartitionTransfer transfer;
  GPU_Vector<double> potential(n, 0.25), force(3 * n, 0.25), virial(9 * n, 0.25);
  const AtomArrays global{type, position, potential, force, virial};
  transfer.distribute(n, 4, cells, global, atoms);
  for (int p = 0; p < 4; ++p) {
    if (owned[p] == 0)
      continue;
    const int stride = atoms[p].type.size();
    std::vector<int> t(stride);
    std::vector<double> r(3 * stride);
    atoms[p].type.copy_to_host(t.data());
    atoms[p].position.copy_to_host(r.data());
    for (int i = 0; i < stride; ++i) {
      const int id = i < atoms[p].layout.num_local() ? ids[p][i] : -1;
      assert(t[i] == (id < 0 ? -1 : types[id]));
      for (int d = 0; d < 3; ++d)
        assert(r[d * stride + i] == (id < 0 ? -1.0 : xyz[d * n + id]));
    }
  }

  for (int pass = 1; pass <= 64; ++pass) {
    transfer.collect(n, 4, cells, atoms, global);
    if (pass != 1 && pass != 64)
      continue;
    check(potential, 1, 1, n, pass);
    check(force, 2, 3, n, pass);
    check(virial, 5, 9, n, pass);
  }
  for (auto& a : atoms) {
    if (!a.done)
      continue;
    CHECK(gpuEventDestroy(a.done));
    CHECK(gpuStreamDestroy(a.stream));
  }
  std::printf("Partition transfer: PASS (one GPU, four partitions, 13 output components).\n");
}
