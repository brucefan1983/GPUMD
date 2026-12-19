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

// Zheyong Fan: single-device checks for slab preparation and map lifetime.
#include "force/partition/partition.cuh"
#include <cassert>
#include <cstdio>

#ifdef NDEBUG
#error "Run the partition checks with assertions enabled."
#endif

constexpr int n = 8;

struct Expected {
  int first_bin;
  int planes;
  int ends[5];
  int ids[n];
};

static void check(const PartitionMap& map, const PartitionData* data, const Expected* expected)
{
  assert(map.order().size() >= n);
  int order[n];
  CHECK(gpuMemcpy(order, map.order().data(), sizeof(order), gpuMemcpyDeviceToHost));

  int consumed = 0;
  for (int p = 0; p < 3; ++p) {
    const auto& layout = data[p].layout;
    const auto& e = expected[p];
    assert(layout.first_bin == e.first_bin && layout.num_cells == 13 * e.planes);
    assert(layout.owned.global_offset == consumed);
    assert(layout.owned.local_end == e.ends[0] && layout.num_owned() == e.ends[0]);
    assert(layout.inner_left.local_end == e.ends[1]);
    assert(layout.inner_right.local_end == e.ends[2]);
    assert(layout.outer_left.local_end == e.ends[3]);
    assert(layout.outer_right.local_end == e.ends[4] && layout.num_local() == e.ends[4]);
    for (int i = 0; i < layout.num_local(); ++i) {
      const int slot = layout.source_index(i);
      assert(slot >= 0 && slot < n && order[slot] == e.ids[i]);
    }
    consumed += layout.num_owned();
  }
  assert(consumed == n);
}

int main()
{
  CHECK(gpuSetDevice(0));
  gpuStream_t stream;
  CHECK(gpuStreamCreate(&stream));
  PartitionMap x, y;
  x.reserve(n);
  y.reserve(n);
  PartitionData atoms_x[3], atoms_y[3];
  atoms_x[0].stream = atoms_y[0].stream = stream;

  const int bins[] = {13, 13, 1};
  Box box{};
  box.cpu_h[0] = box.thickness_x = 13;
  box.cpu_h[4] = box.thickness_y = 13;
  box.cpu_h[8] = box.thickness_z = 1;
  box.cpu_h[9] = box.cpu_h[13] = 1.0 / 13;
  box.cpu_h[17] = 1;
  box.pbc_z = 0;

  const double xyz[3 * n] = {
    12.5, 4.5, 7.5, 9.5, 5.5, 8.5, 11.5, 6.5, 4.5, 8.5, 0.5, 3.5, 12.5, 7.5, 9.5, 2.5};
  GPU_Vector<double> position(3 * n);
  position.copy_from_host(xyz);

  x.build(SlabGrid(bins, 0, 3, 1.0), 1, 2, box, n, position, atoms_x);
  y.build(SlabGrid(bins, 1, 3, 1.0), 0, 1, box, n, position, atoms_y);
  const Expected first[] = {
    {11, 8, {0, 1, 2, 3, 4}, {0, 1, 6, 4}},
    {2, 8, {4, 4, 5, 5, 6}, {1, 4, 7, 2, 5, 3}},
    {6, 9, {4, 5, 5, 6, 6}, {5, 3, 6, 0, 2, 7}}};
  check(x, atoms_x, first);

  const int larger[] = {16, 13, 1};
  box.cpu_h[0] = box.thickness_x = 16;
  box.cpu_h[9] = 1.0 / 16;
  const double moved[n] = {0.5, 4.5, 7.5, 9.5, 5.5, 8.5, 15.5, 6.5};
  position.copy_from_host(moved, n);
  x.build(SlabGrid(larger, 0, 3, 1.0), 1, 2, box, n, position, atoms_x);
  const Expected second[] = {
    {14, 9, {2, 3, 4, 4, 5}, {0, 1, 6, 4, 7}},
    {3, 9, {5, 6, 6, 6, 6}, {4, 7, 2, 5, 3, 1}},
    {8, 10, {1, 2, 3, 4, 4}, {6, 3, 0, 5}}};
  check(x, atoms_x, second);

  const Expected other[] = {
    {12, 6, {3, 3, 3, 4, 5}, {2, 7, 3, 4, 0}},
    {3, 6, {2, 2, 2, 3, 4}, {0, 5, 3, 1}},
    {7, 7, {3, 3, 3, 4, 5}, {1, 6, 4, 5, 2}}};
  check(y, atoms_y, other);
  CHECK(gpuStreamDestroy(stream));
  std::printf("Atom partitioner: PASS (slab activation, grid growth, independent maps).\n");
}
