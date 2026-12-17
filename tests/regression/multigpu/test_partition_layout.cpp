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

// Zheyong Fan: host checks for the NEP slab decomposition.
#include "force/partition/layout.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <type_traits>
#include <vector>

#ifdef NDEBUG
#error "Run the partition checks with assertions enabled."
#endif

static_assert(
  std::is_trivially_copyable<PartitionLayout>::value, "Layout is passed to GPU kernels");

static void check_direction()
{
  const int xyz[] = {23, 23, 23};
  const int xz[] = {27, 21, 27};
  const int yz[] = {21, 24, 24};
  const int z[] = {20, 21, 22};
  const int first = SlabGrid(xyz, -1, 2, 1.0).direction();
  assert(first == 1);
  assert(SlabGrid(xz, -1, 2, 1.0).direction() == 0);
  assert(SlabGrid(yz, -1, 2, 1.0).direction() == 1);
  assert(SlabGrid(z, -1, 2, 1.0).direction() == 2);
  assert(SlabGrid(z, first, 2, 1.0).direction() == first);
  SlabGrid changing(-1, 2);
  changing.set_bins(xyz, 1.0);
  changing.set_bins(z, 2.5);
  assert(changing.cell_size() == 2.5);
  assert(changing.direction() == first && changing.num_bins()[2] == 22);
  const int large[] = {INT_MAX, 1, 1};
  const SlabGrid grid(large, 0, 16, 1.0);
  assert(grid.boundary(16) == INT_MAX);
  assert(grid.owner(INT_MAX - 1) == 15);
  const int too_many[] = {INT_MAX, 2, 1};
  assert(SlabGrid(too_many, 0, 16, 1.0).num_cells() == 0);
}

static void check_layout(int axis, int partitions, int bins, bool sparse, int depth)
{
  int shape[] = {2, 3, 5};
  shape[axis] = bins;
  const SlabGrid grid(shape, axis, partitions, 1.0);
  const int plane = shape[(axis + 1) % 3] * shape[(axis + 2) % 3];
  assert(grid.direction() == axis);
  assert(grid.num_cells() == plane * bins);
  assert(grid.min_width() == bins / partitions);

  std::vector<std::vector<int>> slots(bins);
  std::vector<int> prefix;
  int n = 0;
  for (int b = 0; b < bins; ++b) {
    for (int c = 0; c < plane; ++c) {
      prefix.push_back(n);
      const int count = sparse ? int(b == 0 && c == 0) : (b + c * 3) % 4;
      for (int k = 0; k < count; ++k)
        slots[b].push_back(n++);
    }
  }

  std::vector<int> owners(n);
  int end = 0;
  int remainder = 0;
  for (int p = 0; p < partitions; ++p) {
    const int begin = end;
    remainder += bins;
    end += remainder / partitions;
    remainder %= partitions;
    assert(grid.boundary(p) == begin && grid.boundary(p + 1) == end);
    for (int b = begin; b < end; ++b)
      assert(grid.owner(b) == p);

    const int halo = partitions == 1 ? 0 : 2 * depth;
    const int inner = partitions == 1 ? 0 : halo - 2;
    const auto layout = grid.layout(p, n, partitions == 1 ? nullptr : prefix.data(), inner, halo);
    const int width = std::min(bins, end - begin + 2 * halo);
    assert(layout.num_cells == width * plane);
    assert(layout.first_bin == (begin - halo + bins) % bins);
    for (int i = 0; i < width; ++i) {
      const int b = (begin - halo + i + bins) % bins;
      assert(PartitionLayout::local_bin(b, layout.first_bin, bins) == i);
    }

    int local = 0;
    std::vector<int> seen(n);
    const int from[] = {begin, begin - inner, end, begin - halo, end + inner};
    const int to[] = {end, begin, end + inner, begin - inner, begin - halo + width};
    const PartitionLayout::Slice slices[] = {
      layout.owned, layout.inner_left, layout.inner_right, layout.outer_left, layout.outer_right};
    for (int i = 0; i < 5; ++i) {
      for (int b = from[i]; b < to[i]; ++b) {
        for (int slot : slots[(b + bins) % bins]) {
          assert(local < slices[i].local_end);
          assert(layout.source_index(local) == slot);
          assert(local + slices[i].global_offset == slot);
          assert(!seen[slot]);
          seen[slot] = 1;
          if (i == 0)
            ++owners[slot];
          ++local;
        }
      }
      assert(local == slices[i].local_end);
    }
    assert(local <= n);
  }
  for (int count : owners)
    assert(count == 1);
}

int main()
{
  check_direction();
  int grids = 0;
  for (int axis = 0; axis < 3; ++axis) {
    for (int p = 1; p <= 16; ++p) {
      for (int depth : {1, 2, 3, 4, 5}) {
        for (bool sparse : {false, true}) {
          if (p > 1) {
            check_layout(axis, p, 4 * depth * p - 1, sparse, depth);
            ++grids;
          }
          for (int r = 0; r < p; ++r) {
            check_layout(axis, p, p == 1 ? 1 : (4 * depth + 2) * p + r, sparse, depth);
            ++grids;
          }
        }
      }
    }
  }
  std::printf("Partition layout: PASS (%d grids, P=1..16).\n", grids);
}
