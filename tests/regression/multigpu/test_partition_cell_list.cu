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

// Zheyong Fan: single-device checks for global and local partition cell lists.
#include "force/partition/cell_list.cuh"
#include "model/box.cuh"
#include "utilities/gpu_scan.cuh"
#include <cassert>
#include <cstdio>

#ifdef NDEBUG
#error "Run the partition checks with assertions enabled."
#endif

static void check(PartitionCellList& cells, int num_cells, int n, const int* expected)
{
  int count[512], prefix[512], ids[8];
  cells.count.copy_to_host(count, num_cells);
  cells.prefix.copy_to_host(prefix, num_cells);
  if (n > 0)
    cells.contents.copy_to_host(ids, n);

  bool seen[8] = {};
  int offset = 0;
  for (int c = 0; c < num_cells; ++c) {
    assert(prefix[c] == offset);
    for (int i = 0; i < n; ++i)
      if (expected[i] == c)
        ++offset;
    assert(count[c] == offset - prefix[c]);
    for (int j = prefix[c]; j < offset; ++j) {
      const int i = ids[j];
      assert(i >= 0 && i < n && !seen[i] && expected[i] == c);
      seen[i] = true;
    }
  }
  assert(offset == n);
}

int main()
{
  CHECK(gpuSetDevice(0));
  const int bins[] = {4, 8, 16};
  const double cell_size = 2.0;
  Box box{};
  box.cpu_h[0] = box.thickness_x = 8.0;
  box.cpu_h[4] = box.thickness_y = 16.0;
  box.cpu_h[8] = box.thickness_z = 32.0;
  box.cpu_h[9] = 1.0 / box.thickness_x;
  box.cpu_h[13] = 1.0 / box.thickness_y;
  box.cpu_h[17] = 1.0 / box.thickness_z;

  const double xyz[3][11] = {
    {2.0 - 1.0 / (1 << 30), 7.5, -0.5, 0.5, 0.5, 6.5, 0.5, 8589934592.0 + 2.5},
    {0.5, 15.5, 0.5, -0.5, 0.5, 14.5, 15.5, 4.5 - 8589934592.0},
    {0.5, 31.5, 0.5, 0.5, -0.5, 30.5, 31.5, 6.5}};
  GPU_Vector<double> position(3 * 11);
  for (int d = 0; d < 3; ++d)
    position.copy_from_host(xyz[d], 11, d * 11);

  const int global_ids[3][8] = {
    {0, 511, 384, 7, 120, 511, 127, 154},
    {0, 511, 3, 448, 60, 511, 508, 141},
    {0, 511, 3, 28, 480, 511, 508, 105}};
  const int local_ids[3][7] = {
    {128, 127, 0, 135, 248, 127, 255}, {64, 63, 67, 0, 124, 63, 60}, {32, 31, 35, 60, 0, 31, 28}};

  gpuStream_t stream;
  CHECK(gpuStreamCreate(&stream));
  GPU_Exclusive_Scan scan;
  PartitionCellList global, local;
  global.reserve(8, 8);
  for (int d = 0; d < 3; ++d) {
    global.build(stream, scan, d, 0, 512, cell_size, bins, box, 8, position);
    const int plane = 512 / bins[d];
    for (int n : {3, 7, 4, 0}) {
      const int num_cells = (n == 7 ? 3 : 2) * plane;
      local.build(stream, scan, d, bins[d] - 1, num_cells, cell_size, bins, box, n, position);
      CHECK(gpuStreamSynchronize(stream));
      check(local, num_cells, n, local_ids[d]);
    }
    check(global, 512, 8, global_ids[d]);
  }
  CHECK(gpuStreamDestroy(stream));
  std::printf("Partition cell lists: PASS (three axes, periodic wrap, padded positions).\n");
}
