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

#pragma once

#include "atom.cuh"
#include "force/force_domain.cuh"
#include "force/neighbor.cuh"
#include "group.cuh"
#include "utilities/gpu_scan.cuh"
#include <memory>

struct Pair_Search {
  Candidate_List list;
  const int *counts, *offsets, *contents;
  int nx, ny, nz;
  double inverse_width;
};

struct Pair_Row {
  int x, y, z, i, j, k, ix, iy, ex, ey, ez;
  int pos = 0, end = 0;

  __device__ Pair_Row(const Pair_Search& grid, const Box& box, double rx, double ry, double rz)
  {
    if (grid.list.NN)
      return;
    int cell;
    find_cell_id(box, rx, ry, rz, grid.inverse_width, grid.nx, grid.ny, grid.nz, x, y, z, cell);
    get_neighbor_cell_offset_range(box.pbc_x, grid.nx, ix, ex);
    get_neighbor_cell_offset_range(box.pbc_y, grid.ny, iy, ey);
    get_neighbor_cell_offset_range(box.pbc_z, grid.nz, k, ez);
    i = ix;
    j = iy;
  }

  __device__ int next(const Pair_Search& grid, int center)
  {
    if (grid.list.NN)
      return pos < grid.list.NN[center] ? grid.list.NL[center + grid.list.stride * pos++] : -1;
    while (pos == end) {
      if (k == ez)
        return -1;
      const int cell = get_neighbor_cell_index(x, i, grid.nx) +
                       grid.nx * (get_neighbor_cell_index(y, j, grid.ny) +
                                  grid.ny * get_neighbor_cell_index(z, k, grid.nz));
      pos = grid.offsets[cell];
      end = pos + grid.counts[cell];
      if (++i == ex) {
        i = ix;
        if (++j == ey) {
          j = iy;
          ++k;
        }
      }
    }
    return grid.contents[pos++];
  }
};

static __device__ bool comes_before(double d1, int i, double d2, int j, const int* global_id)
{
  if (d1 != d2)
    return d1 < d2;
  return global_id ? global_id[i] < global_id[j] : i < j;
}

struct Structure_Cells {
  Candidate_List candidates{};
  const int* global_id = nullptr;
  Pair_Search pairs(double cutoff, Box& box, const GPU_Vector<double>& position);
  GPU_Exclusive_Scan scan;
  GPU_Vector<int> counts, offsets, contents, status;
  const double* source = nullptr;
  double cell_width = 0;
  int atoms = 0;
  int shape[3] = {};
  static void checked_grid(Box& box, double cutoff, int num_atoms, int bins[3], const char* name);
  void build(
    int n,
    double width,
    const int* bins,
    Box& box,
    const GPU_Vector<double>& position,
    gpuStream_t stream = nullptr);
  void neighbors(
    int n,
    double cutoff,
    Box& box,
    const GPU_Vector<double>& position,
    GPU_Vector<int>& NN,
    GPU_Vector<int>& NL);
};

struct Structure_Partition {
  GPU_Vector<double> histogram;
  Structure_Cells cells;
  const std::vector<int>* global_ids = nullptr;
  const std::vector<Group>* groups = nullptr;
  std::vector<double> host;

  GPU_Vector<double>& prepare_histogram(size_t size)
  {
    if (histogram.size() != size)
      histogram.resize_reuse(size);
    histogram.fill(0.0);
    return histogram;
  }
};

template <typename T>
void add_structure_counts(
  GPU_Vector<T>& gpu, std::vector<T>& counts, std::vector<T>* buffer, bool add = true)
{
  if (!add) {
    gpu.copy_to_host(counts.data());
    return;
  }
  auto& local = *buffer;
  if (local.size() < counts.size())
    local.resize(counts.size());
  gpu.copy_to_host(local.data());
  for (size_t i = 0; i < counts.size(); ++i) {
    counts[i] += local[i];
  }
}

struct Structure_Data {
  enum Layout { Histogram, Indexed };
  const GPU_Vector<int>& type;
  const GPU_Vector<double>& position;
  Structure_Cells& cells;
  int count;
  const int* centers;
  Structure_Partition* part = nullptr;

  GPU_Vector<double>& histogram(GPU_Vector<double>& single, size_t n) const
  {
    return part ? part->prepare_histogram(n) : single;
  }
  template <typename T>
  void collect(GPU_Vector<T>& buffer, std::vector<T>& counts, std::vector<T>& partial) const
  {
    add_structure_counts(buffer, counts, &partial, part != nullptr);
  }
  void collect(GPU_Vector<double>& buffer, std::vector<double>& counts) const;

  void
  collect_rows(const GPU_Vector<double>& buffer, std::vector<double>& values, size_t columns) const
  {
    if (buffer.size() != type.size() * columns)
      PRINT_INPUT_ERROR("Unexpected structure output size.");
    if (part) {
      const auto& ids = *part->global_ids;
      part->host.resize(ids.size() * columns);
      buffer.copy_to_host(part->host.data(), part->host.size());
      for (size_t i = 0; i < ids.size(); ++i)
        std::copy_n(
          part->host.data() + i * columns, columns, values.data() + size_t(ids[i]) * columns);
      return;
    }
    buffer.copy_to_host(values.data());
  }

  void select(const std::vector<Group>& groups, int method, int group)
  {
    if (method < 0)
      return;
    const auto& g = (part ? *part->groups : groups)[method];
    count = g.cpu_size[group];
    centers = count ? g.contents.data() + g.cpu_size_sum[group] : nullptr;
  }
};

inline void Structure_Data::collect(GPU_Vector<double>& buffer, std::vector<double>& counts) const
{
  if (part)
    add_structure_counts(buffer, counts, &part->host);
}

struct Spatial_Search {
  std::unique_ptr<Structure_Cells> cells;
  std::vector<Structure_Partition> parts;
  void begin();
  Structure_Data data(const Atom& atom, bool bead);
};
