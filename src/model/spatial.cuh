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

#include "multigpu/structure_sample.cuh"
#include "utilities/gpu_scan.cuh"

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

struct Structure_Cells {
  Candidate_List candidates{};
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
  GPU_Vector<double> position, histogram;
  GPU_Vector<int> type, centers, subset;
  Structure_Cells cells;
  std::vector<int> id, owned, types, selected;
  std::vector<double> host;

  GPU_Vector<double>& prepare_histogram(size_t size)
  {
    if (histogram.size() != size)
      histogram.resize_reuse(size);
    histogram.fill(0.0);
    return histogram;
  }

  GPU_Vector<int>& select_centers(const std::vector<Group>& groups, int method, int group)
  {
    if (method < 0)
      return centers;
    selected.clear();
    for (int i : owned)
      if (groups[method].cpu_label[id[i]] == group)
        selected.push_back(i);
    if (subset.size() != selected.size())
      subset.resize_reuse(selected.size());
    if (!selected.empty())
      subset.copy_from_host(selected.data());
    return subset;
  }

  bool ready = false;
  void
  prepare(const Structure_Sample& sample, const Atom& atom, int p, int count, gpuStream_t stream)
  {
    id.clear();
    owned.clear();
    if (sample.lower[p] > sample.upper[p]) {
      position.resize_reuse(0);
      type.resize_reuse(0);
      centers.resize_reuse(0);
      ready = true;
      return;
    }
    owned.resize(count);
    const size_t n = atom.number_of_atoms;
    const double center = 0.5 * (sample.lower[p] + sample.upper[p]);
    const double width = 0.5 * (sample.upper[p] - sample.lower[p]) + sample.radius;
    for (size_t i = 0; i < n; ++i) {
      if (sample.owner[i] == p) {
        owned[sample.local[i]] = id.size();
      } else {
        double d = sample.fraction[i] - center;
        d -= std::nearbyint(d);
        if (std::abs(d) > width)
          continue;
      }
      id.push_back(i);
    }
    const size_t size = id.size();
    if (host.size() < 3 * size)
      host.resize(3 * size);
    types.resize(size);
    for (size_t i = 0; i < size; ++i) {
      types[i] = atom.cpu_type[id[i]];
      for (int d = 0; d < 3; ++d) {
        host[i + d * size] = sample.position[id[i] + d * n];
      }
    }
    if (type.size() != size) {
      position.resize_reuse(3 * size);
      type.resize_reuse(size);
    }
    position.copy_from_host_async(host.data(), stream);
    type.copy_from_host_async(types.data(), stream);
    if (centers.size() != owned.size())
      centers.resize_reuse(owned.size());
    centers.copy_from_host_async(owned.data(), stream);
    ready = true;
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
  Structure_Partition* part;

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

  void select(const std::vector<Group>& groups, int method, int group)
  {
    if (method < 0)
      return;
    if (part && !part->ready)
      PRINT_INPUT_ERROR("Group selection requires indexed structure data.");
    if (part) {
      auto& selected = part->select_centers(groups, method, group);
      count = selected.size();
      centers = selected.data();
    } else {
      const auto& g = groups[method];
      count = g.cpu_size[group];
      centers = count ? g.contents.data() + g.cpu_size_sum[group] : nullptr;
    }
  }
};

inline void Structure_Data::collect(GPU_Vector<double>& buffer, std::vector<double>& counts) const
{
  if (part)
    add_structure_counts(buffer, counts, &part->host);
}

struct Spatial_Search {
  std::unique_ptr<Structure_Cells> cells;
  Structure_Sample sample;
  std::vector<Structure_Partition> parts;
  bool ready = false;
  bool use_local = false;
  void begin(MultiGPU* gpu);
  bool needs_positions(MultiGPU* gpu, const Box& box, double cutoff, Structure_Data::Layout layout);
  Structure_Data data(
    MultiGPU* gpu,
    const Atom& atom,
    const Box& box,
    double cutoff,
    int p,
    bool bead = false,
    gpuStream_t stream = nullptr);
};
