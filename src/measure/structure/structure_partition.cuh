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

struct Structure_Cells {
  GPU_Exclusive_Scan scan;
  GPU_Vector<int> counts, offsets, contents;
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
  GPU_Vector<double> position;
  GPU_Vector<int> type, centers;
  Structure_Cells cells;
  std::vector<int> id, owned;

  double cutoff = -1;
  void prepare(const Structure_Sample& sample, const Atom& atom, int p, double radius)
  {
    id.clear();
    owned.clear();
    const size_t n = atom.number_of_atoms;
    const double center = 0.5 * (sample.lower[p] + sample.upper[p]);
    const double width = 0.5 * (sample.upper[p] - sample.lower[p]) + radius;
    for (size_t i = 0; i < n; ++i) {
      if (sample.owner[i] == p) {
        owned.push_back(id.size());
      } else {
        double d = sample.fraction[i] - center;
        d -= std::nearbyint(d);
        if (std::abs(d) > width)
          continue;
      }
      id.push_back(i);
    }
    const size_t size = id.size();
    std::vector<double> xyz(3 * size);
    std::vector<int> types(size);
    for (size_t i = 0; i < size; ++i) {
      types[i] = atom.cpu_type[id[i]];
      for (int d = 0; d < 3; ++d) {
        xyz[i + d * size] = sample.position[id[i] + d * n];
      }
    }
    position.resize_reuse(xyz.size());
    position.copy_from_host(xyz.data());
    type.resize_reuse(size);
    type.copy_from_host(types.data());
    centers.resize_reuse(owned.size());
    centers.copy_from_host(owned.data());
  }
};

template <typename T>
void add_structure_counts(GPU_Vector<T>& gpu, std::vector<T>& counts)
{
  std::vector<T> local(counts.size());
  gpu.copy_to_host(local.data());
  for (size_t i = 0; i < counts.size(); ++i) {
    counts[i] += local[i];
  }
}
