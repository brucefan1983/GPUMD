#pragma once

#include "multigpu/structure_sample.cuh"

struct Structure_Cells {
  GPU_Exclusive_Scan scan;
  GPU_Vector<int> counts, offsets, contents;

  void resize(int n)
  {
    counts.resize(n);
    offsets.resize(n);
    contents.resize(n);
  }
};

struct Structure_Partition {
  GPU_Vector<double> position;
  GPU_Vector<int> type, centers;
  Structure_Cells cells;
  std::vector<int> id, owned;

  Structure_Partition(const Structure_Sample& sample, const Atom& atom, int p)
  {
    const size_t n = atom.number_of_atoms;
    const double center = 0.5 * (sample.lower[p] + sample.upper[p]);
    const double width = 0.5 * (sample.upper[p] - sample.lower[p]) + sample.radius;
    for (size_t i = 0; i < n; ++i) {
      if (sample.owner[i] == p) {
        owned.push_back(id.size());
      } else {
        double d = sample.fraction[i] - center;
        if (sample.periodic)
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
    position.resize(xyz.size());
    position.copy_from_host(xyz.data());
    type.resize(size);
    type.copy_from_host(types.data());
    centers.resize(owned.size());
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
