#pragma once

#include "model/box.cuh"
#include "multigpu/multigpu.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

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

class Structure_Sample
{
public:
  Structure_Sample(MultiGPU& gpu, const Box& box, double cutoff)
  {
    gpu.gather(&Atom::position_per_atom, position);
    const int n = gpu.number_of_atoms();
    const int direction = gpu.partition_direction();
    const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
    periodic = pbc[direction];
    const double* h = box.cpu_h + 9 + 3 * direction;
    radius = cutoff * box.get_area(direction) / box.get_volume() +
             16.0 * std::numeric_limits<float>::epsilon();
    fraction.resize(n);
    owner.resize(n);
    for (int p = 0; p < gpu.number_of_partitions(); ++p) {
      lower[p] = INFINITY;
      upper[p] = -INFINITY;
      const double center = (p + 0.5) / gpu.number_of_partitions();
      for (int id : gpu.partition(p).cpu_global_id) {
        owner[id] = p;
        double f = h[0] * position[id] + h[1] * position[id + size_t(n)] +
                   h[2] * position[id + 2 * size_t(n)];
        if (periodic)
          f -= std::nearbyint(f - center);
        fraction[id] = f;
        lower[p] = std::min(lower[p], f);
        upper[p] = std::max(upper[p], f);
      }
    }
  }

  std::vector<double> position, fraction;
  std::vector<int> owner;
  double lower[MultiGPU::max_partitions], upper[MultiGPU::max_partitions];
  bool periodic;
  double radius;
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
