#pragma once

#include "model/box.cuh"
#include "multigpu/multigpu.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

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
