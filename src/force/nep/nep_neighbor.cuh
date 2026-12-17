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
#include "force/neighbor.cuh"
#include <algorithm>
#include <cmath>

struct NEP_Neighbor_Error {
  enum Kind { Radial = 1, Angular, Position };
  int kind, atom, count, capacity;

  __device__ void record(Kind type, int n, int actual, int limit)
  {
    if (atomicCAS(&kind, 0, static_cast<int>(type)) == 0) {
      atom = n;
      count = actual;
      capacity = limit;
    }
  }

  __device__ void check_counts(int n, int radial, int angular, int max_radial, int max_angular)
  {
    if (radial > max_radial) {
      record(Radial, n, radial, max_radial);
    } else if (angular > max_angular) {
      record(Angular, n, angular, max_angular);
    }
  }

  void check(int gpu = -1) const
  {
    if (!kind) {
      return;
    }
    if (kind == INT_MAX) {
      report_neighbor_error("Non-finite position in cell list.");
    }
    if (gpu >= 0) {
      fprintf(stderr, "NEP partition %d (local atom index):\n", gpu);
    }
    char message[200];
    if (kind == Position) {
      snprintf(message, sizeof(message), "Non-finite position for atom %d.", atom);
    } else {
      snprintf(
        message,
        sizeof(message),
        "NEP %s neighbor count for atom %d is %d, exceeding the model limit of %d.",
        kind == Radial ? "radial" : "angular",
        atom,
        count,
        capacity);
    }
    report_neighbor_error(message);
  }
};

inline void check_nep_neighbors(GPU_Vector<NEP_Neighbor_Error>& error)
{
  NEP_Neighbor_Error result;
  error.copy_to_host(&result);
  result.check();
}

inline int get_nep_image_count(
  int atoms, double rc, const Box& box, int* num_cells, bool limit_thickness = true)
{
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  long long images = atoms;
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / box.get_area(d);
    if (limit_thickness && thickness > 10 * rc) {
      report_neighbor_error("NEP small box has a direction longer than 10 radial cutoffs. "
                            "Please increase the short periodic direction(s).");
    }
    const double cells = periodic[d] ? std::ceil(2.0 * rc / thickness) : 1;
    if (!(cells >= 1 && cells <= INT_MAX)) {
      report_neighbor_error("Invalid NEP small-box image count.");
    }
    num_cells[d] = static_cast<int>(cells);
    images *= num_cells[d];
    if (images - 1 > INT_MAX) {
      report_neighbor_error("NEP small-box neighbor count exceeds the integer index range.");
    }
  }
  return static_cast<int>(images - 1);
}

inline size_t get_nep_plane_size(int atoms, int radial, int angular)
{
  const size_t size = static_cast<size_t>(atoms) * std::max(radial, angular);
  if (size > INT_MAX) {
    report_neighbor_error("Small-box NEP neighbor lists exceed the supported index range.");
  }
  return size;
}

struct NEP_Expanded_Box {
  int num_cells[3];
  float h[18];
};

inline bool get_nep_expanded_box(int N, const double rc, const Box& box, NEP_Expanded_Box& ebox)
{
  const bool is_small_box = box.is_small_box(rc + NEIGHBOR_SKIN);
  if (is_small_box) {
    get_nep_image_count(N, rc, box, ebox.num_cells);

    for (int d = 0; d < 3; ++d) {
      for (int i = d; i < 9; i += 3) {
        ebox.h[i] = box.cpu_h[i] * ebox.num_cells[d];
      }
    }

    ebox.h[9] = ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7];
    ebox.h[10] = ebox.h[2] * ebox.h[7] - ebox.h[1] * ebox.h[8];
    ebox.h[11] = ebox.h[1] * ebox.h[5] - ebox.h[2] * ebox.h[4];
    ebox.h[12] = ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8];
    ebox.h[13] = ebox.h[0] * ebox.h[8] - ebox.h[2] * ebox.h[6];
    ebox.h[14] = ebox.h[2] * ebox.h[3] - ebox.h[0] * ebox.h[5];
    ebox.h[15] = ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6];
    ebox.h[16] = ebox.h[1] * ebox.h[6] - ebox.h[0] * ebox.h[7];
    ebox.h[17] = ebox.h[0] * ebox.h[4] - ebox.h[1] * ebox.h[3];
    double det = ebox.h[0] * (ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7]) +
                 ebox.h[1] * (ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8]) +
                 ebox.h[2] * (ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6]);
    for (int n = 9; n < 18; n++) {
      ebox.h[n] /= det;
    }
  }

  return is_small_box;
}

inline __device__ void apply_nep_mic_small_box(
  const Box& box, const NEP_Expanded_Box& ebox, float& x12, float& y12, float& z12)
{
  float sx12 = ebox.h[9] * x12 + ebox.h[10] * y12 + ebox.h[11] * z12;
  float sy12 = ebox.h[12] * x12 + ebox.h[13] * y12 + ebox.h[14] * z12;
  float sz12 = ebox.h[15] * x12 + ebox.h[16] * y12 + ebox.h[17] * z12;
  if (box.pbc_x == 1)
    sx12 -= nearbyint(sx12);
  if (box.pbc_y == 1)
    sy12 -= nearbyint(sy12);
  if (box.pbc_z == 1)
    sz12 -= nearbyint(sz12);
  x12 = ebox.h[0] * sx12 + ebox.h[1] * sy12 + ebox.h[2] * sz12;
  y12 = ebox.h[3] * sx12 + ebox.h[4] * sy12 + ebox.h[5] * sz12;
  z12 = ebox.h[6] * sx12 + ebox.h[7] * sy12 + ebox.h[8] * sz12;
}
