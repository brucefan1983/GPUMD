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

/*----------------------------------------------------------------------------80
The class defining the simulation box.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <cstring>
#include <limits>

static double get_area_one_direction(const double* a, const double* b)
{
  double s1 = a[1] * b[2] - a[2] * b[1];
  double s2 = a[2] * b[0] - a[0] * b[2];
  double s3 = a[0] * b[1] - a[1] * b[0];
  return sqrt(s1 * s1 + s2 * s2 + s3 * s3);
}

double Box::get_area(const int d) const
{
  double area;
  double a[3] = {cpu_h[0], cpu_h[3], cpu_h[6]};
  double b[3] = {cpu_h[1], cpu_h[4], cpu_h[7]};
  double c[3] = {cpu_h[2], cpu_h[5], cpu_h[8]};
  if (d == 0) {
    area = get_area_one_direction(b, c);
  } else if (d == 1) {
    area = get_area_one_direction(c, a);
  } else {
    area = get_area_one_direction(a, b);
  }
  return area;
}

double Box::get_cell_vector_length(const int d) const
{
  return sqrt(cpu_h[d] * cpu_h[d] + cpu_h[3 + d] * cpu_h[3 + d] + cpu_h[6 + d] * cpu_h[6 + d]);
}

double Box::get_volume(void) const
{
  double volume;
  volume = std::abs(
    cpu_h[0] * (cpu_h[4] * cpu_h[8] - cpu_h[5] * cpu_h[7]) +
    cpu_h[1] * (cpu_h[5] * cpu_h[6] - cpu_h[3] * cpu_h[8]) +
    cpu_h[2] * (cpu_h[3] * cpu_h[7] - cpu_h[4] * cpu_h[6]));
  return volume;
}

bool Box::is_small_box(const double cutoff) const
{
  const double volume = get_volume();
  return (pbc_x && volume / get_area(0) <= 2.0 * cutoff) ||
         (pbc_y && volume / get_area(1) <= 2.0 * cutoff) ||
         (pbc_z && volume / get_area(2) <= 2.0 * cutoff);
}

void Box::get_inverse(void)
{
  is_orthogonal = cpu_h[1] == 0 && cpu_h[2] == 0 && cpu_h[3] == 0 && cpu_h[5] == 0 &&
                  cpu_h[6] == 0 && cpu_h[7] == 0;
  if (is_orthogonal && (cpu_h[0] <= 0.0 || cpu_h[4] <= 0.0 || cpu_h[8] <= 0.0)) {
    PRINT_INPUT_ERROR("Orthogonal box lengths must be positive.");
  }

  double det;
  cpu_h[9] = cpu_h[4] * cpu_h[8] - cpu_h[5] * cpu_h[7];
  cpu_h[10] = cpu_h[2] * cpu_h[7] - cpu_h[1] * cpu_h[8];
  cpu_h[11] = cpu_h[1] * cpu_h[5] - cpu_h[2] * cpu_h[4];
  cpu_h[12] = cpu_h[5] * cpu_h[6] - cpu_h[3] * cpu_h[8];
  cpu_h[13] = cpu_h[0] * cpu_h[8] - cpu_h[2] * cpu_h[6];
  cpu_h[14] = cpu_h[2] * cpu_h[3] - cpu_h[0] * cpu_h[5];
  cpu_h[15] = cpu_h[3] * cpu_h[7] - cpu_h[4] * cpu_h[6];
  cpu_h[16] = cpu_h[1] * cpu_h[6] - cpu_h[0] * cpu_h[7];
  cpu_h[17] = cpu_h[0] * cpu_h[4] - cpu_h[1] * cpu_h[3];
  det = cpu_h[0] * (cpu_h[4] * cpu_h[8] - cpu_h[5] * cpu_h[7]) +
        cpu_h[1] * (cpu_h[5] * cpu_h[6] - cpu_h[3] * cpu_h[8]) +
        cpu_h[2] * (cpu_h[3] * cpu_h[7] - cpu_h[4] * cpu_h[6]);
  for (int n = 9; n < 18; n++) {
    cpu_h[n] /= det;
  }

  for (int d = 0; d < 18; ++d) {
    float_h[d] = cpu_h[d];
  }
}

int Box::get_num_cells(const int num_bins[])
{
  int cells = 1;
  for (int d = 0; d < 3; ++d) {
    if (num_bins[d] <= 0 || num_bins[d] > std::numeric_limits<int>::max() / cells) {
      PRINT_INPUT_ERROR("The number of cells must be positive and fit in an int.");
    }
    cells *= num_bins[d];
  }
  return cells;
}

bool Box::get_num_bins(const double rc, int num_bins[])
{
  if (!(rc > 0.0) || !std::isfinite(rc)) {
    PRINT_INPUT_ERROR("Cell width must be finite and positive.");
  }

  const double volume = get_volume();
  thickness_x = volume / get_area(0);
  thickness_y = volume / get_area(1);
  thickness_z = volume / get_area(2);
  const int periodic[] = {pbc_x, pbc_y, pbc_z};
  const double thickness[] = {thickness_x, thickness_y, thickness_z};
  bool use_ON2 = false;
  for (int d = 0; d < 3; ++d) {
    num_bins[d] = 1;
    if (periodic[d]) {
      const double count = floor(thickness[d] / rc);
      if (
        !(thickness[d] > 0.0) || !std::isfinite(count) || count > std::numeric_limits<int>::max()) {
        PRINT_INPUT_ERROR("Periodic box thickness and cell width must give a valid cell count.");
      }
      num_bins[d] = count < 1.0 ? 1 : static_cast<int>(count);
      if (num_bins[d] < 3) {
        use_ON2 = true;
      }
    }
  }
  return get_num_cells(num_bins) < 50 || use_ON2;
}
