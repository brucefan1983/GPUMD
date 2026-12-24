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

int Box::get_max_image_neighbors(int atoms, double rc, int num_cells[3]) const
{
  if (atoms <= 0 || !(rc > 0) || !std::isfinite(rc))
    return -1;
  const int periodic[3] = {pbc_x, pbc_y, pbc_z};
  const double volume = get_volume();
  long long images = atoms;
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / get_area(d);
    if (!(thickness > 0) || !std::isfinite(thickness))
      return -1;
    const double cells = periodic[d] ? std::ceil(2.0 * rc / thickness) : 1;
    if (!(cells >= 1 && cells <= std::numeric_limits<int>::max()))
      return -1;
    num_cells[d] = static_cast<int>(cells);
    images *= num_cells[d];
    if (images - 1 > std::numeric_limits<int>::max())
      return -1;
  }
  return static_cast<int>(images - 1);
}

Expanded_Box::Status Expanded_Box::initialize(const Box& box, double rc, int atoms)
{
  max_neighbors = box.get_max_image_neighbors(atoms, rc, num_cells);
  if (max_neighbors < 0)
    return InvalidImages;
  for (int d = 0; d < 3; ++d) {
    for (int i = d; i < 9; i += 3)
      h[i] = box.cpu_h[i] * num_cells[d];
  }
  h[9] = h[4] * h[8] - h[5] * h[7];
  h[10] = h[2] * h[7] - h[1] * h[8];
  h[11] = h[1] * h[5] - h[2] * h[4];
  h[12] = h[5] * h[6] - h[3] * h[8];
  h[13] = h[0] * h[8] - h[2] * h[6];
  h[14] = h[2] * h[3] - h[0] * h[5];
  h[15] = h[3] * h[7] - h[4] * h[6];
  h[16] = h[1] * h[6] - h[0] * h[7];
  h[17] = h[0] * h[4] - h[1] * h[3];
  const double det = h[0] * (h[4] * h[8] - h[5] * h[7]) + h[1] * (h[5] * h[6] - h[3] * h[8]) +
                     h[2] * (h[3] * h[7] - h[4] * h[6]);
  if (!std::isfinite(det) || det == 0.0)
    return InvalidBox;
  for (int n = 9; n < 18; ++n) {
    h[n] /= det;
    if (!std::isfinite(h[n]))
      return InvalidInverse;
  }
  return Valid;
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

void Box::get_num_bins(const double rc, int num_bins[])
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
  int cells = 1;
  for (int d = 0; d < 3; ++d) {
    num_bins[d] = 1;
    if (periodic[d]) {
      const double count = floor(thickness[d] / rc);
      if (
        !(thickness[d] > 0.0) || !std::isfinite(count) ||
        count > std::numeric_limits<int>::max() / cells) {
        PRINT_INPUT_ERROR("Periodic box thickness and cell width must give a valid cell count.");
      }
      num_bins[d] = count < 1.0 ? 1 : static_cast<int>(count);
      cells *= num_bins[d];
    }
  }
}
