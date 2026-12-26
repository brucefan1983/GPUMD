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

class Box
{
public:
  int pbc_x = 1;    // pbc_x = 1 means periodic in the x-direction
  int pbc_y = 1;    // pbc_y = 1 means periodic in the y-direction
  int pbc_z = 1;    // pbc_z = 1 means periodic in the z-direction
  double cpu_h[18]; // the box data
  float float_h[18];
  double thickness_x = 0.0;           // thickness perpendicular to (b x c)
  double thickness_y = 0.0;           // thickness perpendicular to (c x a)
  double thickness_z = 0.0;           // thickness perpendicular to (a x b)
  double get_area(const int d) const; // get the area of one face
  double get_volume(void) const;      // get the volume of the box
  // Get the length of cell vector d.
  double get_cell_vector_length(const int d) const;
  // Update the inverse matrix, float copy, and orthogonality flag.
  void get_inverse(void);
  void get_num_bins(const double rc, int num_bins[]);
  bool is_small_box(const double cutoff) const;
  int get_max_image_neighbors(int atoms, double rc, int num_cells[3]) const;
  bool is_orthogonal = false;
};

inline __device__ bool wrap_fractional(double& s, int periodic, int* image, int index)
{
  if (!periodic || !isfinite(s)) {
    return false;
  }
  double shift;
  if (s < 0.0) {
    shift = floor(s);
    s -= shift;
  } else if (s > 1.0) {
    const double upper = ceil(s);
    shift = upper - 1.0;
    s = (s - upper) + 1.0;
  } else {
    return false;
  }
  if (image != nullptr) {
    image[index] = static_cast<int>(image[index] + shift);
  }
  return true;
}

inline __device__ void wrap_position(
  const Box& box,
  int n,
  int N,
  const double* position,
  double* output,
  bool transform_all,
  int* image = nullptr)
{
  const double x = position[n];
  const double y = position[n + N];
  const double z = position[n + 2 * N];
  double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
  double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
  double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
  const bool wrapped_x = wrap_fractional(sx, box.pbc_x, image, n);
  const bool wrapped_y = wrap_fractional(sy, box.pbc_y, image, n + N);
  const bool wrapped_z = wrap_fractional(sz, box.pbc_z, image, n + 2 * N);
  if (transform_all || wrapped_x || wrapped_y || wrapped_z) {
    output[n] = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
    output[n + N] = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
    output[n + 2 * N] = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
  } else if (position != output) {
    output[n] = x;
    output[n + N] = y;
    output[n + 2 * N] = z;
  }
}

inline __host__ __device__ void apply_mic(const Box& box, double& x12, double& y12, double& z12)
{
  if (box.is_orthogonal) {
    double Lx = box.cpu_h[0];
    double Ly = box.cpu_h[4];
    double Lz = box.cpu_h[8];

    if (box.pbc_x == 1) {
      if (x12 < -Lx * 0.5) {
        x12 += Lx;
      } else if (x12 > +Lx * 0.5) {
        x12 -= Lx;
      }
    }

    if (box.pbc_y == 1) {
      if (y12 < -Ly * 0.5) {
        y12 += Ly;
      } else if (y12 > +Ly * 0.5) {
        y12 -= Ly;
      }
    }

    if (box.pbc_z == 1) {
      if (z12 < -Lz * 0.5) {
        z12 += Lz;
      } else if (z12 > +Lz * 0.5) {
        z12 -= Lz;
      }
    }
  } else {
    double sx12 = box.cpu_h[9] * x12 + box.cpu_h[10] * y12 + box.cpu_h[11] * z12;
    double sy12 = box.cpu_h[12] * x12 + box.cpu_h[13] * y12 + box.cpu_h[14] * z12;
    double sz12 = box.cpu_h[15] * x12 + box.cpu_h[16] * y12 + box.cpu_h[17] * z12;
    if (box.pbc_x == 1)
      sx12 -= nearbyint(sx12);
    if (box.pbc_y == 1)
      sy12 -= nearbyint(sy12);
    if (box.pbc_z == 1)
      sz12 -= nearbyint(sz12);
    x12 = box.cpu_h[0] * sx12 + box.cpu_h[1] * sy12 + box.cpu_h[2] * sz12;
    y12 = box.cpu_h[3] * sx12 + box.cpu_h[4] * sy12 + box.cpu_h[5] * sz12;
    z12 = box.cpu_h[6] * sx12 + box.cpu_h[7] * sy12 + box.cpu_h[8] * sz12;
  }
}

inline __device__ void apply_mic_and_cast_to_float(
  const Box& box,
  double dx,
  double dy,
  double dz,
  float& dx_float,
  float& dy_float,
  float& dz_float)
{
  apply_mic(box, dx, dy, dz);
  dx_float = static_cast<float>(dx);
  dy_float = static_cast<float>(dy);
  dz_float = static_cast<float>(dz);
}

inline __host__ __device__ void
apply_mic_for_neighbor(const Box& box, float& x12, float& y12, float& z12)
{
  if (box.is_orthogonal) {
    float Lx2 = box.float_h[0] * 0.5f;
    float Ly2 = box.float_h[4] * 0.5f;
    float Lz2 = box.float_h[8] * 0.5f;

    if (box.pbc_x == 1) {
      if (x12 < -Lx2) {
        x12 += box.float_h[0];
      } else if (x12 > +Lx2) {
        x12 -= box.float_h[0];
      }
    }

    if (box.pbc_y == 1) {
      if (y12 < -Ly2) {
        y12 += box.float_h[4];
      } else if (y12 > +Ly2) {
        y12 -= box.float_h[4];
      }
    }

    if (box.pbc_z == 1) {
      if (z12 < -Lz2) {
        z12 += box.float_h[8];
      } else if (z12 > +Lz2) {
        z12 -= box.float_h[8];
      }
    }
  } else {
    float sx12 = box.float_h[9] * x12 + box.float_h[10] * y12 + box.float_h[11] * z12;
    float sy12 = box.float_h[12] * x12 + box.float_h[13] * y12 + box.float_h[14] * z12;
    float sz12 = box.float_h[15] * x12 + box.float_h[16] * y12 + box.float_h[17] * z12;
    if (box.pbc_x == 1)
      sx12 -= nearbyint(sx12);
    if (box.pbc_y == 1)
      sy12 -= nearbyint(sy12);
    if (box.pbc_z == 1)
      sz12 -= nearbyint(sz12);
    x12 = box.float_h[0] * sx12 + box.float_h[1] * sy12 + box.float_h[2] * sz12;
    y12 = box.float_h[3] * sx12 + box.float_h[4] * sy12 + box.float_h[5] * sz12;
    z12 = box.float_h[6] * sx12 + box.float_h[7] * sy12 + box.float_h[8] * sz12;
  }
}

struct Expanded_Box {
  int num_cells[3];
  double h[18];
  int max_neighbors;
  enum Status { Valid, InvalidImages, InvalidBox, InvalidInverse };
  Status initialize(const Box& box, double rc, int atoms);
};

inline __device__ void apply_mic_and_cast_to_float(
  const Box& box,
  const Expanded_Box& ebox,
  double dx,
  double dy,
  double dz,
  float& dx_float,
  float& dy_float,
  float& dz_float)
{
  double sx = ebox.h[9] * dx + ebox.h[10] * dy + ebox.h[11] * dz;
  double sy = ebox.h[12] * dx + ebox.h[13] * dy + ebox.h[14] * dz;
  double sz = ebox.h[15] * dx + ebox.h[16] * dy + ebox.h[17] * dz;
  if (box.pbc_x == 1)
    sx -= nearbyint(sx);
  if (box.pbc_y == 1)
    sy -= nearbyint(sy);
  if (box.pbc_z == 1)
    sz -= nearbyint(sz);
  dx_float = ebox.h[0] * sx + ebox.h[1] * sy + ebox.h[2] * sz;
  dy_float = ebox.h[3] * sx + ebox.h[4] * sy + ebox.h[5] * sz;
  dz_float = ebox.h[6] * sx + ebox.h[7] * sy + ebox.h[8] * sz;
}
