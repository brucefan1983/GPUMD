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
#include "model/box.cuh"
#include <cmath>

constexpr double NEIGHBOR_SKIN = 1.0;

inline double get_buffered_cell_size(double radius)
{
  return 0.5 * std::nextafter(static_cast<float>(radius), INFINITY);
}

inline float get_buffered_cutoff_square(double radius)
{
  return std::nextafter(static_cast<float>(radius * radius), INFINITY);
}

struct BoxDeformation {
  double matrix[9];

  double displacement_limit(const Box& box, const Box& reference, double radius, double skin)
  {
    double distortion_squared = 0.0;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        double value = 0.0;
        for (int k = 0; k < 3; ++k) {
          value += (box.cpu_h[row * 3 + k] - reference.cpu_h[row * 3 + k]) *
                   reference.cpu_h[9 + k * 3 + col];
        }
        matrix[row * 3 + col] = value;
        distortion_squared += value * value;
      }
    }
    return 0.5 * (skin - radius * std::sqrt(distortion_squared));
  }

  __device__ void subtract(double x, double y, double z, double& dx, double& dy, double& dz) const
  {
    dx -= matrix[0] * x + matrix[1] * y + matrix[2] * z;
    dy -= matrix[3] * x + matrix[4] * y + matrix[5] * z;
    dz -= matrix[6] * x + matrix[7] * y + matrix[8] * z;
  }
};
