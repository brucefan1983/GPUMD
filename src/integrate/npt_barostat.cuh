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
#include "ensemble.cuh"
#include "svr_utilities.cuh"

static void update_npt_box(
  const Ensemble& ensemble,
  Box& box,
  const double* pressure,
  double* mu,
  std::mt19937* rng = nullptr)
{
  const auto* coupling = ensemble.pressure_coupling;
  const auto* target = ensemble.target_pressure;
  const double volume = rng ? box.get_volume() : 0.0;
  if (ensemble.num_target_pressure_components == 1) {
    const double mean = (pressure[0] + pressure[1] + pressure[2]) * 0.3333333333333333;
    mu[0] = 1.0 - coupling[0] * (target[0] - mean);
    if (rng)
      mu[0] +=
        sqrt(0.666666666666667 * coupling[0] * K_B * ensemble.temperature / volume) * gasdev(*rng);
    box.cpu_h[0] *= mu[0];
    box.cpu_h[4] *= mu[0];
    box.cpu_h[8] *= mu[0];
    box.get_inverse();
    return;
  }

  const int deform[6] = {
    ensemble.deform_x,
    ensemble.deform_y,
    ensemble.deform_z,
    ensemble.deform_yz,
    ensemble.deform_xz,
    ensemble.deform_xy};
  if (ensemble.num_target_pressure_components == 3) {
    const int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
    for (int i = 0; i < 3; ++i) {
      mu[i] = 1.0;
      if (deform[i] || pbc[i] != 1)
        continue;
      mu[i] = 1.0 - coupling[i] * (target[i] - pressure[i]);
      if (rng)
        mu[i] += sqrt(2.0 * coupling[i] * K_B * ensemble.temperature / volume) * gasdev(*rng);
      box.cpu_h[4 * i] *= mu[i];
    }
    box.get_inverse();
    return;
  }

  const int upper[6] = {0, 4, 8, 5, 2, 1};
  const int lower[6] = {0, 4, 8, 7, 6, 3};
  const int component[6] = {0, 1, 2, 5, 4, 3};
  for (int i = 0; i < 6; ++i) {
    double value = -coupling[i] * (target[i] - pressure[component[i]]);
    if (i < 3)
      value = 1.0 + value;
    if (rng) {
      const double scale = i < 3 ? 2.0 * coupling[i] : coupling[i];
      value += sqrt(scale * K_B * ensemble.temperature / volume) * gasdev(*rng);
    }
    if (deform[i])
      value = i < 3 ? 1.0 : 0.0;
    mu[upper[i]] = value;
    mu[lower[i]] = value;
  }

  double old[9];
  std::copy_n(box.cpu_h, 9, old);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double tmp = 0.0;
      for (int k = 0; k < 3; ++k)
        tmp += mu[r * 3 + k] * old[k * 3 + c];
      box.cpu_h[r * 3 + c] = tmp;
    }
  }

  bool remap = false;
  for (int i = 0; i < 6; ++i) {
    const int j = upper[i];
    if (deform[i] && box.cpu_h[j] != old[j]) {
      box.cpu_h[j] = old[j];
      remap = true;
    }
  }
  if (remap) {
    const auto* old_inverse = box.cpu_h + 9;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double tmp = 0.0;
        for (int k = 0; k < 3; ++k)
          tmp += box.cpu_h[r * 3 + k] * old_inverse[k * 3 + c];
        mu[r * 3 + c] = tmp;
      }
    }
  }
  box.get_inverse();
}
