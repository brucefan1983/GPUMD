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
Major contributors:
  Hongfu Huang: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once
#include "structure.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include <algorithm>
#include <cmath>
#include <cusolverDn.h>
#include <limits>
#include <numeric>
#include <vector>

static void check_solver(cusolverStatus_t status)
{
  if (status != CUSOLVER_STATUS_SUCCESS) {
    PRINT_INPUT_ERROR(("energy_shift: cuSOLVER error " + std::to_string(status)).c_str());
  }
}

static std::vector<float> fit_energy_shifts(const std::vector<Structure>& structures, int n)
{
  // Match the training energy residual w_c * (sum_t N_ct * shift_t - E_c) / N_c.
  // cuSOLVER requires m >= n. Zero rows leave the minimum-norm solution unchanged.
  const int m = std::max(n, static_cast<int>(structures.size()));
  std::vector<double> a(size_t(m) * n, 0.0), b(m, 0.0);
  for (size_t c = 0; c < structures.size(); ++c) {
    const auto& s = structures[c];
    if (!std::isfinite(s.weight) || !std::isfinite(s.energy)) {
      PRINT_INPUT_ERROR("train.xyz: energy_shift requires finite energies and weights.");
    }
    const double scale = double(s.weight) / s.num_atom;
    for (const int t : s.type) {
      ++a[c + size_t(t) * m];
    }
    for (int t = 0; t < n; ++t) {
      a[c + size_t(t) * m] *= scale;
    }
    b[c] = s.energy * scale;
  }

  // Factor the design matrix directly to avoid squaring its condition number.
  cusolverDnHandle_t handle;
  check_solver(cusolverDnCreate(&handle));
  int lwork;
  check_solver(cusolverDnDgesvd_bufferSize(handle, m, n, &lwork));
  GPU_Vector<double> matrix(a.size()), u(a.size()), singular(n), vt(n * n), work(lwork);
  GPU_Vector<int> info(1);
  matrix.copy_from_host(a.data());
  check_solver(cusolverDnDgesvd(
    handle,
    'S',
    'A',
    m,
    n,
    matrix.data(),
    m,
    singular.data(),
    u.data(),
    m,
    vt.data(),
    n,
    work.data(),
    lwork,
    nullptr,
    info.data()));
  int result;
  info.copy_to_host(&result);
  check_solver(cusolverDnDestroy(handle));
  if (result != 0) {
    PRINT_INPUT_ERROR(("energy_shift: SVD failed, info = " + std::to_string(result)).c_str());
  }

  std::vector<double> sigma(n), v_transpose(n * n), x(n, 0.0);
  singular.copy_to_host(sigma.data());
  u.copy_to_host(a.data());
  vt.copy_to_host(v_transpose.data());
  const double cutoff = std::numeric_limits<double>::epsilon() * m * sigma[0];
  for (int j = 0; j < n; ++j) {
    if (sigma[j] <= cutoff) {
      continue;
    }
    const double* column = a.data() + size_t(j) * m;
    const double coefficient = std::inner_product(b.begin(), b.end(), column, 0.0) / sigma[j];
    for (int t = 0; t < n; ++t) {
      x[t] += v_transpose[j + t * n] * coefficient;
    }
  }
  for (const double value : x) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
      PRINT_INPUT_ERROR("train.xyz: fitted energy shift exceeds the GNEP bias range.");
    }
  }
  return std::vector<float>(x.begin(), x.end());
}
