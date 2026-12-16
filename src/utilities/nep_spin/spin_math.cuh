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

// Chengbing Chen: streaming evaluation of the radial basis and its derivatives.

#pragma once
#ifndef __CUDACC_RTC__
#ifdef USE_HIP
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#endif
#include "utilities/nep_utilities.cuh"
#ifndef __CUDACC_RTC__
#include <cmath>
#endif

namespace nep_spin
{
using ::find_fc_and_fcp;

static __device__ __host__ __forceinline__ void
find_fc_and_fcp(double rc, double d12, double& fc, double& fcp)
{
  if (d12 < rc) {
    const double r_scaled = d12 / rc;
    if (r_scaled >= 1.0) {
      fc = fcp = 0.0;
    } else {
      const double pi = 3.14159265358979323846;
      const double phase = pi * r_scaled;
      fc = 0.5 * (1.0 + cos(phase));
      fcp = -0.5 * pi * sin(phase) / rc;
    }
  } else {
    fc = fcp = 0.0;
  }
}

template <typename Real, class Consume>
static __device__ __host__ __forceinline__ void for_each_radial_basis(
  const int n_max,
  const Real rc,
  const Real d12,
  const Real fc12,
  const Real fcp12,
  Consume consume)
{
  consume(0, fc12, fcp12);
  if (n_max == 0)
    return;
  const Real u = d12 / rc - Real(1);
  const Real x = Real(2) * u * u - Real(1);
  const Real du_fc_div_rc = (Real(2) * u * fc12) / rc;
  consume(1, (x + Real(1)) * Real(0.5) * fc12, du_fc_div_rc + (x + Real(1)) * Real(0.5) * fcp12);
  Real u0 = Real(1);
  Real u1 = Real(2) * x;
  Real u2;
  Real fn_m_minus_2 = Real(1);
  Real fn_m_minus_1 = x;
  for (int m = 2; m <= n_max; ++m) {
    Real fn_tmp1 = Real(2) * x * fn_m_minus_1 - fn_m_minus_2;
    fn_m_minus_2 = fn_m_minus_1;
    fn_m_minus_1 = fn_tmp1;
    Real fnp_tmp = Real(m) * u1;
    u2 = Real(2) * x * u1 - u0;
    u0 = u1;
    u1 = u2;

    Real fn_tmp2 = (fn_tmp1 + Real(1)) * Real(0.5);
    consume(m, fn_tmp2 * fc12, fnp_tmp * du_fc_div_rc + fn_tmp2 * fcp12);
  }
}

template <typename Real>
static __device__ __host__ __forceinline__ void find_fn_and_fnp(
  const int n_max,
  const Real rc,
  const Real d12,
  const Real fc12,
  const Real fcp12,
  Real* fn,
  Real* fnp)
{
  for_each_radial_basis(n_max, rc, d12, fc12, fcp12, [&](int k, Real f, Real df) {
    fn[k] = f;
    fnp[k] = df;
  });
}

template <typename Input>
static __device__ void apply_ann_one_layer(
  const int N_des,
  const int N_neu,
  const float* w0,
  const float* b0,
  const float* w1,
  const float* b1,
  const Input* q,
  double& energy,
  double* energy_derivative)
{
  for (int n = 0; n < N_neu; ++n) {
    double w0_times_q = 0.0f;
    for (int d = 0; d < N_des; ++d) {
      w0_times_q += static_cast<double>(w0[n * N_des + d]) * q[d];
    }
    double x1 = tanh(w0_times_q - b0[n]);
    double tanh_der = 1.0f - x1 * x1;
    energy += w1[n] * x1;
    for (int d = 0; d < N_des; ++d) {
      double y1 = tanh_der * w0[n * N_des + d];
      energy_derivative[d] += w1[n] * y1;
    }
  }
  energy -= b1[0];
}
} // namespace nep_spin
