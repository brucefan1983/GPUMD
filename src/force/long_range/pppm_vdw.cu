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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "pppm_vdw.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{

__global__ void find_vdw_self_energy(
  const int N, const float alpha, const float* g_sqrt_c6, float* g_D_sqrt_c6, double* g_pe)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const float alpha_squared = alpha * alpha;
    const float alpha_sixth = alpha_squared * alpha_squared * alpha_squared;
    const float sqrt_c6 = g_sqrt_c6[n];
    g_pe[n] += double(alpha_sixth) * sqrt_c6 * sqrt_c6 / 12.0;
    g_D_sqrt_c6[n] += alpha_sixth * sqrt_c6 / 6.0f;
  }
}

}

void PPPM_VDW::initialize(
  const float alpha_input,
  const bool has_charge_input,
  const bool need_peratom_virial_input,
  const double mesh_spacing_input)
{
  work_.destroy_plans();
  para_ = {};
  para_.has_charge = has_charge_input;
  mesh_spacing_ = mesh_spacing_input;
  need_peratom_virial_ = need_peratom_virial_input;
  para_.alpha = alpha_input;
  para_.alpha_factor = 0.25f / (para_.alpha * para_.alpha);
}

void PPPM_VDW::find_force(
  const Force_Domain& domain,
  const GPU_Vector<float>& charge,
  const GPU_Vector<float>& sqrt_c6,
  GPU_Vector<float>& D_real,
  GPU_Vector<float>& D_sqrt_c6)
{
  const int N = domain.num_owned;
  if (!N)
    return;
  const auto& box = domain.box;
  const bool first_mesh = para_.K0K1K2 == 0;
  if (work_.prepare(para_, domain, mesh_spacing_, need_peratom_virial_)) {
    if (para_.has_charge) {
      G_charge_.resize(para_.K0K1K2);
      mesh_charge_.resize(para_.K0K1K2);
    }
    G_vdw_.resize(para_.K0K1K2);
    G_vdw_virial_.resize(para_.K0K1K2);
    mesh_vdw_.resize(para_.K0K1K2);
  }
  if (first_mesh) {
    para_.print_mesh(box, mesh_spacing_, para_.has_charge ? "PPPM charge-vdW" : "PPPM vdW");
    if (para_.has_charge) {
      para_.print_force_error(N, box, charge, "PPPM charge", domain.stream);
    }
  }

  PPPM::Channel electrostatic{};
  if (para_.has_charge)
    electrostatic = {charge.data(), D_real.data(), G_charge_.data(), mesh_charge_.data()};
  const PPPM::Channel dispersion{
    sqrt_c6.data(), D_sqrt_c6.data(), G_vdw_.data(), mesh_vdw_.data(), G_vdw_virial_.data()};
  work_.assign(para_, domain, electrostatic, dispersion);

  if (para_.has_charge)
    work_.solve(para_, domain, electrostatic, false);
  work_.solve(para_, domain, dispersion, false);

  find_vdw_self_energy<<<(N - 1) / 64 + 1, 64, 0, domain.stream>>>(
    N, para_.alpha, sqrt_c6.data(), D_sqrt_c6.data(), domain.potential);
  GPU_CHECK_KERNEL
}
