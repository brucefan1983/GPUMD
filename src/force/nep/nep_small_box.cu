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

#include "nep_small_box.cuh"

void NEP_Small_Box::compute(
  const NEP_Parameters::ParaMB& paramb,
  const NEP_Parameters::ANN& annmb,
  const NEP_Parameters::ZBL& zbl,
  NEP_Data& data,
  int N,
  float temperature,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  NEP_Expanded_Box ebox;
  get_nep_expanded_box(N, paramb.rc_radial_max, box, ebox);

  const int BLOCK_SIZE = 64;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;

  const size_t size_x12 = get_nep_plane_size(N, paramb.MN_radial, paramb.MN_angular);
  if (NN_radial.size() != static_cast<size_t>(N)) {
    NN_radial.resize(N);
    NL_radial.resize(size_x12);
    NN_angular.resize(N);
    NL_angular.resize(size_x12);
    r12.resize(size_x12 * 6);
  }
  data.reserve_descriptors(N, paramb, annmb.dim);

  gpu_find_nep_neighbors_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    N,
    box,
    ebox,
    type.data(),
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    NN_radial.data(),
    NL_radial.data(),
    NN_angular.data(),
    NL_angular.data(),
    r12.data(),
    r12.data() + size_x12,
    r12.data() + size_x12 * 2,
    r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
    data.neighbor_error.data());
  GPU_CHECK_KERNEL
  check_nep_neighbors(data.neighbor_error);

  write_nep_neighbor_info(paramb, N, NN_radial, NN_angular, true);

  find_descriptor_small_box<<<grid_size, BLOCK_SIZE>>>(
    temperature,
    paramb,
    annmb,
    N,
    NN_radial.data(),
    NL_radial.data(),
    NN_angular.data(),
    NL_angular.data(),
    type.data(),
    r12.data(),
    r12.data() + size_x12,
    r12.data() + size_x12 * 2,
    r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
    potential.data(),
    data.Fp.data(),
    virial.data(),
    data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  find_force_radial_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    annmb,
    N,
    NN_radial.data(),
    NL_radial.data(),
    type.data(),
    r12.data(),
    r12.data() + size_x12,
    r12.data() + size_x12 * 2,
    data.Fp.data(),
    force.data(),
    force.data() + N,
    force.data() + N * 2,
    virial.data());
  GPU_CHECK_KERNEL

  find_force_angular_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    annmb,
    N,
    NN_angular.data(),
    NL_angular.data(),
    type.data(),
    r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
    data.Fp.data(),
    data.sum_fxyz.data(),
    force.data(),
    force.data() + N,
    force.data() + N * 2,
    virial.data());
  GPU_CHECK_KERNEL

  if (zbl.enabled) {
    find_force_ZBL_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      N,
      zbl,
      NN_angular.data(),
      NL_angular.data(),
      type.data(),
      r12.data() + size_x12 * 3,
      r12.data() + size_x12 * 4,
      r12.data() + size_x12 * 5,
      force.data(),
      force.data() + N,
      force.data() + N * 2,
      virial.data(),
      potential.data());
    GPU_CHECK_KERNEL
  }
}
