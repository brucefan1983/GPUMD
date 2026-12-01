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
  GPUMD ReaxFF contributors: Initial implementation.
------------------------------------------------------------------------------*/

#include "reaxff_engine.cuh"
#include "reaxff_math.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

namespace reaxff
{

namespace
{

constexpr int NB_BLOCK_SIZE = 128;
constexpr int NB_LANES = 8; // 8 threads per atom -> 16 atoms per block

template <typename real>
static __device__ __forceinline__ void accum_nonbonded_pair(
  const DeviceParamsT<real>& params,
  const real xij,
  const real yij,
  const real zij,
  const real r2,
  const real qi,
  const real qj,
  const int gti,
  const int gtj,
  const int ti,
  const int tj,
  const real* __restrict__ g_lam,
  const int i,
  const int j,
  const int N,
  real& s_pe,
  real& s_fx,
  real& s_fy,
  real& s_fz,
  real (&s_vir)[9])
{
  const real r = r_sqrt(r2);
  real e_vdw, e_coul, dE_dr, dEcoul_unit_dr;
  eval_nonbonded_table_ext<real>(
    r, qi, qj, gti, gtj, ti, tj, params, e_vdw, e_coul, dE_dr, dEcoul_unit_dr);

  s_pe += real(0.5) * (e_vdw + e_coul);
  const real inv_r = real(1.0) / r;
  const real pref = dE_dr * inv_r;
  const real fx = pref * xij;
  const real fy = pref * yij;
  const real fz = pref * zij;

  s_fx += fx;
  s_fy += fy;
  s_fz += fz;

  s_vir[0] -= real(0.5) * xij * fx;
  s_vir[1] -= real(0.5) * yij * fy;
  s_vir[2] -= real(0.5) * zij * fz;
  s_vir[3] -= real(0.5) * xij * fy;
  s_vir[4] -= real(0.5) * xij * fz;
  s_vir[5] -= real(0.5) * yij * fz;
  s_vir[6] -= real(0.5) * yij * fx;
  s_vir[7] -= real(0.5) * zij * fx;
  s_vir[8] -= real(0.5) * zij * fy;

  if (g_lam != nullptr) {
    const real dH_dr_over_r = qeq_over_ele<real>() * dEcoul_unit_dr * inv_r;
    const real lx = (r_ldg(&g_lam[i]) * qj + r_ldg(&g_lam[j]) * qi) * dH_dr_over_r;
    const real ly = (r_ldg(&g_lam[N + i]) * qj + r_ldg(&g_lam[N + j]) * qi) * dH_dr_over_r;
    const real lz = (r_ldg(&g_lam[2 * N + i]) * qj + r_ldg(&g_lam[2 * N + j]) * qi) * dH_dr_over_r;
    s_vir[0] += lx * xij;
    s_vir[1] += ly * yij;
    s_vir[2] += lz * zij;
    s_vir[3] += lx * yij;
    s_vir[4] += lx * zij;
    s_vir[5] += ly * zij;
    s_vir[6] += ly * xij;
    s_vir[7] += lz * xij;
    s_vir[8] += lz * yij;
  }
}

template <typename real, bool use_row_major>
__global__ void gpu_reaxff_nonbonded_and_flush_large(
  const DeviceParamsT<real> params,
  const int N,
  const int max_nbrs,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const real* __restrict__ g_q,
  const real* __restrict__ g_lam,
  const real* __restrict__ g_pe_tmp,
  const real* __restrict__ g_fx_tmp,
  const real* __restrict__ g_fy_tmp,
  const real* __restrict__ g_fz_tmp,
  const real* __restrict__ g_v_tmp,
  double* g_pe,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = gtid / NB_LANES;
  const int lane = gtid & (NB_LANES - 1);

  real s_pe = real(0.0);
  real s_fx = real(0.0);
  real s_fy = real(0.0);
  real s_fz = real(0.0);
  real s_vir[9];
#pragma unroll
  for (int c = 0; c < 9; ++c)
    s_vir[c] = real(0.0);

  int gti = 0, ti = 0;
  real qi = real(0.0);

  if (i < N) {
    gti = g_type[i];
    ti = params.map_type(gti);
    qi = g_q[i];
    const double xi = g_x[i];
    const double yi = g_y[i];
    const double zi = g_z[i];
    const real r_cut2 = params.ctrl.nonb_cut * params.ctrl.nonb_cut;
    const int nn = g_NN[i];
    const size_t row = static_cast<size_t>(i) * max_nbrs;

    for (int m = lane; m < nn; m += NB_LANES) {
      const int j = use_row_major ? g_NL[row + m] : g_NL[static_cast<size_t>(N) * m + i];
      real xij = static_cast<real>(r_ldg(&g_x[j]) - xi);
      real yij = static_cast<real>(r_ldg(&g_y[j]) - yi);
      real zij = static_cast<real>(r_ldg(&g_z[j]) - zi);
      apply_mic(box, xij, yij, zij);
      const real r2 = xij * xij + yij * yij + zij * zij;
      if (use_row_major || (r2 < r_cut2 && r2 > real(1.0e-10))) {
        const int gtj = r_ldg(&g_type[j]);
        const int tj = params.map_type(gtj);
        accum_nonbonded_pair<real>(
          params,
          xij,
          yij,
          zij,
          r2,
          qi,
          r_ldg(&g_q[j]),
          gti,
          gtj,
          ti,
          tj,
          g_lam,
          i,
          j,
          N,
          s_pe,
          s_fx,
          s_fy,
          s_fz,
          s_vir);
      }
    }
  }

  s_pe = subwarp_reduce_sum<NB_LANES>(s_pe);
  s_fx = subwarp_reduce_sum<NB_LANES>(s_fx);
  s_fy = subwarp_reduce_sum<NB_LANES>(s_fy);
  s_fz = subwarp_reduce_sum<NB_LANES>(s_fz);
#pragma unroll
  for (int c = 0; c < 9; ++c)
    s_vir[c] = subwarp_reduce_sum<NB_LANES>(s_vir[c]);

  if (i < N && lane == 0) {
    const SingleBodyParamsT<real>& sbp_i = params.sbp[ti];
    s_pe += sbp_i.chi * qi + real(0.5) * sbp_i.eta * qi * qi + g_pe_tmp[i];
    g_pe[i] += double(s_pe);
    g_fx[i] += double(s_fx + g_fx_tmp[i]);
    g_fy[i] += double(s_fy + g_fy_tmp[i]);
    g_fz[i] += double(s_fz + g_fz_tmp[i]);
#pragma unroll
    for (int c = 0; c < 9; ++c) {
      g_virial[i + c * N] += double(s_vir[c] + g_v_tmp[i + c * N]);
    }
  }
}

template <typename real>
__global__ void gpu_reaxff_nonbonded_and_flush_small(
  const DeviceParamsT<real> params,
  const int N,
  const Box box,
  const ExpandedBox ebox,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const real* __restrict__ g_q,
  const real* __restrict__ g_lam,
  const real* __restrict__ g_pe_tmp,
  const real* __restrict__ g_fx_tmp,
  const real* __restrict__ g_fy_tmp,
  const real* __restrict__ g_fz_tmp,
  const real* __restrict__ g_v_tmp,
  double* g_pe,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int gti = g_type[i];
  const int ti = params.map_type(gti);
  const SingleBodyParamsT<real>& sbp_i = params.sbp[ti];
  const double xi = g_x[i];
  const double yi = g_y[i];
  const double zi = g_z[i];
  const real qi = g_q[i];
  const real r_cut2 = params.ctrl.nonb_cut * params.ctrl.nonb_cut;

  real s_pe = sbp_i.chi * qi + real(0.5) * sbp_i.eta * qi * qi + g_pe_tmp[i];
  real s_fx = g_fx_tmp[i];
  real s_fy = g_fy_tmp[i];
  real s_fz = g_fz_tmp[i];
  real s_vir[9];
#pragma unroll
  for (int c = 0; c < 9; ++c)
    s_vir[c] = g_v_tmp[i + c * N];

  for (int j = 0; j < N; ++j) {
    const int gtj = r_ldg(&g_type[j]);
    const int tj = params.map_type(gtj);
    const real qj = r_ldg(&g_q[j]);
    const double dx0 = r_ldg(&g_x[j]) - xi;
    const double dy0 = r_ldg(&g_y[j]) - yi;
    const double dz0 = r_ldg(&g_z[j]) - zi;
    for (int ia = 0; ia < ebox.num_cells[0]; ++ia) {
      for (int ib = 0; ib < ebox.num_cells[1]; ++ib) {
        for (int ic = 0; ic < ebox.num_cells[2]; ++ic) {
          if (ia == 0 && ib == 0 && ic == 0 && j == i)
            continue;
          real xij, yij, zij;
          apply_mic_small_box<real>(box, ebox, ia, ib, ic, dx0, dy0, dz0, xij, yij, zij);
          const real r2 = xij * xij + yij * yij + zij * zij;
          if (r2 < r_cut2 && r2 > real(1.0e-10)) {
            accum_nonbonded_pair<real>(
              params,
              xij,
              yij,
              zij,
              r2,
              qi,
              qj,
              gti,
              gtj,
              ti,
              tj,
              g_lam,
              i,
              j,
              N,
              s_pe,
              s_fx,
              s_fy,
              s_fz,
              s_vir);
          }
        }
      }
    }
  }

  g_pe[i] += double(s_pe);
  g_fx[i] += double(s_fx);
  g_fy[i] += double(s_fy);
  g_fz[i] += double(s_fz);
#pragma unroll
  for (int c = 0; c < 9; ++c)
    g_virial[i + c * N] += double(s_vir[c]);
}

} // namespace

template <typename real>
void ReaxFFEngine<real>::compute_nonbonded_and_flush(
  Box& box,
  bool is_small_box,
  const ExpandedBox& ebox,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<int>& NN,
  const GPU_Vector<int>& NL,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  const int N = num_atoms_;
  const real* lam_ptr =
    (need_peratom_virial_ && d_params_.ctrl.qeq_flag) ? qeq_adj_lam_.data() : nullptr;

  if (is_small_box) {
    const int grid = (N + NB_BLOCK_SIZE - 1) / NB_BLOCK_SIZE;
    gpu_reaxff_nonbonded_and_flush_small<real><<<grid, NB_BLOCK_SIZE>>>(
      d_params_,
      N,
      box,
      ebox,
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      charge_.data(),
      lam_ptr,
      pe_tmp_.data(),
      f_tmp_.data(),
      f_tmp_.data() + N,
      f_tmp_.data() + 2 * N,
      v_tmp_.data(),
      potential.data(),
      force.data(),
      force.data() + N,
      force.data() + 2 * N,
      virial.data());
  } else {
    const int atoms_per_block = NB_BLOCK_SIZE / NB_LANES;
    const int grid = (N + atoms_per_block - 1) / atoms_per_block;
    const bool use_qeq_nbr = (d_params_.ctrl.qeq_flag != 0) && (d_params_.ctrl.qeq_freq == 1);
    if (use_qeq_nbr) {
      gpu_reaxff_nonbonded_and_flush_large<real, true><<<grid, NB_BLOCK_SIZE>>>(
        d_params_,
        N,
        d_params_.ctrl.max_nbrs,
        box,
        qeq_H_nn_.data(),
        qeq_H_nbr_.data(),
        type.data(),
        position.data(),
        position.data() + N,
        position.data() + 2 * N,
        charge_.data(),
        lam_ptr,
        pe_tmp_.data(),
        f_tmp_.data(),
        f_tmp_.data() + N,
        f_tmp_.data() + 2 * N,
        v_tmp_.data(),
        potential.data(),
        force.data(),
        force.data() + N,
        force.data() + 2 * N,
        virial.data());
    } else {
      gpu_reaxff_nonbonded_and_flush_large<real, false><<<grid, NB_BLOCK_SIZE>>>(
        d_params_,
        N,
        d_params_.ctrl.max_nbrs,
        box,
        NN.data(),
        NL.data(),
        type.data(),
        position.data(),
        position.data() + N,
        position.data() + 2 * N,
        charge_.data(),
        lam_ptr,
        pe_tmp_.data(),
        f_tmp_.data(),
        f_tmp_.data() + N,
        f_tmp_.data() + 2 * N,
        v_tmp_.data(),
        potential.data(),
        force.data(),
        force.data() + N,
        force.data() + 2 * N,
        virial.data());
    }
  }
  GPU_CHECK_KERNEL
}

template void ReaxFFEngine<float>::compute_nonbonded_and_flush(
  Box&,
  bool,
  const ExpandedBox&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&,
  GPU_Vector<double>&,
  GPU_Vector<double>&,
  GPU_Vector<double>&);
template void ReaxFFEngine<double>::compute_nonbonded_and_flush(
  Box&,
  bool,
  const ExpandedBox&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&,
  GPU_Vector<double>&,
  GPU_Vector<double>&,
  GPU_Vector<double>&);

} // namespace reaxff
