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
#include <cmath>
#include <cstdio>

namespace reaxff
{

namespace
{

constexpr int QEQ_BLOCK_SIZE = 128;
constexpr int QEQ_SPMV_LANES = 8; // 8 threads per atom -> 16 atoms per block

// Double-buffered scalar slots (24 doubles): [0..3] static, [4..11] bank 0, [12..19] bank 1
enum StaticScalarIdx {
  SC_BN_S2 = 0,
  SC_BN_T2 = 1,
  SC_SUM_S = 2,
  SC_SUM_T = 3,
  SC_BANK_BASE = 4,
  SC_BANK_STRIDE = 8
};

enum BankOffset {
  SC_OFF_SIG_S = 0,
  SC_OFF_SIG_T = 1,
  SC_OFF_DQ_S = 2,
  SC_OFF_DQ_T = 3,
  SC_OFF_RN_S2 = 4,
  SC_OFF_RN_T2 = 5
};

REAXFF_HD int sc_idx(int parity, int offset)
{
  return SC_BANK_BASE + parity * SC_BANK_STRIDE + offset;
}

template <typename real>
static __device__ __forceinline__ void extrapolate_st_history(
  const int i,
  const int N,
  const int hist_count,
  const real* __restrict__ s_hist,
  const real* __restrict__ t_hist,
  real& si,
  real& ti_val)
{
  si = real(0.0);
  ti_val = real(0.0);
  if (hist_count == 1) {
    si = s_hist[i];
    ti_val = t_hist[i];
  } else if (hist_count == 2) {
    si = real(2.0) * s_hist[i] - s_hist[N + i];
    ti_val = real(2.0) * t_hist[i] - t_hist[N + i];
  } else if (hist_count == 3) {
    si = real(3.0) * s_hist[i] - real(3.0) * s_hist[N + i] + s_hist[2 * N + i];
    ti_val = real(3.0) * t_hist[i] - real(3.0) * t_hist[N + i] + t_hist[2 * N + i];
  } else if (hist_count >= 4) {
    si = real(4.0) * s_hist[i] - real(6.0) * s_hist[N + i] + real(4.0) * s_hist[2 * N + i] -
         s_hist[3 * N + i];
    ti_val = real(4.0) * t_hist[i] - real(6.0) * t_hist[N + i] + real(4.0) * t_hist[2 * N + i] -
             t_hist[3 * N + i];
  }
}

template <typename real, bool is_small_box>
__global__ void gpu_qeq_build_H_and_init(
  const DeviceParamsT<real> params,
  const int N,
  const Box box,
  const ExpandedBox ebox,
  const int hist_count,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const real* __restrict__ s_hist,
  const real* __restrict__ t_hist,
  int* g_H_nn,
  int* g_H_nbr,
  real* g_H_val,
  real* g_H_diag,
  real* g_H_diag_inv,
  real* g_s,
  real* g_t,
  double* d_scalars,
  int* g_overflow_flags)
{
  __shared__ double s_buf[QEQ_BLOCK_SIZE];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  double local_bns2 = 0.0;
  if (i < N) {
    const int gti = g_type[i];
    const int ti = params.map_type(gti);
    const SingleBodyParamsT<real>& sbp = params.sbp[ti];
    local_bns2 = double(sbp.chi) * double(sbp.chi);

    real si, ti_val;
    extrapolate_st_history<real>(i, N, hist_count, s_hist, t_hist, si, ti_val);
    g_s[i] = si;
    g_t[i] = ti_val;

    const double xi = g_x[i];
    const double yi = g_y[i];
    const double zi = g_z[i];
    const real r_cut2 = params.ctrl.nonb_cut * params.ctrl.nonb_cut;
    const int max_nbrs = params.ctrl.max_nbrs;
    const size_t row = static_cast<size_t>(i) * max_nbrs;
    real eta_eff = sbp.eta;
    int count = 0;

    if (is_small_box) {
      for (int j = 0; j < N; ++j) {
        const int gtj = r_ldg(&g_type[j]);
        const int tj = params.map_type(gtj);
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
                const real hij = eval_qeq_H_ij_table<real>(r_sqrt(r2), gti, gtj, ti, tj, params);
                if (j == i) {
                  eta_eff += hij;
                } else if (count < max_nbrs) {
                  g_H_nbr[row + count] = j;
                  g_H_val[row + count] = hij;
                  ++count;
                } else {
                  g_overflow_flags[0] = 1;
                }
              }
            }
          }
        }
      }
    } else {
      const int nn = g_NN[i];
      for (int m = 0; m < nn; ++m) {
        const int j = g_NL[static_cast<size_t>(N) * m + i];
        real xij = static_cast<real>(r_ldg(&g_x[j]) - xi);
        real yij = static_cast<real>(r_ldg(&g_y[j]) - yi);
        real zij = static_cast<real>(r_ldg(&g_z[j]) - zi);
        apply_mic(box, xij, yij, zij);
        const real r2 = xij * xij + yij * yij + zij * zij;
        if (r2 < r_cut2 && r2 > real(1.0e-10)) {
          if (count < max_nbrs) {
            const int gtj = r_ldg(&g_type[j]);
            const int tj = params.map_type(gtj);
            g_H_nbr[row + count] = j;
            g_H_val[row + count] = eval_qeq_H_ij_table<real>(r_sqrt(r2), gti, gtj, ti, tj, params);
            ++count;
          } else {
            g_overflow_flags[0] = 1;
          }
        }
      }
    }

    g_H_nn[i] = count;
    g_H_diag[i] = eta_eff;
    g_H_diag_inv[i] = (r_fabs(eta_eff) > real(1.0e-10)) ? (real(1.0) / eta_eff) : real(1.0);
  }

  const double bns2_sum = block_reduce_sum<QEQ_BLOCK_SIZE>(local_bns2, s_buf);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[SC_BN_S2], bns2_sum);
    if (blockIdx.x == 0)
      d_scalars[SC_BN_T2] = double(N);
  }
}

template <typename real>
__global__ void gpu_qeq_dual_init_res(
  const DeviceParamsT<real> params,
  const int N,
  const int max_nbrs,
  const int* __restrict__ g_type,
  const int* __restrict__ g_H_nn,
  const int* __restrict__ g_H_nbr,
  const real* __restrict__ g_H_val,
  const real* __restrict__ g_H_diag,
  const real* __restrict__ g_H_diag_inv,
  const real* __restrict__ g_s,
  const real* __restrict__ g_t,
  real* g_r_s,
  real* g_r_t,
  real* g_z_s,
  real* g_z_t,
  real* g_d_s,
  real* g_d_t,
  double* d_scalars)
{
  __shared__ double s_buf0[QEQ_BLOCK_SIZE], s_buf1[QEQ_BLOCK_SIZE];
  __shared__ double s_buf2[QEQ_BLOCK_SIZE], s_buf3[QEQ_BLOCK_SIZE];

  const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = gtid / QEQ_SPMV_LANES;
  const int lane = gtid & (QEQ_SPMV_LANES - 1);

  real hs = real(0.0);
  real ht = real(0.0);
  if (i < N) {
    const int nn = g_H_nn[i];
    const size_t row = static_cast<size_t>(i) * max_nbrs;
    for (int m = lane; m < nn; m += QEQ_SPMV_LANES) {
      const int j = g_H_nbr[row + m];
      const real hij = g_H_val[row + m];
      hs += hij * r_ldg(&g_s[j]);
      ht += hij * r_ldg(&g_t[j]);
    }
  }

  hs = subwarp_reduce_sum<QEQ_SPMV_LANES>(hs);
  ht = subwarp_reduce_sum<QEQ_SPMV_LANES>(ht);

  double l_sigs = 0.0, l_sigt = 0.0, l_rns = 0.0, l_rnt = 0.0;
  if (i < N && lane == 0) {
    const int ti = params.map_type(g_type[i]);
    const real diag_i = g_H_diag[i];
    hs += diag_i * g_s[i];
    ht += diag_i * g_t[i];

    const real rs = -params.sbp[ti].chi - hs;
    const real rt = -real(1.0) - ht;
    const real dinv = g_H_diag_inv[i];
    const real zs = rs * dinv;
    const real zt = rt * dinv;

    g_r_s[i] = rs;
    g_r_t[i] = rt;
    g_z_s[i] = zs;
    g_z_t[i] = zt;
    g_d_s[i] = zs;
    g_d_t[i] = zt;

    l_sigs = double(rs) * double(zs);
    l_sigt = double(rt) * double(zt);
    l_rns = double(rs) * double(rs);
    l_rnt = double(rt) * double(rt);
  }

  double sigs, sigt, rns, rnt;
  block_reduce_sum4<QEQ_BLOCK_SIZE>(
    l_sigs, l_sigt, l_rns, l_rnt, s_buf0, s_buf1, s_buf2, s_buf3, sigs, sigt, rns, rnt);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[sc_idx(0, SC_OFF_SIG_S)], sigs);
    atomicAdd(&d_scalars[sc_idx(0, SC_OFF_SIG_T)], sigt);
    atomicAdd(&d_scalars[sc_idx(0, SC_OFF_RN_S2)], rns);
    atomicAdd(&d_scalars[sc_idx(0, SC_OFF_RN_T2)], rnt);
  }
}

template <typename real>
__global__ void gpu_qeq_dual_matvec_dot(
  const int N,
  const int max_nbrs,
  const int p,
  const int next_p,
  const int* __restrict__ g_H_nn,
  const int* __restrict__ g_H_nbr,
  const real* __restrict__ g_H_val,
  const real* __restrict__ g_H_diag,
  const real* __restrict__ g_d_s,
  const real* __restrict__ g_d_t,
  real* g_q_s,
  real* g_q_t,
  double* d_scalars)
{
  __shared__ double s_buf0[QEQ_BLOCK_SIZE], s_buf1[QEQ_BLOCK_SIZE];
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = gtid / QEQ_SPMV_LANES;
  const int lane = gtid & (QEQ_SPMV_LANES - 1);

  if (blockIdx.x == 0 && threadIdx.x < 6)
    d_scalars[sc_idx(next_p, threadIdx.x)] = 0.0;

  real qs = real(0.0);
  real qt = real(0.0);
  if (i < N) {
    const int nn = g_H_nn[i];
    const size_t row = static_cast<size_t>(i) * max_nbrs;
    for (int m = lane; m < nn; m += QEQ_SPMV_LANES) {
      const int j = g_H_nbr[row + m];
      const real hij = g_H_val[row + m];
      qs += hij * r_ldg(&g_d_s[j]);
      qt += hij * r_ldg(&g_d_t[j]);
    }
  }

  qs = subwarp_reduce_sum<QEQ_SPMV_LANES>(qs);
  qt = subwarp_reduce_sum<QEQ_SPMV_LANES>(qt);

  double l_dqs = 0.0, l_dqt = 0.0;
  if (i < N && lane == 0) {
    const real diag_i = g_H_diag[i];
    const real dsi = g_d_s[i];
    const real dti = g_d_t[i];
    qs += diag_i * dsi;
    qt += diag_i * dti;
    g_q_s[i] = qs;
    g_q_t[i] = qt;
    l_dqs = double(dsi) * double(qs);
    l_dqt = double(dti) * double(qt);
  }

  double dqs, dqt;
  block_reduce_sum2<QEQ_BLOCK_SIZE>(l_dqs, l_dqt, s_buf0, s_buf1, dqs, dqt);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[sc_idx(p, SC_OFF_DQ_S)], dqs);
    atomicAdd(&d_scalars[sc_idx(p, SC_OFF_DQ_T)], dqt);
  }
}

template <typename real>
__global__ void gpu_qeq_dual_update_xr_dot(
  const int N,
  const int p,
  const int next_p,
  const real* __restrict__ g_H_diag_inv,
  const real* __restrict__ g_d_s,
  const real* __restrict__ g_d_t,
  const real* __restrict__ g_q_s,
  const real* __restrict__ g_q_t,
  real* g_s,
  real* g_t,
  real* g_r_s,
  real* g_r_t,
  real* g_z_s,
  real* g_z_t,
  double* d_scalars)
{
  __shared__ double s_buf0[QEQ_BLOCK_SIZE], s_buf1[QEQ_BLOCK_SIZE];
  __shared__ double s_buf2[QEQ_BLOCK_SIZE], s_buf3[QEQ_BLOCK_SIZE];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  const double dqs = d_scalars[sc_idx(p, SC_OFF_DQ_S)];
  const double dqt = d_scalars[sc_idx(p, SC_OFF_DQ_T)];
  const real alpha_s =
    (fabs(dqs) > 1.0e-30) ? static_cast<real>(d_scalars[sc_idx(p, SC_OFF_SIG_S)] / dqs) : real(0.0);
  const real alpha_t =
    (fabs(dqt) > 1.0e-30) ? static_cast<real>(d_scalars[sc_idx(p, SC_OFF_SIG_T)] / dqt) : real(0.0);

  double l_sigs = 0.0, l_sigt = 0.0, l_rns = 0.0, l_rnt = 0.0;
  if (i < N) {
    const real dinv = g_H_diag_inv[i];

    g_s[i] += alpha_s * g_d_s[i];
    const real rs = g_r_s[i] - alpha_s * g_q_s[i];
    const real zs = rs * dinv;
    g_r_s[i] = rs;
    g_z_s[i] = zs;

    g_t[i] += alpha_t * g_d_t[i];
    const real rt = g_r_t[i] - alpha_t * g_q_t[i];
    const real zt = rt * dinv;
    g_r_t[i] = rt;
    g_z_t[i] = zt;

    l_sigs = double(rs) * double(zs);
    l_sigt = double(rt) * double(zt);
    l_rns = double(rs) * double(rs);
    l_rnt = double(rt) * double(rt);
  }

  double sigs, sigt, rns, rnt;
  block_reduce_sum4<QEQ_BLOCK_SIZE>(
    l_sigs, l_sigt, l_rns, l_rnt, s_buf0, s_buf1, s_buf2, s_buf3, sigs, sigt, rns, rnt);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[sc_idx(next_p, SC_OFF_SIG_S)], sigs);
    atomicAdd(&d_scalars[sc_idx(next_p, SC_OFF_SIG_T)], sigt);
    atomicAdd(&d_scalars[sc_idx(next_p, SC_OFF_RN_S2)], rns);
    atomicAdd(&d_scalars[sc_idx(next_p, SC_OFF_RN_T2)], rnt);
  }
}

template <typename real>
__global__ void gpu_qeq_dual_update_d(
  const int N,
  const int p,
  const int next_p,
  const real* __restrict__ g_z_s,
  const real* __restrict__ g_z_t,
  real* g_d_s,
  real* g_d_t,
  const double* __restrict__ d_scalars)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const double sos = d_scalars[sc_idx(p, SC_OFF_SIG_S)];
  const double sot = d_scalars[sc_idx(p, SC_OFF_SIG_T)];
  const real beta_s = (fabs(sos) > 1.0e-30)
                        ? static_cast<real>(d_scalars[sc_idx(next_p, SC_OFF_SIG_S)] / sos)
                        : real(0.0);
  const real beta_t = (fabs(sot) > 1.0e-30)
                        ? static_cast<real>(d_scalars[sc_idx(next_p, SC_OFF_SIG_T)] / sot)
                        : real(0.0);

  g_d_s[i] = g_z_s[i] + beta_s * g_d_s[i];
  g_d_t[i] = g_z_t[i] + beta_t * g_d_t[i];
}

template <typename real>
__global__ void gpu_qeq_push_hist_and_sum(
  const int N,
  const real* __restrict__ g_s,
  const real* __restrict__ g_t,
  real* s_hist,
  real* t_hist,
  double* d_scalars)
{
  __shared__ double s_buf0[QEQ_BLOCK_SIZE], s_buf1[QEQ_BLOCK_SIZE];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  double ls = 0.0, lt = 0.0;
  if (i < N) {
    for (int k = QEQ_HIST_LEN - 1; k >= 1; --k) {
      s_hist[k * N + i] = s_hist[(k - 1) * N + i];
      t_hist[k * N + i] = t_hist[(k - 1) * N + i];
    }
    const real si = g_s[i];
    const real ti = g_t[i];
    s_hist[i] = si;
    t_hist[i] = ti;
    ls = double(si);
    lt = double(ti);
  }

  double sum_s, sum_t;
  block_reduce_sum2<QEQ_BLOCK_SIZE>(ls, lt, s_buf0, s_buf1, sum_s, sum_t);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[SC_SUM_S], sum_s);
    atomicAdd(&d_scalars[SC_SUM_T], sum_t);
  }
}

template <typename real>
__global__ void gpu_qeq_combine_charges(
  const int N,
  const double* __restrict__ d_scalars,
  const real* __restrict__ g_s,
  const real* __restrict__ g_t,
  real* q_real,
  float* q_float)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const double sum_t = d_scalars[SC_SUM_T];
  const real u =
    (fabs(sum_t) > 1.0e-30) ? static_cast<real>(d_scalars[SC_SUM_S] / sum_t) : real(0.0);
  const real qi = g_s[i] - u * g_t[i];
  q_real[i] = qi;
  q_float[i] = static_cast<float>(qi);
}

// Build 3 adjoint RHS vectors b^alpha (alpha=x,y,z) for exact QEq per-atom virial response
template <typename real, bool is_small_box>
__global__ void gpu_qeq_build_adjoint_rhs(
  const DeviceParamsT<real> params,
  const int N,
  const int max_nbrs,
  const Box box,
  const ExpandedBox ebox,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const real* __restrict__ g_q,
  const int* __restrict__ g_H_nn,
  const int* __restrict__ g_H_nbr,
  const real* __restrict__ g_H_val,
  real* g_adj_b)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N)
    return;

  const int gtk = g_type[k];
  const int tk = params.map_type(gtk);
  const SingleBodyParamsT<real>& sbp = params.sbp[tk];
  const double xk = g_x[k];
  const double yk = g_y[k];
  const double zk = g_z[k];
  const real qk = g_q[k];
  const real ele_over_qeq = real(1.0) / qeq_over_ele<real>();
  const real r_cut2 = params.ctrl.nonb_cut * params.ctrl.nonb_cut;

  real px = real(0.0), py = real(0.0), pz = real(0.0);
  real hq_sum = real(0.0);

  if (is_small_box) {
    for (int j = 0; j < N; ++j) {
      const int gtj = r_ldg(&g_type[j]);
      const int tj = params.map_type(gtj);
      const real qj = r_ldg(&g_q[j]);
      const double dx0 = r_ldg(&g_x[j]) - xk;
      const double dy0 = r_ldg(&g_y[j]) - yk;
      const double dz0 = r_ldg(&g_z[j]) - zk;
      for (int ia = 0; ia < ebox.num_cells[0]; ++ia) {
        for (int ib = 0; ib < ebox.num_cells[1]; ++ib) {
          for (int ic = 0; ic < ebox.num_cells[2]; ++ic) {
            if (ia == 0 && ib == 0 && ic == 0 && j == k)
              continue;
            real xkj, ykj, zkj;
            apply_mic_small_box<real>(box, ebox, ia, ib, ic, dx0, dy0, dz0, xkj, ykj, zkj);
            const real r2 = xkj * xkj + ykj * ykj + zkj * zkj;
            if (r2 < r_cut2 && r2 > real(1.0e-10)) {
              const real h_coul =
                eval_qeq_H_ij_table<real>(r_sqrt(r2), gtk, gtj, tk, tj, params) * ele_over_qeq;
              const real hq = h_coul * qj;
              hq_sum += hq;
              px += real(0.5) * xkj * hq;
              py += real(0.5) * ykj * hq;
              pz += real(0.5) * zkj * hq;
            }
          }
        }
      }
    }
  } else {
    const int nn = g_H_nn[k];
    const size_t row = static_cast<size_t>(k) * max_nbrs;
    for (int m = 0; m < nn; ++m) {
      const int j = g_H_nbr[row + m];
      const real h_coul = g_H_val[row + m] * ele_over_qeq;
      const real hq = h_coul * r_ldg(&g_q[j]);
      real xkj = static_cast<real>(r_ldg(&g_x[j]) - xk);
      real ykj = static_cast<real>(r_ldg(&g_y[j]) - yk);
      real zkj = static_cast<real>(r_ldg(&g_z[j]) - zk);
      apply_mic(box, xkj, ykj, zkj);
      hq_sum += hq;
      px += real(0.5) * xkj * hq;
      py += real(0.5) * ykj * hq;
      pz += real(0.5) * zkj * hq;
    }
  }

  const real gk = sbp.chi + sbp.eta * qk + hq_sum;
  px += static_cast<real>(xk) * gk;
  py += static_cast<real>(yk) * gk;
  pz += static_cast<real>(zk) * gk;

  g_adj_b[k] = px;
  g_adj_b[N + k] = py;
  g_adj_b[2 * N + k] = pz;
}

template <typename real>
__global__ void gpu_qeq_single_init(
  const int N,
  const real* __restrict__ g_b,
  const real* __restrict__ g_H_diag_inv,
  real* g_x,
  real* g_r,
  real* g_z,
  real* g_d,
  double* d_scalars)
{
  __shared__ double s_buf0[QEQ_BLOCK_SIZE], s_buf1[QEQ_BLOCK_SIZE];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double l_sig = 0.0, l_bn2 = 0.0;
  if (i < N) {
    const real bi = g_b[i];
    const real zi = bi * g_H_diag_inv[i];
    g_x[i] = real(0.0);
    g_r[i] = bi;
    g_z[i] = zi;
    g_d[i] = zi;
    l_sig = double(bi) * double(zi);
    l_bn2 = double(bi) * double(bi);
  }
  double sig, bn2;
  block_reduce_sum2<QEQ_BLOCK_SIZE>(l_sig, l_bn2, s_buf0, s_buf1, sig, bn2);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[sc_idx(0, SC_OFF_SIG_S)], sig);
    atomicAdd(&d_scalars[SC_BN_S2], bn2);
    atomicAdd(&d_scalars[sc_idx(0, SC_OFF_RN_S2)], bn2);
  }
}

template <typename real>
__global__ void gpu_qeq_single_matvec_dot(
  const int N,
  const int max_nbrs,
  const int p,
  const int next_p,
  const int* __restrict__ g_H_nn,
  const int* __restrict__ g_H_nbr,
  const real* __restrict__ g_H_val,
  const real* __restrict__ g_H_diag,
  const real* __restrict__ g_d,
  real* g_q,
  double* d_scalars)
{
  __shared__ double s_buf[QEQ_BLOCK_SIZE];
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = gtid / QEQ_SPMV_LANES;
  const int lane = gtid & (QEQ_SPMV_LANES - 1);

  if (blockIdx.x == 0 && threadIdx.x < 6)
    d_scalars[sc_idx(next_p, threadIdx.x)] = 0.0;

  real qi = real(0.0);
  if (i < N) {
    const int nn = g_H_nn[i];
    const size_t row = static_cast<size_t>(i) * max_nbrs;
    for (int m = lane; m < nn; m += QEQ_SPMV_LANES) {
      qi += g_H_val[row + m] * r_ldg(&g_d[g_H_nbr[row + m]]);
    }
  }
  qi = subwarp_reduce_sum<QEQ_SPMV_LANES>(qi);

  double l_dq = 0.0;
  if (i < N && lane == 0) {
    const real di = g_d[i];
    qi += g_H_diag[i] * di;
    g_q[i] = qi;
    l_dq = double(di) * double(qi);
  }
  const double dq = block_reduce_sum<QEQ_BLOCK_SIZE>(l_dq, s_buf);
  if (threadIdx.x == 0)
    atomicAdd(&d_scalars[sc_idx(p, SC_OFF_DQ_S)], dq);
}

template <typename real>
__global__ void gpu_qeq_single_update_xr_dot(
  const int N,
  const int p,
  const int next_p,
  const real* __restrict__ g_H_diag_inv,
  const real* __restrict__ g_d,
  const real* __restrict__ g_q,
  real* g_x,
  real* g_r,
  real* g_z,
  double* d_scalars)
{
  __shared__ double s_buf0[QEQ_BLOCK_SIZE], s_buf1[QEQ_BLOCK_SIZE];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const double dq = d_scalars[sc_idx(p, SC_OFF_DQ_S)];
  const real alpha =
    (fabs(dq) > 1.0e-30) ? static_cast<real>(d_scalars[sc_idx(p, SC_OFF_SIG_S)] / dq) : real(0.0);

  double l_sig = 0.0, l_rn = 0.0;
  if (i < N) {
    g_x[i] += alpha * g_d[i];
    const real ri = g_r[i] - alpha * g_q[i];
    const real zi = ri * g_H_diag_inv[i];
    g_r[i] = ri;
    g_z[i] = zi;
    l_sig = double(ri) * double(zi);
    l_rn = double(ri) * double(ri);
  }
  double sig, rn;
  block_reduce_sum2<QEQ_BLOCK_SIZE>(l_sig, l_rn, s_buf0, s_buf1, sig, rn);
  if (threadIdx.x == 0) {
    atomicAdd(&d_scalars[sc_idx(next_p, SC_OFF_SIG_S)], sig);
    atomicAdd(&d_scalars[sc_idx(next_p, SC_OFF_RN_S2)], rn);
  }
}

template <typename real>
__global__ void gpu_qeq_single_update_d(
  const int N,
  const int p,
  const int next_p,
  const real* __restrict__ g_z,
  real* g_d,
  const double* __restrict__ d_scalars)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  const double so = d_scalars[sc_idx(p, SC_OFF_SIG_S)];
  const real beta = (fabs(so) > 1.0e-30)
                      ? static_cast<real>(d_scalars[sc_idx(next_p, SC_OFF_SIG_S)] / so)
                      : real(0.0);
  g_d[i] = g_z[i] + beta * g_d[i];
}

template <typename real>
__global__ void gpu_qeq_sum_vec(const int N, const real* __restrict__ g_v, double* d_sum)
{
  __shared__ double s_buf[QEQ_BLOCK_SIZE];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const double lv = (i < N) ? double(g_v[i]) : 0.0;
  const double s = block_reduce_sum<QEQ_BLOCK_SIZE>(lv, s_buf);
  if (threadIdx.x == 0)
    atomicAdd(d_sum, s);
}

template <typename real>
__global__ void gpu_qeq_project_neutral(
  const int N,
  const double* __restrict__ d_sum_y,
  const double sum_t,
  const real* __restrict__ g_t,
  real* g_y)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  const real c = (fabs(sum_t) > 1.0e-30) ? static_cast<real>((*d_sum_y) / sum_t) : real(0.0);
  g_y[i] -= c * g_t[i];
}

} // namespace

template <typename real>
void ReaxFFEngine<real>::solve_qeq(
  Box& box,
  bool is_small_box,
  const ExpandedBox& ebox,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<int>& NN,
  const GPU_Vector<int>& NL)
{
  const int N = num_atoms_;
  const int grid = (N + QEQ_BLOCK_SIZE - 1) / QEQ_BLOCK_SIZE;
  const int atoms_per_block = QEQ_BLOCK_SIZE / QEQ_SPMV_LANES;
  const int spmv_grid = (N + atoms_per_block - 1) / atoms_per_block;

  for (;;) {
    CHECK(gpuMemset(qeq_scalars_.data(), 0, sizeof(double) * 24));
    CHECK(gpuMemset(overflow_flags_.data(), 0, sizeof(int)));

    if (is_small_box) {
      gpu_qeq_build_H_and_init<real, true><<<grid, QEQ_BLOCK_SIZE>>>(
        d_params_,
        N,
        box,
        ebox,
        qeq_hist_count_,
        nullptr,
        nullptr,
        type.data(),
        position.data(),
        position.data() + N,
        position.data() + 2 * N,
        qeq_s_hist_.data(),
        qeq_t_hist_.data(),
        qeq_H_nn_.data(),
        qeq_H_nbr_.data(),
        qeq_H_val_.data(),
        qeq_H_diag_.data(),
        qeq_H_diag_inv_.data(),
        qeq_s_.data(),
        qeq_t_.data(),
        qeq_scalars_.data(),
        overflow_flags_.data());
    } else {
      gpu_qeq_build_H_and_init<real, false><<<grid, QEQ_BLOCK_SIZE>>>(
        d_params_,
        N,
        box,
        ebox,
        qeq_hist_count_,
        NN.data(),
        NL.data(),
        type.data(),
        position.data(),
        position.data() + N,
        position.data() + 2 * N,
        qeq_s_hist_.data(),
        qeq_t_hist_.data(),
        qeq_H_nn_.data(),
        qeq_H_nbr_.data(),
        qeq_H_val_.data(),
        qeq_H_diag_.data(),
        qeq_H_diag_inv_.data(),
        qeq_s_.data(),
        qeq_t_.data(),
        qeq_scalars_.data(),
        overflow_flags_.data());
    }
    GPU_CHECK_KERNEL

    int h_ov = 0;
    overflow_flags_.copy_to_host(&h_ov, 1);
    if (h_ov == 0)
      break;

    ff_typed_.ctrl.max_nbrs *= 2;
    d_params_.ctrl.max_nbrs = ff_typed_.ctrl.max_nbrs;
    const size_t cap = static_cast<size_t>(N) * static_cast<size_t>(ff_typed_.ctrl.max_nbrs);
    qeq_H_nbr_.resize(cap, 0);
    qeq_H_val_.resize(cap, real(0.0));
  }

  const int max_nbrs = d_params_.ctrl.max_nbrs;

  gpu_qeq_dual_init_res<real><<<spmv_grid, QEQ_BLOCK_SIZE>>>(
    d_params_,
    N,
    max_nbrs,
    type.data(),
    qeq_H_nn_.data(),
    qeq_H_nbr_.data(),
    qeq_H_val_.data(),
    qeq_H_diag_.data(),
    qeq_H_diag_inv_.data(),
    qeq_s_.data(),
    qeq_t_.data(),
    qeq_r_s_.data(),
    qeq_r_t_.data(),
    qeq_z_s_.data(),
    qeq_z_t_.data(),
    qeq_d_s_.data(),
    qeq_d_t_.data(),
    qeq_scalars_.data());
  GPU_CHECK_KERNEL

  const double tol2 = double(d_params_.ctrl.qeq_tol) * double(d_params_.ctrl.qeq_tol);
  const int check_freq = d_params_.ctrl.qeq_check_freq;
  double h_sc[20] = {0.0};
  bool converged = false;
  int final_next_p = 0;

  for (int iter = 0; iter < d_params_.ctrl.qeq_maxiter; ++iter) {
    const int p = iter & 1;
    const int next_p = p ^ 1;
    final_next_p = next_p;

    gpu_qeq_dual_matvec_dot<real><<<spmv_grid, QEQ_BLOCK_SIZE>>>(
      N,
      max_nbrs,
      p,
      next_p,
      qeq_H_nn_.data(),
      qeq_H_nbr_.data(),
      qeq_H_val_.data(),
      qeq_H_diag_.data(),
      qeq_d_s_.data(),
      qeq_d_t_.data(),
      qeq_q_s_.data(),
      qeq_q_t_.data(),
      qeq_scalars_.data());

    gpu_qeq_dual_update_xr_dot<real><<<grid, QEQ_BLOCK_SIZE>>>(
      N,
      p,
      next_p,
      qeq_H_diag_inv_.data(),
      qeq_d_s_.data(),
      qeq_d_t_.data(),
      qeq_q_s_.data(),
      qeq_q_t_.data(),
      qeq_s_.data(),
      qeq_t_.data(),
      qeq_r_s_.data(),
      qeq_r_t_.data(),
      qeq_z_s_.data(),
      qeq_z_t_.data(),
      qeq_scalars_.data());

    gpu_qeq_dual_update_d<real><<<grid, QEQ_BLOCK_SIZE>>>(
      N,
      p,
      next_p,
      qeq_z_s_.data(),
      qeq_z_t_.data(),
      qeq_d_s_.data(),
      qeq_d_t_.data(),
      qeq_scalars_.data());
    GPU_CHECK_KERNEL

    if ((iter + 1) % check_freq == 0 || iter + 1 == d_params_.ctrl.qeq_maxiter) {
      qeq_scalars_.copy_to_host(h_sc, 20);
      const double bns2 = h_sc[SC_BN_S2];
      const double bnt2 = h_sc[SC_BN_T2];
      const double rns2 = h_sc[sc_idx(next_p, SC_OFF_RN_S2)];
      const double rnt2 = h_sc[sc_idx(next_p, SC_OFF_RN_T2)];
      if (
        !std::isfinite(bns2) || !std::isfinite(bnt2) || !std::isfinite(rns2) ||
        !std::isfinite(rnt2)) {
        qeq_hist_count_ = 0;
        PRINT_INPUT_ERROR("ReaxFF QEq produced non-finite residuals.\n");
      }
      const bool conv_s = (bns2 < 1.0e-30) || (rns2 <= tol2 * bns2);
      const bool conv_t = (bnt2 < 1.0e-30) || (rnt2 <= tol2 * bnt2);
      if (conv_s && conv_t) {
        converged = true;
        break;
      }
    }
  }

  if (!converged) {
    const double rel_s = (h_sc[SC_BN_S2] > 1.0e-30)
                           ? std::sqrt(h_sc[sc_idx(final_next_p, SC_OFF_RN_S2)] / h_sc[SC_BN_S2])
                           : 0.0;
    const double rel_t = (h_sc[SC_BN_T2] > 1.0e-30)
                           ? std::sqrt(h_sc[sc_idx(final_next_p, SC_OFF_RN_T2)] / h_sc[SC_BN_T2])
                           : 0.0;
    qeq_hist_count_ = 0;
    char msg[256];
    std::snprintf(
      msg,
      sizeof(msg),
      "ReaxFF QEq failed to converge within %d iterations (rel_res_s=%.3e, rel_res_t=%.3e, "
      "tol=%.3e).\n",
      d_params_.ctrl.qeq_maxiter,
      rel_s,
      rel_t,
      double(d_params_.ctrl.qeq_tol));
    PRINT_INPUT_ERROR(msg);
  }

  gpu_qeq_push_hist_and_sum<real><<<grid, QEQ_BLOCK_SIZE>>>(
    N, qeq_s_.data(), qeq_t_.data(), qeq_s_hist_.data(), qeq_t_hist_.data(), qeq_scalars_.data());
  if (qeq_hist_count_ < QEQ_HIST_LEN)
    ++qeq_hist_count_;

  gpu_qeq_combine_charges<real><<<grid, QEQ_BLOCK_SIZE>>>(
    N, qeq_scalars_.data(), qeq_s_.data(), qeq_t_.data(), charge_.data(), charge_float_.data());
  GPU_CHECK_KERNEL
}

template <typename real>
void ReaxFFEngine<real>::solve_qeq_virial_adjoint(
  Box& box,
  bool is_small_box,
  const ExpandedBox& ebox,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position)
{
  if (box.pbc_x != 0 || box.pbc_y != 0 || box.pbc_z != 0) {
    PRINT_INPUT_ERROR(
      "ReaxFF per-atom virial / heat-current diagnostics with dynamic QEq (qeq 1) are currently "
      "only supported for non-periodic systems (pbc 0 0 0). Use qeq 0 for periodic per-atom "
      "virial / heat-current calculations, or disable per-atom virial output for periodic QEq MD.");
  }

  const int N = num_atoms_;
  const int max_nbrs = d_params_.ctrl.max_nbrs;
  const int grid = (N + QEQ_BLOCK_SIZE - 1) / QEQ_BLOCK_SIZE;
  const int atoms_per_block = QEQ_BLOCK_SIZE / QEQ_SPMV_LANES;
  const int spmv_grid = (N + atoms_per_block - 1) / atoms_per_block;

  double h_sum_t = 0.0;
  qeq_scalars_.copy_to_host(&h_sum_t, 1, SC_SUM_T);

  if (is_small_box) {
    gpu_qeq_build_adjoint_rhs<real, true><<<grid, QEQ_BLOCK_SIZE>>>(
      d_params_,
      N,
      max_nbrs,
      box,
      ebox,
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      charge_.data(),
      qeq_H_nn_.data(),
      qeq_H_nbr_.data(),
      qeq_H_val_.data(),
      qeq_adj_b_.data());
  } else {
    gpu_qeq_build_adjoint_rhs<real, false><<<grid, QEQ_BLOCK_SIZE>>>(
      d_params_,
      N,
      max_nbrs,
      box,
      ebox,
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      charge_.data(),
      qeq_H_nn_.data(),
      qeq_H_nbr_.data(),
      qeq_H_val_.data(),
      qeq_adj_b_.data());
  }
  GPU_CHECK_KERNEL

  const double tol2 = double(d_params_.ctrl.qeq_tol) * double(d_params_.ctrl.qeq_tol);
  const int check_freq = d_params_.ctrl.qeq_check_freq;

  for (int alpha = 0; alpha < 3; ++alpha) {
    real* b_ptr = qeq_adj_b_.data() + static_cast<size_t>(alpha) * N;
    real* lam_ptr = qeq_adj_lam_.data() + static_cast<size_t>(alpha) * N;

    CHECK(gpuMemset(qeq_scalars_.data(), 0, sizeof(double) * 24));
    gpu_qeq_single_init<real><<<grid, QEQ_BLOCK_SIZE>>>(
      N,
      b_ptr,
      qeq_H_diag_inv_.data(),
      lam_ptr,
      qeq_r_s_.data(),
      qeq_z_s_.data(),
      qeq_d_s_.data(),
      qeq_scalars_.data());
    GPU_CHECK_KERNEL

    double h_sc[20] = {0.0};
    bool adj_converged = false;
    int final_next_p = 1;
    for (int iter = 0; iter < d_params_.ctrl.qeq_maxiter; ++iter) {
      const int p = iter & 1;
      const int next_p = p ^ 1;
      final_next_p = next_p;

      gpu_qeq_single_matvec_dot<real><<<spmv_grid, QEQ_BLOCK_SIZE>>>(
        N,
        max_nbrs,
        p,
        next_p,
        qeq_H_nn_.data(),
        qeq_H_nbr_.data(),
        qeq_H_val_.data(),
        qeq_H_diag_.data(),
        qeq_d_s_.data(),
        qeq_q_s_.data(),
        qeq_scalars_.data());

      gpu_qeq_single_update_xr_dot<real><<<grid, QEQ_BLOCK_SIZE>>>(
        N,
        p,
        next_p,
        qeq_H_diag_inv_.data(),
        qeq_d_s_.data(),
        qeq_q_s_.data(),
        lam_ptr,
        qeq_r_s_.data(),
        qeq_z_s_.data(),
        qeq_scalars_.data());

      gpu_qeq_single_update_d<real><<<grid, QEQ_BLOCK_SIZE>>>(
        N, p, next_p, qeq_z_s_.data(), qeq_d_s_.data(), qeq_scalars_.data());
      GPU_CHECK_KERNEL

      if ((iter + 1) % check_freq == 0 || iter + 1 == d_params_.ctrl.qeq_maxiter) {
        qeq_scalars_.copy_to_host(h_sc, 20);
        const double bn2 = h_sc[SC_BN_S2];
        const double rn2 = h_sc[sc_idx(next_p, SC_OFF_RN_S2)];
        if (!std::isfinite(bn2) || !std::isfinite(rn2)) {
          char msg[256];
          std::snprintf(
            msg,
            sizeof(msg),
            "ReaxFF QEq virial adjoint solver (axis %d) produced non-finite residual at iteration "
            "%d.\n",
            alpha,
            iter + 1);
          PRINT_INPUT_ERROR(msg);
        }
        if (bn2 < 1.0e-30 || rn2 <= tol2 * bn2) {
          adj_converged = true;
          break;
        }
      }
    }

    if (!adj_converged) {
      const double bn2 = h_sc[SC_BN_S2];
      const double rn2 = h_sc[sc_idx(final_next_p, SC_OFF_RN_S2)];
      const double rel = (bn2 > 1.0e-30) ? std::sqrt(rn2 / bn2) : 0.0;
      char msg[256];
      std::snprintf(
        msg,
        sizeof(msg),
        "ReaxFF QEq virial adjoint solver (axis %d) failed to converge within %d iterations "
        "(rel_res=%.3e, tol=%.3e).\n",
        alpha,
        d_params_.ctrl.qeq_maxiter,
        rel,
        double(d_params_.ctrl.qeq_tol));
      PRINT_INPUT_ERROR(msg);
    }

    CHECK(gpuMemset(qeq_scalars_.data() + SC_SUM_S, 0, sizeof(double)));
    gpu_qeq_sum_vec<real><<<grid, QEQ_BLOCK_SIZE>>>(N, lam_ptr, qeq_scalars_.data() + SC_SUM_S);
    gpu_qeq_project_neutral<real><<<grid, QEQ_BLOCK_SIZE>>>(
      N, qeq_scalars_.data() + SC_SUM_S, h_sum_t, qeq_t_.data(), lam_ptr);
    GPU_CHECK_KERNEL
  }
}

template void ReaxFFEngine<float>::solve_qeq(
  Box&,
  bool,
  const ExpandedBox&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&);
template void ReaxFFEngine<double>::solve_qeq(
  Box&,
  bool,
  const ExpandedBox&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&);
template void ReaxFFEngine<float>::solve_qeq_virial_adjoint(
  Box&, bool, const ExpandedBox&, const GPU_Vector<int>&, const GPU_Vector<double>&);
template void ReaxFFEngine<double>::solve_qeq_virial_adjoint(
  Box&, bool, const ExpandedBox&, const GPU_Vector<int>&, const GPU_Vector<double>&);

} // namespace reaxff
