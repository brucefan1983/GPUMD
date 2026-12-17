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
ReaxFF interface for GPUMD

Major contributors:
  Benrui Tang: Initial implementation.
------------------------------------------------------------------------------*/

#include "reaxff_engine.cuh"
#include "reaxff_math.cuh"
#include "reaxff_qeq_partition.cuh"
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

template <typename real>
__global__ void gpu_qeq_build_H_and_init(
  const DeviceParamsT<real> params,
  const int N,
  const Box box,
  const int hist_count,
  const size_t stride,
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
  double* d_scalars)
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

    const int nn = g_NN[i];
    for (int m = 0; m < nn; ++m) {
      const int j = g_NL[stride * m + i];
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
  const real u,
  const real* __restrict__ g_s,
  const real* __restrict__ g_t,
  real* q_real,
  float* q_float)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const real qi = g_s[i] - u * g_t[i];
  q_real[i] = qi;
  q_float[i] = static_cast<float>(qi);
}

} // namespace

template <typename real>
QEqResult ReaxFFEngine<real>::compute_charges(
  Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& position)
{
  if (
    !d_params_.ctrl.qeq_flag || type.size() != size_t(num_atoms_) ||
    position.size() != size_t(num_atoms_) * 3)
    PRINT_INPUT_ERROR("Invalid ReaxFF QEq input.");
  neighbor_manager_.update(num_atoms_, box, position);
  return solve_qeq(
    box,
    type,
    position,
    neighbor_manager_.get_candidate_NN(),
    neighbor_manager_.get_candidate_NL());
}

template <typename real>
QEqResult ReaxFFEngine<real>::solve_qeq(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<int>& NN,
  const GPU_Vector<int>& NL)
{
  const int N = num_atoms_;
  const int grid = (N + QEQ_BLOCK_SIZE - 1) / QEQ_BLOCK_SIZE;
  const int atoms_per_block = QEQ_BLOCK_SIZE / QEQ_SPMV_LANES;
  const int spmv_grid = (N + atoms_per_block - 1) / atoms_per_block;

  CHECK(gpuMemset(qeq_scalars_.data(), 0, sizeof(double) * 24));

  gpu_qeq_build_H_and_init<real><<<grid, QEQ_BLOCK_SIZE>>>(
    d_params_,
    N,
    box,
    qeq_hist_count_,
    N,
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
    qeq_scalars_.data());
  GPU_CHECK_KERNEL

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
  QEqResult result{};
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
        result.iterations = iter + 1;
        result.residual_s = bns2 < 1.e-30 ? 0.0 : std::sqrt(rns2 / bns2);
        result.residual_t = std::sqrt(rnt2 / bnt2);
        break;
      }
    }
  }

  if (!result.iterations) {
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
  GPU_CHECK_KERNEL

  double h_sum_st[2] = {0.0, 0.0};
  qeq_scalars_.copy_to_host(h_sum_st, 2, SC_SUM_S);
  if (
    !std::isfinite(h_sum_st[0]) || !std::isfinite(h_sum_st[1]) ||
    std::fabs(h_sum_st[1]) <= 1.0e-30) {
    qeq_hist_count_ = 0;
    PRINT_INPUT_ERROR("ReaxFF QEq encountered degenerate or non-finite sum(t); cannot enforce "
                      "charge neutrality.\n");
  }
  if (qeq_hist_count_ < QEQ_HIST_LEN)
    ++qeq_hist_count_;

  const real u = static_cast<real>(h_sum_st[0] / h_sum_st[1]);
  gpu_qeq_combine_charges<real><<<grid, QEQ_BLOCK_SIZE>>>(
    N, u, qeq_s_.data(), qeq_t_.data(), charge_.data(), charge_float_.data());
  GPU_CHECK_KERNEL
  result.sum_t = h_sum_st[1];
  return result;
}

namespace
{
template <typename real, bool save>
__global__ void
remap_history(int n, int atoms, int offset, const int* order, real* packed, real* all)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n)
    return;
  const int id = order ? order[offset + i] : i;
  for (size_t h = 0; h < 2 * QEQ_HIST_LEN; h++) {
    if (save)
      all[h * atoms + id] = packed[h * n + i];
    else
      packed[h * n + i] = all[h * atoms + id];
  }
}
} // namespace

template <typename real>
PartitionQEq<real>::PartitionQEq(const ForceFieldHost& ff) : f_(convert_force_field<real>(ff))
{
  if (!f_.ctrl.qeq_flag)
    PRINT_INPUT_ERROR("Partition QEq requires qeq 1.");
}

template <typename real>
int PartitionQEq<real>::Local::grid() const
{
  return (owned - 1) / QEQ_BLOCK_SIZE + 1;
}
template <typename real>
int PartitionQEq<real>::Local::spmv_grid() const
{
  return (owned - 1) / (QEQ_BLOCK_SIZE / QEQ_SPMV_LANES) + 1;
}

template <typename real>
void PartitionQEq<real>::Local::reserve(const ForceFieldTyped<real>& f, int n)
{
  if (!scalars.size()) {
    scalars.resize(24);
    sbp.resize(f.sbp.size());
    sbp.copy_from_host(f.sbp.data());
    tbp.resize(f.tbp.size());
    tbp.copy_from_host(f.tbp.data());
    if (!f.lr_table.empty()) {
      table.resize(f.lr_table.size());
      table.copy_from_host(f.lr_table.data());
    }
    params.sbp = sbp.data();
    params.tbp = tbp.data();
    params.lr_table = table.data();
    params.ctrl = f.ctrl;
    params.num_ff_types = f.num_ff_types;
    params.num_gpumd_types = f.num_gpumd_types;
    std::copy_n(f.type_map, MAX_GPUMD_TYPES, params.type_map);
  }
  if (nn.size() < size_t(owned)) {
    const size_t rows = owned;
    nn.resize(rows);
    nbr.resize(rows * f.ctrl.max_nbrs);
    val.resize(rows * f.ctrl.max_nbrs);
    diag.resize(rows);
    inv.resize(rows);
    r_s.resize(rows);
    r_t.resize(rows);
    z_s.resize(rows);
    z_t.resize(rows);
    q_s.resize(rows);
    q_t.resize(rows);
    history.resize(rows * 2 * QEQ_HIST_LEN);
  }
  if (s.size() < size_t(n)) {
    s.resize(n);
    t.resize(n);
    d_s.resize(n);
    d_t.resize(n);
    charge.resize(n);
    exported.resize(n);
  }
}

template <typename real>
void PartitionQEq<real>::migrate(Partition::Step& step, bool save, const int* order)
{
  CHECK(gpuSetDevice(0));
  const size_t fields = 2 * QEQ_HIST_LEN;
  if (saved_.size() < atoms_ * fields)
    saved_.resize(atoms_ * fields);
  auto transfer = step.transfer(save);
  for (int p = transfer.first(); p >= 0; p = transfer.next(p)) {
    auto& d = transfer.data(p);
    auto& a = local_[p];
    if (!a.owned)
      continue;
    const size_t bytes = a.owned * fields * sizeof(real);
    if (d.device && d.buffer.size() * sizeof(double) < bytes)
      PRINT_INPUT_ERROR("Insufficient partition buffer for QEq history.");
    real* packed = d.device ? reinterpret_cast<real*>(d.buffer.data()) : a.history.data();
    if (save && d.device) {
      CHECK(gpuSetDevice(d.device));
      d.receive(packed, a.history.data(), bytes);
      d.wait_local();
    }
    if (save) {
      remap_history<real, true><<<a.grid(), QEQ_BLOCK_SIZE, 0, d.transfer>>>(
        a.owned, atoms_, a.offset, order, packed, saved_.data());
      GPU_CHECK_KERNEL
    } else {
      remap_history<real, false><<<a.grid(), QEQ_BLOCK_SIZE, 0, d.transfer>>>(
        a.owned, atoms_, a.offset, order, packed, saved_.data());
      GPU_CHECK_KERNEL
      if (d.device) {
        d.wait_local();
        d.send(a.history.data(), packed, bytes);
      }
    }
  }
}

template <typename real>
void PartitionQEq<real>::prepare(Partition::Step& step)
{
  if (parts_ && parts_ != step.num_partitions())
    PRINT_INPUT_ERROR("QEq partition count changed.");
  if (parts_ && step.stream(0) != local_[0].stream)
    PRINT_INPUT_ERROR("QEq partition instance changed.");
  if (generation_ == step.generation() && parts_)
    return;
  if (atoms_ != step.num_atoms())
    history_ = 0;
  if (history_)
    migrate(step, true, order_.data());
  atoms_ = step.num_atoms();
  parts_ = step.num_partitions();
  generation_ = step.generation();
  comm_.prepare(step);
  for (int p = 0; p < parts_; p++) {
    const auto& layout = step.layout(p);
    auto& a = local_[p];
    a.owned = layout.num_owned();
    a.offset = layout.owned.global_offset;
    a.stream = step.stream(p);
    if (!a.owned)
      continue;
    CHECK(gpuSetDevice(step.device(p)));
    a.reserve(f_, layout.num_local());
    if (!history_)
      a.history.fill_async(real(0), a.stream);
  }
  CHECK(gpuSetDevice(0));
  if (history_)
    migrate(step, false, step.order());
  if (step.order()) {
    if (order_.size() != size_t(atoms_))
      order_.resize(atoms_);
    order_.copy_from_device(step.order());
  }
}

template <typename real>
void PartitionQEq<real>::read(double* result, int start, int count)
{
  auto& r = local_[comm_.root()];
  r.select();
  CHECK(gpuMemcpyAsync(
    result, r.scalars.data() + start, sizeof(double) * count, gpuMemcpyDeviceToHost, r.stream));
  CHECK(gpuStreamSynchronize(r.stream));
}

template <typename real>
QEqResult PartitionQEq<real>::solve(Partition::Step& step, const Box& box)
{
  prepare(step);
  real *s[limit]{}, *t[limit]{}, *ds[limit]{}, *dt[limit]{};
  double* fields[limit]{};
  for (int p = 0; p < parts_; ++p) {
    auto& a = local_[p];
    if (!a.owned)
      continue;
    const auto view = step.local(p);
    const auto& nb = view.neighbors;
    const size_t stride = view.atoms.position.size() / 3;
    const double* x = view.atoms.position.data();
    s[p] = a.s.data();
    t[p] = a.t.data();
    ds[p] = a.d_s.data();
    dt[p] = a.d_t.data();
    fields[p] = a.scalars.data();
    a.scalars.fill_async(0.0, a.stream);
    gpu_qeq_build_H_and_init<real><<<a.grid(), QEQ_BLOCK_SIZE, 0, a.stream>>>(
      a.params,
      a.owned,
      box,
      history_,
      nb.stride(),
      nb.NN.data(),
      nb.NL.data(),
      view.atoms.type.data(),
      x,
      x + stride,
      x + 2 * stride,
      a.history.data(),
      a.t_history(),
      a.nn.data(),
      a.nbr.data(),
      a.val.data(),
      a.diag.data(),
      a.inv.data(),
      s[p],
      t[p],
      fields[p]);
    GPU_CHECK_KERNEL
  }
  const auto& ctrl = f_.ctrl;
  comm_.exchange(s, t);
  for (int p = 0; p < parts_; ++p) {
    auto& a = local_[p];
    if (!a.owned)
      continue;
    const auto view = step.local(p);
    gpu_qeq_dual_init_res<real><<<a.spmv_grid(), QEQ_BLOCK_SIZE, 0, a.stream>>>(
      a.params,
      a.owned,
      ctrl.max_nbrs,
      view.atoms.type.data(),
      a.nn.data(),
      a.nbr.data(),
      a.val.data(),
      a.diag.data(),
      a.inv.data(),
      s[p],
      t[p],
      a.r_s.data(),
      a.r_t.data(),
      a.z_s.data(),
      a.z_t.data(),
      ds[p],
      dt[p],
      fields[p]);
    GPU_CHECK_KERNEL
  }
  comm_.sum(fields, 0, SC_BANK_BASE + 2);
  QEqResult result{};
  const double tol2 = double(ctrl.qeq_tol) * double(ctrl.qeq_tol);
  for (int iter = 0; iter < ctrl.qeq_maxiter; iter++) {
    const int bank = iter & 1, next = bank ^ 1;
    comm_.exchange(ds, dt);
    for (int p = 0; p < parts_; ++p) {
      auto& a = local_[p];
      if (!a.owned)
        continue;
      a.select();
      gpu_qeq_dual_matvec_dot<real><<<a.spmv_grid(), QEQ_BLOCK_SIZE, 0, a.stream>>>(
        a.owned,
        ctrl.max_nbrs,
        bank,
        next,
        a.nn.data(),
        a.nbr.data(),
        a.val.data(),
        a.diag.data(),
        ds[p],
        dt[p],
        a.q_s.data(),
        a.q_t.data(),
        fields[p]);
      GPU_CHECK_KERNEL
    }
    comm_.sum(fields, sc_idx(bank, SC_OFF_DQ_S), 2);
    for (int p = 0; p < parts_; ++p) {
      auto& a = local_[p];
      if (!a.owned)
        continue;
      a.select();
      gpu_qeq_dual_update_xr_dot<real><<<a.grid(), QEQ_BLOCK_SIZE, 0, a.stream>>>(
        a.owned,
        bank,
        next,
        a.inv.data(),
        ds[p],
        dt[p],
        a.q_s.data(),
        a.q_t.data(),
        s[p],
        t[p],
        a.r_s.data(),
        a.r_t.data(),
        a.z_s.data(),
        a.z_t.data(),
        fields[p]);
      GPU_CHECK_KERNEL
    }
    const bool check = (iter + 1) % ctrl.qeq_check_freq == 0 || iter + 1 == ctrl.qeq_maxiter;
    comm_.sum(fields, sc_idx(next, SC_OFF_SIG_S), check ? 6 : 2);
    if (check) {
      double h[20];
      read(h, 0, 20);
      const double rs = h[sc_idx(next, SC_OFF_RN_S2)], rt = h[sc_idx(next, SC_OFF_RN_T2)];
      const double bs = h[SC_BN_S2], bt = h[SC_BN_T2];
      if (
        !std::isfinite(rs) || !std::isfinite(rt) || !std::isfinite(bs) || !std::isfinite(bt) ||
        bt != atoms_)
        PRINT_INPUT_ERROR("Partition QEq invalid global residual or atom count.");
      result.residual_s = bs < 1.e-30 ? 0.0 : std::sqrt(rs / bs);
      result.residual_t = std::sqrt(rt / bt);
      if ((bs < 1.e-30 || rs <= tol2 * bs) && rt <= tol2 * bt) {
        result.iterations = iter + 1;
        break;
      }
    }
    for (int p = 0; p < parts_; ++p) {
      auto& a = local_[p];
      if (!a.owned)
        continue;
      a.select();
      gpu_qeq_dual_update_d<real><<<a.grid(), QEQ_BLOCK_SIZE, 0, a.stream>>>(
        a.owned, bank, next, a.z_s.data(), a.z_t.data(), ds[p], dt[p], fields[p]);
      GPU_CHECK_KERNEL
    }
  }
  if (!result.iterations) {
    char msg[256];
    std::snprintf(
      msg,
      sizeof(msg),
      "Partition QEq failed after %d iterations (s=%.3e, t=%.3e, tol=%.3e).",
      ctrl.qeq_maxiter,
      result.residual_s,
      result.residual_t,
      double(ctrl.qeq_tol));
    PRINT_INPUT_ERROR(msg);
  }
  for (int p = 0; p < parts_; ++p) {
    auto& a = local_[p];
    if (!a.owned)
      continue;
    a.select();
    gpu_qeq_push_hist_and_sum<real><<<a.grid(), QEQ_BLOCK_SIZE, 0, a.stream>>>(
      a.owned, s[p], t[p], a.history.data(), a.t_history(), fields[p]);
    GPU_CHECK_KERNEL
  }
  comm_.sum(fields, SC_SUM_S, 2);
  double sums[2];
  read(sums, SC_SUM_S, 2);
  if (!std::isfinite(sums[0]) || !std::isfinite(sums[1]) || std::fabs(sums[1]) <= 1.e-30)
    PRINT_INPUT_ERROR("Partition QEq cannot enforce neutrality.");
  result.sum_t = sums[1];
  history_ = std::min(history_ + 1, QEQ_HIST_LEN);
  const real u = real(sums[0] / sums[1]);
  comm_.exchange(s, t);
  for (int p = 0; p < parts_; p++) {
    auto& a = local_[p];
    if (!a.owned)
      continue;
    a.select();
    const int n = comm_.field_count(p);
    gpu_qeq_combine_charges<real><<<(n - 1) / QEQ_BLOCK_SIZE + 1, QEQ_BLOCK_SIZE, 0, a.stream>>>(
      n, u, s[p], t[p], a.charge.data(), a.exported.data());
    GPU_CHECK_KERNEL
  }
  CHECK(gpuSetDevice(0));
  return result;
}

template class PartitionQEq<float>;
template class PartitionQEq<double>;

template QEqResult
ReaxFFEngine<float>::compute_charges(Box&, const GPU_Vector<int>&, const GPU_Vector<double>&);
template QEqResult
ReaxFFEngine<double>::compute_charges(Box&, const GPU_Vector<int>&, const GPU_Vector<double>&);
template QEqResult ReaxFFEngine<float>::solve_qeq(
  Box&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&);
template QEqResult ReaxFFEngine<double>::solve_qeq(
  Box&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&);

} // namespace reaxff
