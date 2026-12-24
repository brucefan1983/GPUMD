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
#include "reaxff_exchange.cuh"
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

template <typename real>
__global__ void gpu_qeq_build_H_and_init(
  const DeviceParamsT<real> params,
  const int N,
  const Box box,
  const int hist_count,
  const size_t neighbor_stride,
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
      const int j = g_NL[m * neighbor_stride + i];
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

void reduce_qeq_scalars(
  MultiGPU& devices, GPU_Vector<double>* scalars, int offset, int count, double* sum)
{
  double totals[20];
  devices.reduce_sum(scalars, totals, offset + count);
  for (int i = offset; i < offset + count; ++i)
    sum[i] = totals[i];
  for (int k = 0; k < devices.number_of_partitions(); ++k) {
    if (!devices.local_atom(k).number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(devices.device_id(k));
    CHECK(gpuMemcpyAsync(
      scalars[k].data() + offset,
      sum + offset,
      sizeof(double) * count,
      gpuMemcpyHostToDevice,
      devices.stream(k)));
  }
}

} // namespace

template <typename real>
void ReaxFFEngine<real>::solve_qeq(
  MultiGPU* devices, ReaxFFEngine<real>** engines, const Box& box, const Force_Domain* single)
{
  ReaxFFExchange exchange(devices, engines);
  const int partitions = devices ? devices->number_of_partitions() : 1;
  const int atoms_per_block = QEQ_BLOCK_SIZE / QEQ_SPMV_LANES;
  const auto& ctrl = engines[0]->d_params_.ctrl;
  auto& history = engines[0]->qeq_history_;
  int owned[MultiGPU::max_partitions];
  int grid[MultiGPU::max_partitions];
  int spmv_grid[MultiGPU::max_partitions];
  auto& scalars = engines[0]->qeq_scalars_;
  if (scalars.empty())
    scalars.resize(partitions);
  gpuStream_t streams[MultiGPU::max_partitions];
  const int* types[MultiGPU::max_partitions];
  real* s[MultiGPU::max_partitions] = {};
  real* t[MultiGPU::max_partitions] = {};
  real* ds[MultiGPU::max_partitions] = {};
  real* dt[MultiGPU::max_partitions] = {};

  for (int k = 0; k < partitions; ++k) {
    auto& e = *engines[k];
    const auto domain = devices ? devices->partition(k).force_domain(box) : *single;
    streams[k] = domain.stream;
    types[k] = domain.type;
    owned[k] = domain.num_owned;
    const int N = owned[k];
    if (!N)
      continue;
    grid[k] = (N + QEQ_BLOCK_SIZE - 1) / QEQ_BLOCK_SIZE;
    spmv_grid[k] = (N + atoms_per_block - 1) / atoms_per_block;
    s[k] = e.qeq_s_.data();
    t[k] = e.qeq_t_.data();
    ds[k] = e.qeq_d_s_.data();
    dt[k] = e.qeq_d_t_.data();
    gpu_detail::Device_Guard guard(devices ? devices->device_id(k) : 0, devices != nullptr);
    const auto candidates = candidate_list(
      devices ? devices->partition(k).neighbor_manager : e.neighbor_manager_, domain.num_local);
    if (!scalars[k].size())
      scalars[k].resize(24);
    CHECK(gpuMemsetAsync(scalars[k].data(), 0, sizeof(double) * 24, domain.stream));

    gpu_qeq_build_H_and_init<real><<<grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
      e.d_params_,
      N,
      box,
      e.qeq_hist_count_,
      candidates.stride,
      candidates.NN,
      candidates.NL,
      types[k],
      domain.position,
      domain.position + domain.position_stride,
      domain.position + 2 * domain.position_stride,
      history.data(k),
      history.data(k) + size_t(N) * QEQ_HIST_LEN,
      e.qeq_H_nn_.data(),
      e.qeq_H_nbr_.data(),
      e.qeq_H_val_.data(),
      e.qeq_H_diag_.data(),
      e.qeq_H_diag_inv_.data(),
      s[k],
      t[k],
      scalars[k].data());
    GPU_CHECK_KERNEL
  }

  if (devices)
    exchange.forward_values(s, t);
  for (int k = 0; k < partitions; ++k) {
    if (!owned[k])
      continue;
    auto& e = *engines[k];
    gpu_detail::Device_Guard guard(scalars[k].device_id(), devices != nullptr);
    gpu_qeq_dual_init_res<real><<<spmv_grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
      e.d_params_,
      owned[k],
      ctrl.max_nbrs,
      types[k],
      e.qeq_H_nn_.data(),
      e.qeq_H_nbr_.data(),
      e.qeq_H_val_.data(),
      e.qeq_H_diag_.data(),
      e.qeq_H_diag_inv_.data(),
      s[k],
      t[k],
      e.qeq_r_s_.data(),
      e.qeq_r_t_.data(),
      e.qeq_z_s_.data(),
      e.qeq_z_t_.data(),
      ds[k],
      dt[k],
      scalars[k].data());
    GPU_CHECK_KERNEL
  }

  const double tol2 = double(ctrl.qeq_tol) * double(ctrl.qeq_tol);
  const int check_freq = ctrl.qeq_check_freq;
  double h_sc[20] = {0.0};
  bool converged = false;
  int final_next_p = 0;
  if (devices)
    reduce_qeq_scalars(*devices, scalars.data(), 0, sc_idx(0, SC_OFF_RN_T2) + 1, h_sc);

  for (int iter = 0; iter < ctrl.qeq_maxiter; ++iter) {
    const int p = iter & 1;
    const int next_p = p ^ 1;
    final_next_p = next_p;

    if (devices)
      exchange.forward_values(ds, dt);
    for (int k = 0; k < partitions; ++k) {
      if (!owned[k])
        continue;
      auto& e = *engines[k];
      gpu_detail::Device_Guard guard(scalars[k].device_id(), devices != nullptr);
      gpu_qeq_dual_matvec_dot<real><<<spmv_grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
        owned[k],
        ctrl.max_nbrs,
        p,
        next_p,
        e.qeq_H_nn_.data(),
        e.qeq_H_nbr_.data(),
        e.qeq_H_val_.data(),
        e.qeq_H_diag_.data(),
        ds[k],
        dt[k],
        e.qeq_q_s_.data(),
        e.qeq_q_t_.data(),
        scalars[k].data());
      GPU_CHECK_KERNEL
    }

    if (devices)
      reduce_qeq_scalars(*devices, scalars.data(), sc_idx(p, SC_OFF_DQ_S), 2, h_sc);
    for (int k = 0; k < partitions; ++k) {
      if (!owned[k])
        continue;
      auto& e = *engines[k];
      gpu_detail::Device_Guard guard(scalars[k].device_id(), devices != nullptr);
      gpu_qeq_dual_update_xr_dot<real><<<grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
        owned[k],
        p,
        next_p,
        e.qeq_H_diag_inv_.data(),
        ds[k],
        dt[k],
        e.qeq_q_s_.data(),
        e.qeq_q_t_.data(),
        s[k],
        t[k],
        e.qeq_r_s_.data(),
        e.qeq_r_t_.data(),
        e.qeq_z_s_.data(),
        e.qeq_z_t_.data(),
        scalars[k].data());
      GPU_CHECK_KERNEL
    }

    if (devices)
      reduce_qeq_scalars(*devices, scalars.data(), sc_idx(next_p, SC_OFF_SIG_S), 6, h_sc);
    for (int k = 0; k < partitions; ++k) {
      if (!owned[k])
        continue;
      auto& e = *engines[k];
      gpu_detail::Device_Guard guard(scalars[k].device_id(), devices != nullptr);
      gpu_qeq_dual_update_d<real><<<grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
        owned[k], p, next_p, e.qeq_z_s_.data(), e.qeq_z_t_.data(), ds[k], dt[k], scalars[k].data());
      GPU_CHECK_KERNEL
    }

    if ((iter + 1) % check_freq == 0 || iter + 1 == ctrl.qeq_maxiter) {
      if (!devices) {
        scalars[0].copy_to_host_async(h_sc, 20, streams[0]);
        CHECK(gpuStreamSynchronize(streams[0]));
      }
      const double bns2 = h_sc[SC_BN_S2];
      const double bnt2 = h_sc[SC_BN_T2];
      const double rns2 = h_sc[sc_idx(next_p, SC_OFF_RN_S2)];
      const double rnt2 = h_sc[sc_idx(next_p, SC_OFF_RN_T2)];
      if (
        !std::isfinite(bns2) || !std::isfinite(bnt2) || !std::isfinite(rns2) ||
        !std::isfinite(rnt2)) {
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
    char msg[256];
    std::snprintf(
      msg,
      sizeof(msg),
      "ReaxFF QEq failed to converge within %d iterations (rel_res_s=%.3e, rel_res_t=%.3e, "
      "tol=%.3e).\n",
      ctrl.qeq_maxiter,
      rel_s,
      rel_t,
      double(ctrl.qeq_tol));
    PRINT_INPUT_ERROR(msg);
  }

  for (int k = 0; k < partitions; ++k) {
    if (!owned[k])
      continue;
    gpu_detail::Device_Guard guard(scalars[k].device_id(), devices != nullptr);
    gpu_qeq_push_hist_and_sum<real><<<grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
      owned[k],
      s[k],
      t[k],
      history.data(k),
      history.data(k) + size_t(owned[k]) * QEQ_HIST_LEN,
      scalars[k].data());
    GPU_CHECK_KERNEL
  }

  if (devices) {
    devices->reduce_sum(scalars.data(), h_sc, SC_SUM_T + 1);
  } else {
    CHECK(gpuMemcpyAsync(
      h_sc + SC_SUM_S,
      scalars[0].data() + SC_SUM_S,
      2 * sizeof(double),
      gpuMemcpyDeviceToHost,
      streams[0]));
    CHECK(gpuStreamSynchronize(streams[0]));
  }
  if (
    !std::isfinite(h_sc[SC_SUM_S]) || !std::isfinite(h_sc[SC_SUM_T]) ||
    std::fabs(h_sc[SC_SUM_T]) <= 1.0e-30) {
    PRINT_INPUT_ERROR("ReaxFF QEq encountered degenerate or non-finite sum(t); cannot enforce "
                      "charge neutrality.\n");
  }

  const real u = static_cast<real>(h_sc[SC_SUM_S] / h_sc[SC_SUM_T]);
  for (int k = 0; k < partitions; ++k) {
    auto& e = *engines[k];
    if (e.qeq_hist_count_ < QEQ_HIST_LEN)
      ++e.qeq_hist_count_;
    if (!owned[k])
      continue;
    gpu_detail::Device_Guard guard(scalars[k].device_id(), devices != nullptr);
    gpu_qeq_combine_charges<real><<<grid[k], QEQ_BLOCK_SIZE, 0, streams[k]>>>(
      owned[k], u, s[k], t[k], e.charge_.data(), e.charge_float_.data());
    GPU_CHECK_KERNEL
  }
}

template void
ReaxFFEngine<float>::solve_qeq(MultiGPU*, ReaxFFEngine<float>**, const Box&, const Force_Domain*);
template void
ReaxFFEngine<double>::solve_qeq(MultiGPU*, ReaxFFEngine<double>**, const Box&, const Force_Domain*);

} // namespace reaxff
