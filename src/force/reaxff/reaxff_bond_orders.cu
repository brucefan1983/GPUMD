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
#include "reaxff_gpu_utils.cuh"
#include "reaxff_math.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

namespace reaxff
{

namespace
{

constexpr int BO_BLOCK_SIZE = 128;

template <typename real>
static __device__ __forceinline__ void
copy_raw_bond(BondDataT<real>& dst, const BondDataT<real>& src)
{
  dst.nbr = src.nbr;
  dst.d = src.d;
  dst.dx = src.dx;
  dst.dy = src.dy;
  dst.dz = src.dz;
  dst.BO = src.BO;
  dst.BO_s = src.BO_s;
  dst.BO_pi = src.BO_pi;
  dst.BO_pi2 = src.BO_pi2;
  dst.dBOp_s_dr = src.dBOp_s_dr;
  dst.dBOp_pi_dr = src.dBOp_pi_dr;
  dst.dBOp_pi2_dr = src.dBOp_pi2_dr;
}

template <typename real>
static __device__ __forceinline__ void try_record_bond(
  const int i,
  const int j,
  const real xij,
  const real yij,
  const real zij,
  const real r2,
  const TwoBodyParamsT<real>& twbp,
  const real bo_cut,
  const int max_bonds,
  const int* global_id,
  const real max_bo_distance,
  int& nb,
  real& total_bo_p,
  BondDataT<real>* g_bond_list)
{
  const real r = r_sqrt(r2);
  real BO_s, BO_pi, BO_pi2, dBOp_s, dBOp_pi, dBOp_pi2;
  const real BOp =
    eval_uncorrected_bo<real>(r, twbp, bo_cut, BO_s, BO_pi, BO_pi2, dBOp_s, dBOp_pi, dBOp_pi2);
  if (BOp <= real(0.0))
    return;

  if (max_bo_distance > real(0) && r > max_bo_distance) {
    printf("ReaxFF bond exceeds the partition range.\n");
    return;
  }
  if (nb < max_bonds) {
    BondDataT<real>* row = g_bond_list + static_cast<size_t>(i) * max_bonds;
    int slot = nb;
    if (global_id) {
      while (slot > 0 && global_id[row[slot - 1].nbr] > global_id[j]) {
        copy_raw_bond(row[slot], row[slot - 1]);
        --slot;
      }
    } else {
      total_bo_p += BOp;
    }
    BondDataT<real>& b = row[slot];
    b.nbr = j;
    b.d = r;
    b.dx = xij;
    b.dy = yij;
    b.dz = zij;
    b.BO = BOp;
    b.BO_s = BO_s;
    b.BO_pi = BO_pi;
    b.BO_pi2 = BO_pi2;
    b.dBOp_s_dr = dBOp_s;
    b.dBOp_pi_dr = dBOp_pi;
    b.dBOp_pi2_dr = dBOp_pi2;
    row[nb].Cdbo = real(0.0);
    row[nb].Cdbopi = real(0.0);
    row[nb].Cdbopi2 = real(0.0);
    ++nb;
  }
}

template <typename real, bool use_row_major>
__global__ void gpu_build_bond_list_and_uncorrected_bo(
  const DeviceParamsT<real> params,
  const int N,
  const size_t stride,
  const int* __restrict__ global_id,
  const real max_bo_distance,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  int* g_bond_num,
  BondDataT<real>* g_bond_list,
  AtomBondStateT<real>* g_state,
  int* g_hbond_num,
  int* g_hbond_list)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int ti = params.map_type(g_type[i]);
  const SingleBodyParamsT<real>& sbp_i = params.sbp[ti];
  const double xi = g_x[i];
  const double yi = g_y[i];
  const double zi = g_z[i];
  const real bond_cut2 = params.ctrl.bond_cut * params.ctrl.bond_cut;
  const real hbond_cut2 = params.ctrl.hbond_cut * params.ctrl.hbond_cut;
  const int max_bonds = params.ctrl.max_bonds;
  const int max_hbonds = params.ctrl.max_hbonds;

  int nb = 0;
  int nhb = 0;
  real total_bo_p = real(0.0);

  const int nn = g_NN[i];
  const size_t row = static_cast<size_t>(i) * params.ctrl.max_nbrs;
  for (int m = 0; m < nn; ++m) {
    const int j = use_row_major ? g_NL[row + m] : g_NL[stride * m + i];
    real xij = static_cast<real>(r_ldg(&g_x[j]) - xi);
    real yij = static_cast<real>(r_ldg(&g_y[j]) - yi);
    real zij = static_cast<real>(r_ldg(&g_z[j]) - zi);
    apply_mic(box, xij, yij, zij);
    const real r2 = xij * xij + yij * yij + zij * zij;
    if (r2 < real(1.0e-10))
      continue;

    const int tj = params.map_type(g_type[j]);
    if (
      j < N && g_hbond_list != nullptr && sbp_i.p_hbond == 1 && params.sbp[tj].p_hbond == 2 &&
      r2 < hbond_cut2) {
      if (nhb < max_hbonds) {
        g_hbond_list[static_cast<size_t>(i) * max_hbonds + nhb++] = j;
      }
    }
    if (r2 <= bond_cut2) {
      try_record_bond<real>(
        i,
        j,
        xij,
        yij,
        zij,
        r2,
        params.tbp[params.idx2(ti, tj)],
        params.ctrl.bo_cut,
        max_bonds,
        use_row_major ? nullptr : global_id,
        max_bo_distance,
        nb,
        total_bo_p,
        g_bond_list);
    }
  }

  if (!use_row_major && global_id) {
    BondDataT<real>* bonds = g_bond_list + static_cast<size_t>(i) * max_bonds;
    int kept = 0;
    for (int k = 0; k < nb; ++k) {
      total_bo_p += bonds[k].BO;
      if (bonds[k].nbr < N) {
        if (kept != k)
          copy_raw_bond(bonds[kept], bonds[k]);
        ++kept;
      }
    }
    nb = kept;
  }
  g_bond_num[i] = nb;
  if (g_hbond_num != nullptr) {
    g_hbond_num[i] = nhb;
  }

  AtomBondStateT<real> st{};
  st.total_bo_p = total_bo_p;
  st.Delta_p = total_bo_p - sbp_i.valency;
  st.Delta_boc = total_bo_p - sbp_i.valency_val;
  g_state[i] = st;
}

template <typename real>
__global__ void gpu_compute_corrected_bo_and_lp(
  const DeviceParamsT<real> params,
  const int N,
  const int* __restrict__ g_type,
  const int* __restrict__ g_bond_num,
  BondDataT<real>* g_bond_list,
  AtomBondStateT<real>* g_state)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int ti = params.map_type(g_type[i]);
  const SingleBodyParamsT<real>& sbp_i = params.sbp[ti];
  const int max_bonds = params.ctrl.max_bonds;
  const int nb = g_bond_num[i];
  const real Delta_p_i = g_state[i].Delta_p;
  const real Delta_boc_i = g_state[i].Delta_boc;

  real total_bo = real(0.0);
  for (int m = 0; m < nb; ++m) {
    BondDataT<real>& b = g_bond_list[static_cast<size_t>(i) * max_bonds + m];
    const int j = b.nbr;
    const int tj = params.map_type(g_type[j]);

    const int nb_j = g_bond_num[j];
    int sym_idx = -1;
    for (int k = 0; k < nb_j; ++k) {
      const BondDataT<real>& bj = g_bond_list[static_cast<size_t>(j) * max_bonds + k];
      if (
        bj.nbr == i &&
        r_fabs(bj.dx + b.dx) + r_fabs(bj.dy + b.dy) + r_fabs(bj.dz + b.dz) < real(1.0e-4)) {
        sym_idx = k;
        break;
      }
    }
    b.sym_index = sym_idx;

    real BO, BO_s, BO_pi, BO_pi2;
    eval_corrected_bo<real>(
      sbp_i,
      params.sbp[tj],
      params.tbp[params.idx2(ti, tj)],
      params.gp[0],
      params.gp[1],
      Delta_p_i,
      g_state[j].Delta_p,
      Delta_boc_i,
      g_state[j].Delta_boc,
      b.BO_s,
      b.BO_pi,
      b.BO_pi2,
      BO,
      BO_s,
      BO_pi,
      BO_pi2,
      b.C1dbo,
      b.C2dbo,
      b.C3dbo,
      b.C1dbopi,
      b.C2dbopi,
      b.C3dbopi,
      b.C4dbopi,
      b.C1dbopi2,
      b.C2dbopi2,
      b.C3dbopi2,
      b.C4dbopi2);

    b.BO = BO;
    b.BO_s = BO_s;
    b.BO_pi = BO_pi;
    b.BO_pi2 = BO_pi2;
    total_bo += BO;
  }

  eval_atom_lone_pair_state<real>(sbp_i, params.gp[15], total_bo, g_state[i]);
}

template <typename real>
__global__ void gpu_bo_forces_pass1(
  const int N,
  const int max_bonds,
  const int* __restrict__ global_id,
  const int* __restrict__ g_bond_num,
  const BondDataT<real>* __restrict__ g_bond_list,
  AtomBondStateT<real>* g_state,
  real* g_dE_dBOp,
  real* g_dE_dBOp_pi,
  real* g_dE_dBOp_pi2)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int nb = g_bond_num[i];
  const real CdDelta_i = g_state[i].CdDelta;

  for (int m = 0; m < nb; ++m) {
    const size_t idx_ij = static_cast<size_t>(i) * max_bonds + m;
    const BondDataT<real>& b = g_bond_list[idx_ij];
    const int j = b.nbr;
    if (
      (global_id ? global_id[i] > global_id[j] : i > j) || b.sym_index < 0 ||
      (i == j && m >= b.sym_index))
      continue;

    const size_t idx_ji = static_cast<size_t>(j) * max_bonds + b.sym_index;
    const BondDataT<real>& b_sym = g_bond_list[idx_ji];

    const real Cdbo_eff = b.Cdbo + b_sym.Cdbo + CdDelta_i + g_state[j].CdDelta;
    const real Cdbopi_tot = b.Cdbopi + b_sym.Cdbopi;
    const real Cdbopi2_tot = b.Cdbopi2 + b_sym.Cdbopi2;

    g_dE_dBOp[idx_ij] = Cdbo_eff * b.C1dbo + Cdbopi_tot * b.C2dbopi + Cdbopi2_tot * b.C2dbopi2;
    g_dE_dBOp_pi[idx_ij] = Cdbopi_tot * b.C1dbopi;
    g_dE_dBOp_pi2[idx_ij] = Cdbopi2_tot * b.C1dbopi2;

    const real g_i = Cdbo_eff * b.C2dbo + Cdbopi_tot * b.C3dbopi + Cdbopi2_tot * b.C3dbopi2;
    const real g_j = Cdbo_eff * b.C3dbo + Cdbopi_tot * b.C4dbopi + Cdbopi2_tot * b.C4dbopi2;
    atomicAdd(&g_state[i].CdDelta_p, g_i);
    atomicAdd(&g_state[j].CdDelta_p, g_j);
  }
}

template <typename real>
__global__ void gpu_bo_forces_pass2(
  const int N,
  const int max_bonds,
  const int* __restrict__ global_id,
  const int* __restrict__ g_bond_num,
  const BondDataT<real>* __restrict__ g_bond_list,
  const AtomBondStateT<real>* __restrict__ g_state,
  const real* __restrict__ g_dE_dBOp,
  const real* __restrict__ g_dE_dBOp_pi,
  const real* __restrict__ g_dE_dBOp_pi2,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int nb = g_bond_num[i];
  const real CdDelta_p_i = g_state[i].CdDelta_p;
  const real k2e = kcal_to_ev<real>();

  for (int m = 0; m < nb; ++m) {
    const size_t idx_ij = static_cast<size_t>(i) * max_bonds + m;
    const BondDataT<real>& b = g_bond_list[idx_ij];
    const int j = b.nbr;
    if (
      (global_id ? global_id[i] > global_id[j] : i > j) || b.sym_index < 0 ||
      (i == j && m >= b.sym_index))
      continue;
    if (b.d <= real(1.0e-10))
      continue;

    const real dBOp_sum = b.dBOp_s_dr + b.dBOp_pi_dr + b.dBOp_pi2_dr;
    const real dE_dBOp_tot = g_dE_dBOp[idx_ij] + CdDelta_p_i + g_state[j].CdDelta_p;
    const real dE_dr_ev = (dE_dBOp_tot * dBOp_sum + g_dE_dBOp_pi[idx_ij] * b.dBOp_pi_dr +
                           g_dE_dBOp_pi2[idx_ij] * b.dBOp_pi2_dr) *
                          k2e;

    const real inv_d = real(1.0) / b.d;
    const real ux = b.dx * inv_d;
    const real uy = b.dy * inv_d;
    const real uz = b.dz * inv_d;

    if (r_fabs(dE_dr_ev) > real(0.0)) {
      const real gx = dE_dr_ev * ux;
      const real gy = dE_dr_ev * uy;
      const real gz = dE_dr_ev * uz;
      add_pair_force_virial<real>(
        i, j, N, b.dx, b.dy, b.dz, gx, gy, gz, g_fx, g_fy, g_fz, g_virial);
    }
  }
}

template <typename real, typename... Args>
void launch_bond_list(bool row_major, int grid, gpuStream_t stream, Args... args)
{
  if (row_major)
    gpu_build_bond_list_and_uncorrected_bo<real, true><<<grid, BO_BLOCK_SIZE, 0, stream>>>(args...);
  else
    gpu_build_bond_list_and_uncorrected_bo<real, false>
      <<<grid, BO_BLOCK_SIZE, 0, stream>>>(args...);
}

} // namespace

template <typename real>
void ReaxFFEngine<real>::compute_bond_orders(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<int>& NN,
  const GPU_Vector<int>& NL)
{
  const int N = num_atoms_;
  const int grid = (N + BO_BLOCK_SIZE - 1) / BO_BLOCK_SIZE;

  int* hb_num_ptr = has_hbonds_ ? hbond_num_.data() : nullptr;
  int* hb_list_ptr = has_hbonds_ ? hbond_list_.data() : nullptr;
  const bool use_qeq_nbr = !global_id_.size() && (d_params_.ctrl.qeq_flag != 0) &&
                           (d_params_.ctrl.nonb_cut > d_params_.ctrl.bond_cut) &&
                           (!has_hbonds_ || d_params_.ctrl.nonb_cut >= d_params_.ctrl.hbond_cut);
  const size_t stride = position.size() / 3;
  const int* counts = use_qeq_nbr ? qeq_H_nn_.data() : NN.data();
  const int* indices = use_qeq_nbr ? qeq_H_nbr_.data() : NL.data();
  launch_bond_list<real>(
    use_qeq_nbr,
    grid,
    stream_,
    d_params_,
    N,
    NN.size(),
    global_id_.data(),
    max_bo_distance_,
    box,
    counts,
    indices,
    type.data(),
    position.data(),
    position.data() + stride,
    position.data() + 2 * stride,
    bond_num_.data(),
    bond_list_.data(),
    atom_state_.data(),
    hb_num_ptr,
    hb_list_ptr);
  GPU_CHECK_KERNEL

  gpu_compute_corrected_bo_and_lp<real><<<grid, BO_BLOCK_SIZE, 0, stream_>>>(
    d_params_, N, type.data(), bond_num_.data(), bond_list_.data(), atom_state_.data());
  GPU_CHECK_KERNEL
}

template <typename real>
void ReaxFFEngine<real>::compute_bond_order_forces()
{
  const int N = num_atoms_;
  const int grid = (N + BO_BLOCK_SIZE - 1) / BO_BLOCK_SIZE;

  gpu_bo_forces_pass1<real><<<grid, BO_BLOCK_SIZE, 0, stream_>>>(
    N,
    d_params_.ctrl.max_bonds,
    global_id_.data(),
    bond_num_.data(),
    bond_list_.data(),
    atom_state_.data(),
    dE_dBOp_arr_.data(),
    dE_dBOp_pi_arr_.data(),
    dE_dBOp_pi2_arr_.data());
  GPU_CHECK_KERNEL

  gpu_bo_forces_pass2<real><<<grid, BO_BLOCK_SIZE, 0, stream_>>>(
    N,
    d_params_.ctrl.max_bonds,
    global_id_.data(),
    bond_num_.data(),
    bond_list_.data(),
    atom_state_.data(),
    dE_dBOp_arr_.data(),
    dE_dBOp_pi_arr_.data(),
    dE_dBOp_pi2_arr_.data(),
    f_tmp_.data(),
    f_tmp_.data() + N,
    f_tmp_.data() + 2 * N,
    v_tmp_.data());
  GPU_CHECK_KERNEL
}

template void ReaxFFEngine<float>::compute_bond_orders(
  Box&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&);
template void ReaxFFEngine<double>::compute_bond_orders(
  Box&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  const GPU_Vector<int>&,
  const GPU_Vector<int>&);
template void ReaxFFEngine<float>::compute_bond_order_forces();
template void ReaxFFEngine<double>::compute_bond_order_forces();

} // namespace reaxff
