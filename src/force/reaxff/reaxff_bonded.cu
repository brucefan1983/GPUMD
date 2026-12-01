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

#include "reaxff_bonded_math.cuh"
#include "reaxff_engine.cuh"
#include "reaxff_gpu_utils.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

namespace reaxff
{

namespace
{

constexpr int BONDED_BLOCK_SIZE = 128;

template <typename real>
__global__ void gpu_bond_energy(
  const DeviceParamsT<real> params,
  const int N,
  const int* __restrict__ g_type,
  const int* __restrict__ g_bond_num,
  BondDataT<real>* g_bond_list,
  AtomBondStateT<real>* g_state,
  real* g_pe)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int ti = params.map_type(g_type[i]);
  const SingleBodyParamsT<real>& sbp_i = params.sbp[ti];
  const int max_bonds = params.ctrl.max_bonds;
  const int nb = g_bond_num[i];
  real e_bond_sum = real(0.0);

  for (int m = 0; m < nb; ++m) {
    BondDataT<real>& b = g_bond_list[static_cast<size_t>(i) * max_bonds + m];
    if (b.BO <= real(0.0))
      continue;
    const int j = b.nbr;
    const int tj = params.map_type(g_type[j]);
    const TwoBodyParamsT<real>& twbp = params.tbp[params.idx2(ti, tj)];

    real e_b, dBO, dBOpi, dBOpi2;
    eval_bond_energy<real>(twbp, b.BO_s, b.BO_pi, b.BO_pi2, e_b, dBO, dBOpi, dBOpi2);

    e_bond_sum += real(0.5) * e_b;
    b.Cdbo += real(0.5) * dBO;
    b.Cdbopi += real(0.5) * dBOpi;
    b.Cdbopi2 += real(0.5) * dBOpi2;

    if (is_co_pair<real>(sbp_i, params.sbp[tj]) || r_fabs(params.gp[37] - real(2.0)) < real(0.5)) {
      real e_trip, dt_dBO, dt_dDi, dt_dDj;
      eval_triple_bond_stabilization<real>(
        params.gp,
        b.BO,
        g_state[i].total_bo,
        g_state[j].total_bo,
        g_state[i].Delta,
        g_state[j].Delta,
        e_trip,
        dt_dBO,
        dt_dDi,
        dt_dDj);
      if (e_trip != real(0.0)) {
        e_bond_sum += real(0.5) * e_trip;
        b.Cdbo += real(0.5) * dt_dBO;
        atomicAdd(&g_state[i].CdDelta, real(0.5) * dt_dDi);
        const real half_dj = real(0.5) * dt_dDj;
        atomicAdd(&g_state[j].CdDelta, half_dj);
        atomicAdd(&g_state[j].CdDelta_r[0], -b.dx * half_dj);
        atomicAdd(&g_state[j].CdDelta_r[1], -b.dy * half_dj);
        atomicAdd(&g_state[j].CdDelta_r[2], -b.dz * half_dj);
      }
    }
  }

  g_pe[i] += e_bond_sum * kcal_to_ev<real>();
}

template <typename real>
__global__ void gpu_lp_over_under(
  const DeviceParamsT<real> params,
  const int N,
  const int* __restrict__ g_type,
  const int* __restrict__ g_bond_num,
  BondDataT<real>* g_bond_list,
  AtomBondStateT<real>* g_state,
  real* g_pe)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int ti = params.map_type(g_type[i]);
  const SingleBodyParamsT<real>& sbp_i = params.sbp[ti];
  const int max_bonds = params.ctrl.max_bonds;
  const int nb = g_bond_num[i];

  real sum_ovun1 = real(0.0);
  real sum_ovun2 = real(0.0);
  for (int m = 0; m < nb; ++m) {
    const BondDataT<real>& b = g_bond_list[static_cast<size_t>(i) * max_bonds + m];
    const int j = b.nbr;
    const int tj = params.map_type(g_type[j]);
    const TwoBodyParamsT<real>& twbp = params.tbp[params.idx2(ti, tj)];
    sum_ovun1 += twbp.p_ovun1 * twbp.De_s * b.BO;
    const real dfvl_j = (params.sbp[tj].mass > real(21.0)) ? real(0.0) : real(1.0);
    sum_ovun2 += (g_state[j].Delta - dfvl_j * g_state[j].Delta_lp) * (b.BO_pi + b.BO_pi2);
  }

  real e_lp, e_over, e_under, dE_dDi, dE_dS1, dE_dS2;
  eval_lp_over_under_atom<real>(
    sbp_i,
    params.gp,
    g_state[i],
    sum_ovun1,
    sum_ovun2,
    e_lp,
    e_over,
    e_under,
    dE_dDi,
    dE_dS1,
    dE_dS2);

  real e_atom_kcal = e_lp + e_over + e_under;
  real dE_dDi_tot = dE_dDi;

  for (int m = 0; m < nb; ++m) {
    const size_t idx_ij = static_cast<size_t>(i) * max_bonds + m;
    BondDataT<real>& b = g_bond_list[idx_ij];
    const int j = b.nbr;
    const int tj = params.map_type(g_type[j]);
    const TwoBodyParamsT<real>& twbp = params.tbp[params.idx2(ti, tj)];

    const real dCdbo = dE_dS1 * twbp.p_ovun1 * twbp.De_s;
    if (dCdbo != real(0.0))
      atomicAdd(&b.Cdbo, dCdbo);

    if (dE_dS2 != real(0.0)) {
      const real dfvl_j = (params.sbp[tj].mass > real(21.0)) ? real(0.0) : real(1.0);
      const real dj_factor = g_state[j].Delta - dfvl_j * g_state[j].Delta_lp;
      const real dCdbopi = dE_dS2 * dj_factor;
      atomicAdd(&b.Cdbopi, dCdbopi);
      atomicAdd(&b.Cdbopi2, dCdbopi);

      const real dCdDj =
        dE_dS2 * (real(1.0) - dfvl_j * g_state[j].dDelta_lp) * (b.BO_pi + b.BO_pi2);
      atomicAdd(&g_state[j].CdDelta, dCdDj);
      atomicAdd(&g_state[j].CdDelta_r[0], -b.dx * dCdDj);
      atomicAdd(&g_state[j].CdDelta_r[1], -b.dy * dCdDj);
      atomicAdd(&g_state[j].CdDelta_r[2], -b.dz * dCdDj);
    }

    if (is_cc_pair<real>(sbp_i, params.sbp[tj])) {
      real e_c2, dc2_dBO, dc2_dDi;
      eval_c2_correction<real>(params.gp[5], b.BO, g_state[i].Delta, e_c2, dc2_dBO, dc2_dDi);
      if (e_c2 != real(0.0)) {
        e_atom_kcal += e_c2;
        atomicAdd(&b.Cdbo, dc2_dBO);
        dE_dDi_tot += dc2_dDi;
      }
    }
  }

  g_pe[i] += e_atom_kcal * kcal_to_ev<real>();
  atomicAdd(&g_state[i].CdDelta, dE_dDi_tot);
}

template <typename real>
__global__ void gpu_valence_angles(
  const DeviceParamsT<real> params,
  const int N,
  const int* __restrict__ g_type,
  const int* __restrict__ g_bond_num,
  BondDataT<real>* g_bond_list,
  AtomBondStateT<real>* g_state,
  real* g_pe,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N)
    return;

  const int tj = params.map_type(g_type[j]);
  const SingleBodyParamsT<real>& sbp_j = params.sbp[tj];
  const int max_bonds = params.ctrl.max_bonds;
  const int nb = g_bond_num[j];
  if (nb < 2)
    return;

  const real p_val8 = params.gp[33];
  const real p_val9 = params.gp[16];
  const real thb_cut = params.ctrl.thb_cut;
  const real thb_cutsq = params.ctrl.thb_cutsq;

  real SBOp = real(0.0);
  real sum_bo8 = real(0.0);
  for (int m = 0; m < nb; ++m) {
    const BondDataT<real>& b = g_bond_list[static_cast<size_t>(j) * max_bonds + m];
    SBOp += b.BO_pi + b.BO_pi2;
    const real bo2 = b.BO * b.BO;
    const real bo4 = bo2 * bo2;
    sum_bo8 += bo4 * bo4;
  }
  const real prod_SBO = r_exp(-sum_bo8);
  const real Delta_boc_j = g_state[j].Delta_boc_corr;
  const real Delta_val_j = g_state[j].Delta_val;
  const real nlp_j = g_state[j].nlp;
  const real sbo_coeff = -Delta_boc_j - p_val8 * nlp_j;
  const real SBO = SBOp + (real(1.0) - prod_SBO) * sbo_coeff;

  real SBO2 = real(0.0);
  real dSBO2_dSBO = real(0.0);
  if (SBO <= real(0.0)) {
    SBO2 = real(0.0);
    dSBO2_dSBO = real(0.0);
  } else if (SBO < real(1.0)) {
    SBO2 = r_pow(SBO, p_val9);
    dSBO2_dSBO = p_val9 * r_pow(SBO, p_val9 - real(1.0));
  } else if (SBO < real(2.0)) {
    SBO2 = real(2.0) - r_pow(real(2.0) - SBO, p_val9);
    dSBO2_dSBO = p_val9 * r_pow(real(2.0) - SBO, p_val9 - real(1.0));
  } else {
    SBO2 = real(2.0);
    dSBO2_dSBO = real(0.0);
  }

  real e_sum_kcal = real(0.0);
  real dE_dSBO_total = real(0.0);
  real dE_dDelta_j_total = real(0.0);

  for (int m1 = 0; m1 < nb - 1; ++m1) {
    const size_t idx_ji = static_cast<size_t>(j) * max_bonds + m1;
    const BondDataT<real>& b_ji = g_bond_list[idx_ji];
    if (b_ji.BO <= thb_cut)
      continue;
    const int i = b_ji.nbr;
    const int ti = params.map_type(g_type[i]);

    for (int m2 = m1 + 1; m2 < nb; ++m2) {
      const size_t idx_jk = static_cast<size_t>(j) * max_bonds + m2;
      const BondDataT<real>& b_jk = g_bond_list[idx_jk];
      if (b_jk.BO <= thb_cut || b_ji.BO * b_jk.BO <= thb_cutsq)
        continue;
      const int k = b_jk.nbr;
      const int tk = params.map_type(g_type[k]);

      const ThreeBodyHeaderT<real>& hdr = params.thbp[params.idx3(ti, tj, tk)];
      if (hdr.cnt <= 0)
        continue;

      real cos_th, sin_th, theta;
      real dcos_drji[3], dcos_drjk[3];
      eval_angle_geometry<real>(
        b_ji.dx,
        b_ji.dy,
        b_ji.dz,
        b_ji.d,
        b_jk.dx,
        b_jk.dy,
        b_jk.dz,
        b_jk.d,
        cos_th,
        sin_th,
        theta,
        dcos_drji,
        dcos_drjk);

      for (int c = 0; c < hdr.cnt; ++c) {
        real e_val, e_pen, e_coa;
        real dE_dth, dE_dBOij, dE_dBOjk, dE_dDj, dE_dSBO, dE_dDi, dE_dDk;
        const real BOA_ij = b_ji.BO - thb_cut;
        const real BOA_jk = b_jk.BO - thb_cut;
        eval_valence_angle_term<real>(
          sbp_j,
          hdr.prm[c],
          params.gp,
          BOA_ij,
          BOA_jk,
          g_state[i].total_bo,
          g_state[k].total_bo,
          g_state[j].Delta,
          Delta_boc_j,
          Delta_val_j,
          theta,
          SBO2,
          dSBO2_dSBO,
          e_val,
          e_pen,
          e_coa,
          dE_dth,
          dE_dBOij,
          dE_dBOjk,
          dE_dDj,
          dE_dSBO,
          dE_dDi,
          dE_dDk);

        e_sum_kcal += e_val + e_pen + e_coa;
        dE_dSBO_total += dE_dSBO;
        dE_dDelta_j_total += dE_dDj;

        if (dE_dBOij != real(0.0))
          atomicAdd(&g_bond_list[idx_ji].Cdbo, dE_dBOij);
        if (dE_dBOjk != real(0.0))
          atomicAdd(&g_bond_list[idx_jk].Cdbo, dE_dBOjk);
        if (dE_dDi != real(0.0)) {
          atomicAdd(&g_state[i].CdDelta, dE_dDi);
          atomicAdd(&g_state[i].CdDelta_r[0], -b_ji.dx * dE_dDi);
          atomicAdd(&g_state[i].CdDelta_r[1], -b_ji.dy * dE_dDi);
          atomicAdd(&g_state[i].CdDelta_r[2], -b_ji.dz * dE_dDi);
        }
        if (dE_dDk != real(0.0)) {
          atomicAdd(&g_state[k].CdDelta, dE_dDk);
          atomicAdd(&g_state[k].CdDelta_r[0], -b_jk.dx * dE_dDk);
          atomicAdd(&g_state[k].CdDelta_r[1], -b_jk.dy * dE_dDk);
          atomicAdd(&g_state[k].CdDelta_r[2], -b_jk.dz * dE_dDk);
        }

        if (r_fabs(dE_dth) > real(0.0)) {
          const real dE_dcos_ev = (-dE_dth / sin_th) * kcal_to_ev<real>();
          add_owner_pair_force_virial<real>(
            j,
            i,
            N,
            b_ji.dx,
            b_ji.dy,
            b_ji.dz,
            dE_dcos_ev * dcos_drji[0],
            dE_dcos_ev * dcos_drji[1],
            dE_dcos_ev * dcos_drji[2],
            g_fx,
            g_fy,
            g_fz,
            g_virial);
          add_owner_pair_force_virial<real>(
            j,
            k,
            N,
            b_jk.dx,
            b_jk.dy,
            b_jk.dz,
            dE_dcos_ev * dcos_drjk[0],
            dE_dcos_ev * dcos_drjk[1],
            dE_dcos_ev * dcos_drjk[2],
            g_fx,
            g_fy,
            g_fz,
            g_virial);
        }
      }
    }
  }

  g_pe[j] += e_sum_kcal * kcal_to_ev<real>();

  if (dE_dSBO_total != real(0.0)) {
    dE_dDelta_j_total +=
      dE_dSBO_total * (real(1.0) - prod_SBO) * (-real(1.0) + p_val8 * g_state[j].dDelta_lp);
    for (int m = 0; m < nb; ++m) {
      BondDataT<real>& b = g_bond_list[static_cast<size_t>(j) * max_bonds + m];
      atomicAdd(&b.Cdbopi, dE_dSBO_total);
      atomicAdd(&b.Cdbopi2, dE_dSBO_total);
      const real bo = b.BO;
      const real bo2 = bo * bo;
      const real bo7 = bo2 * bo2 * bo2 * bo;
      const real dCdbo_sbo = dE_dSBO_total * sbo_coeff * prod_SBO * real(8.0) * bo7;
      if (dCdbo_sbo != real(0.0))
        atomicAdd(&b.Cdbo, dCdbo_sbo);
    }
  }

  if (dE_dDelta_j_total != real(0.0)) {
    atomicAdd(&g_state[j].CdDelta, dE_dDelta_j_total);
  }
}

template <typename real>
__global__ void gpu_torsion_angles(
  const DeviceParamsT<real> params,
  const int N,
  const int* __restrict__ g_type,
  const int* __restrict__ g_bond_num,
  BondDataT<real>* g_bond_list,
  AtomBondStateT<real>* g_state,
  real* g_pe,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N)
    return;

  const int tj = params.map_type(g_type[j]);
  const int max_bonds = params.ctrl.max_bonds;
  const int nb_j = g_bond_num[j];
  const real thb_cut = params.ctrl.thb_cut;
  real e_sum_kcal = real(0.0);

  for (int m_jk = 0; m_jk < nb_j; ++m_jk) {
    const size_t idx_jk = static_cast<size_t>(j) * max_bonds + m_jk;
    const BondDataT<real>& b_jk = g_bond_list[idx_jk];
    const int k = b_jk.nbr;
    if (j > k || (j == k && m_jk >= b_jk.sym_index) || b_jk.BO <= thb_cut)
      continue;

    const int tk = params.map_type(g_type[k]);
    const int nb_k = g_bond_num[k];
    const real d_jk[3] = {b_jk.dx, b_jk.dy, b_jk.dz};

    for (int m_ji = 0; m_ji < nb_j; ++m_ji) {
      const size_t idx_ji = static_cast<size_t>(j) * max_bonds + m_ji;
      const BondDataT<real>& b_ji = g_bond_list[idx_ji];
      const int i = b_ji.nbr;
      if (m_ji == m_jk || b_ji.BO <= thb_cut)
        continue;

      const int ti = params.map_type(g_type[i]);
      const real d_ij[3] = {-b_ji.dx, -b_ji.dy, -b_ji.dz};

      real cos_ijk, sin_ijk_ang, th_ijk;
      real dcos_ijk_drji[3], dcos_ijk_drjk[3];
      eval_angle_geometry<real>(
        b_ji.dx,
        b_ji.dy,
        b_ji.dz,
        b_ji.d,
        b_jk.dx,
        b_jk.dy,
        b_jk.dz,
        b_jk.d,
        cos_ijk,
        sin_ijk_ang,
        th_ijk,
        dcos_ijk_drji,
        dcos_ijk_drjk);

      for (int m_kl = 0; m_kl < nb_k; ++m_kl) {
        const size_t idx_kl = static_cast<size_t>(k) * max_bonds + m_kl;
        const BondDataT<real>& b_kl = g_bond_list[idx_kl];
        const int l = b_kl.nbr;
        if (m_kl == b_jk.sym_index || b_kl.BO <= thb_cut)
          continue;
        if (
          l == i && r_fabs(b_jk.dx + b_kl.dx - b_ji.dx) + r_fabs(b_jk.dy + b_kl.dy - b_ji.dy) +
                        r_fabs(b_jk.dz + b_kl.dz - b_ji.dz) <
                      real(1.0e-4)) {
          continue;
        }
        if (b_ji.BO * b_jk.BO * b_kl.BO <= thb_cut)
          continue;

        const int tl = params.map_type(g_type[l]);
        const FourBodyHeaderT<real>& fhdr = params.fbp[params.idx4(ti, tj, tk, tl)];
        if (fhdr.cnt <= 0)
          continue;

        const real d_kl[3] = {b_kl.dx, b_kl.dy, b_kl.dz};

        real cos_omega, sin_ijk, sin_jkl;
        real dcos_ddij[3], dcos_ddjk[3], dcos_ddkl[3];
        if (!eval_dihedral_geometry<real>(
              d_ij, d_jk, d_kl, cos_omega, sin_ijk, sin_jkl, dcos_ddij, dcos_ddjk, dcos_ddkl)) {
          continue;
        }

        real cos_jkl, sin_jkl_ang, th_jkl;
        real dcos_jkl_drkj[3], dcos_jkl_drkl[3];
        eval_angle_geometry<real>(
          -b_jk.dx,
          -b_jk.dy,
          -b_jk.dz,
          b_jk.d,
          b_kl.dx,
          b_kl.dy,
          b_kl.dz,
          b_kl.d,
          cos_jkl,
          sin_jkl_ang,
          th_jkl,
          dcos_jkl_drkj,
          dcos_jkl_drkl);

        real e_tors, e_conj;
        real dE_dcw, dE_dsin_ijk, dE_dsin_jkl;
        real dE_dBOij, dE_dBOjk, dE_dBOkl, dE_dBOjk_pi, dE_dDjk;

        const real BOA_ij = b_ji.BO - thb_cut;
        const real BOA_jk = b_jk.BO - thb_cut;
        const real BOA_kl = b_kl.BO - thb_cut;
        eval_torsion_conj_term<real>(
          fhdr.prm[0],
          params.gp,
          BOA_ij,
          BOA_jk,
          BOA_kl,
          b_jk.BO_pi,
          g_state[j].Delta_boc_corr,
          g_state[k].Delta_boc_corr,
          cos_omega,
          sin_ijk,
          sin_jkl,
          e_tors,
          e_conj,
          dE_dcw,
          dE_dsin_ijk,
          dE_dsin_jkl,
          dE_dBOij,
          dE_dBOjk,
          dE_dBOkl,
          dE_dBOjk_pi,
          dE_dDjk);

        e_sum_kcal += e_tors + e_conj;

        if (dE_dBOij != real(0.0))
          atomicAdd(&g_bond_list[idx_ji].Cdbo, dE_dBOij);
        if (dE_dBOjk != real(0.0))
          atomicAdd(&g_bond_list[idx_jk].Cdbo, dE_dBOjk);
        if (dE_dBOkl != real(0.0)) {
          atomicAdd(&g_bond_list[idx_kl].Cdbo, dE_dBOkl);
          atomicAdd(&g_bond_list[idx_kl].Cdbo_r[0], -d_jk[0] * dE_dBOkl);
          atomicAdd(&g_bond_list[idx_kl].Cdbo_r[1], -d_jk[1] * dE_dBOkl);
          atomicAdd(&g_bond_list[idx_kl].Cdbo_r[2], -d_jk[2] * dE_dBOkl);
        }
        if (dE_dBOjk_pi != real(0.0))
          atomicAdd(&g_bond_list[idx_jk].Cdbopi, dE_dBOjk_pi);
        if (dE_dDjk != real(0.0)) {
          atomicAdd(&g_state[j].CdDelta, dE_dDjk);
          atomicAdd(&g_state[k].CdDelta, dE_dDjk);
          atomicAdd(&g_state[k].CdDelta_r[0], -d_jk[0] * dE_dDjk);
          atomicAdd(&g_state[k].CdDelta_r[1], -d_jk[1] * dE_dDjk);
          atomicAdd(&g_state[k].CdDelta_r[2], -d_jk[2] * dE_dDjk);
        }

        const real dsin_ijk_dc = (sin_ijk > real(1.0e-5)) ? (-cos_ijk / sin_ijk) : real(0.0);
        const real dsin_jkl_dc = (sin_jkl > real(1.0e-5)) ? (-cos_jkl / sin_jkl) : real(0.0);

        real g_ij[3], g_jk[3], g_kl[3];
        for (int c = 0; c < 3; ++c) {
          g_ij[c] = (dE_dcw * dcos_ddij[c] - dE_dsin_ijk * dsin_ijk_dc * dcos_ijk_drji[c]) *
                    kcal_to_ev<real>();
          g_jk[c] = (dE_dcw * dcos_ddjk[c] + dE_dsin_ijk * dsin_ijk_dc * dcos_ijk_drjk[c] -
                     dE_dsin_jkl * dsin_jkl_dc * dcos_jkl_drkj[c]) *
                    kcal_to_ev<real>();
          g_kl[c] = (dE_dcw * dcos_ddkl[c] + dE_dsin_jkl * dsin_jkl_dc * dcos_jkl_drkl[c]) *
                    kcal_to_ev<real>();
        }

        // Energy U_j is owned by j: forces on i, j, k, l and exact owner-j per-atom virials
        atomicAdd(&g_fx[i], g_ij[0]);
        atomicAdd(&g_fy[i], g_ij[1]);
        atomicAdd(&g_fz[i], g_ij[2]);
        atomicAdd(&g_fx[j], g_jk[0] - g_ij[0]);
        atomicAdd(&g_fy[j], g_jk[1] - g_ij[1]);
        atomicAdd(&g_fz[j], g_jk[2] - g_ij[2]);
        atomicAdd(&g_fx[k], g_kl[0] - g_jk[0]);
        atomicAdd(&g_fy[k], g_kl[1] - g_jk[1]);
        atomicAdd(&g_fz[k], g_kl[2] - g_jk[2]);
        atomicAdd(&g_fx[l], -g_kl[0]);
        atomicAdd(&g_fy[l], -g_kl[1]);
        atomicAdd(&g_fz[l], -g_kl[2]);

        add_atom_virial<real>(
          i, N, d_ij[0], d_ij[1], d_ij[2], -g_ij[0], -g_ij[1], -g_ij[2], g_virial);
        add_atom_virial<real>(
          k,
          N,
          -d_jk[0],
          -d_jk[1],
          -d_jk[2],
          g_jk[0] - g_kl[0],
          g_jk[1] - g_kl[1],
          g_jk[2] - g_kl[2],
          g_virial);
        add_atom_virial<real>(
          l,
          N,
          -(d_jk[0] + d_kl[0]),
          -(d_jk[1] + d_kl[1]),
          -(d_jk[2] + d_kl[2]),
          g_kl[0],
          g_kl[1],
          g_kl[2],
          g_virial);
      }
    }
  }

  atomicAdd(&g_pe[j], e_sum_kcal * kcal_to_ev<real>());
}

template <typename real>
static __device__ __forceinline__ void accum_hbond_triplet(
  const int i,
  const int j,
  const int k,
  const int N,
  const size_t idx_ji,
  const BondDataT<real>& b_ji,
  const real xjk,
  const real yjk,
  const real zjk,
  const real r_jk,
  const HBondParamsT<real>& hbp,
  BondDataT<real>* g_bond_list,
  real& e_sum_kcal,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  const real inv_rji = real(1.0) / b_ji.d;
  const real inv_rjk = real(1.0) / r_jk;
  const real inv_prod = inv_rji * inv_rjk;
  real cos_th = (b_ji.dx * xjk + b_ji.dy * yjk + b_ji.dz * zjk) * inv_prod;
  if (cos_th > real(1.0))
    cos_th = real(1.0);
  if (cos_th < real(-1.0))
    cos_th = real(-1.0);
  const real c_ji = cos_th * inv_rji * inv_rji;
  const real c_jk = cos_th * inv_rjk * inv_rjk;
  const real dcos_drji[3] = {
    xjk * inv_prod - c_ji * b_ji.dx,
    yjk * inv_prod - c_ji * b_ji.dy,
    zjk * inv_prod - c_ji * b_ji.dz};
  const real dcos_drjk[3] = {
    b_ji.dx * inv_prod - c_jk * xjk,
    b_ji.dy * inv_prod - c_jk * yjk,
    b_ji.dz * inv_prod - c_jk * zjk};

  real e_hb, dE_dBOij, dE_drjk, dE_dcos;
  eval_hbond_term<real>(hbp, b_ji.BO, r_jk, cos_th, e_hb, dE_dBOij, dE_drjk, dE_dcos);

  e_sum_kcal += e_hb;
  if (dE_dBOij != real(0.0))
    atomicAdd(&g_bond_list[idx_ji].Cdbo, dE_dBOij);

  const real k2e = kcal_to_ev<real>();
  const real g_ji[3] = {
    dE_dcos * dcos_drji[0] * k2e, dE_dcos * dcos_drji[1] * k2e, dE_dcos * dcos_drji[2] * k2e};
  const real g_jk[3] = {
    (dE_dcos * dcos_drjk[0] + dE_drjk * xjk * inv_rjk) * k2e,
    (dE_dcos * dcos_drjk[1] + dE_drjk * yjk * inv_rjk) * k2e,
    (dE_dcos * dcos_drjk[2] + dE_drjk * zjk * inv_rjk) * k2e};

  add_owner_pair_force_virial<real>(
    j, i, N, b_ji.dx, b_ji.dy, b_ji.dz, g_ji[0], g_ji[1], g_ji[2], g_fx, g_fy, g_fz, g_virial);
  add_owner_pair_force_virial<real>(
    j, k, N, xjk, yjk, zjk, g_jk[0], g_jk[1], g_jk[2], g_fx, g_fy, g_fz, g_virial);
}

template <typename real, bool is_small_box>
__global__ void gpu_hydrogen_bonds(
  const DeviceParamsT<real> params,
  const int N,
  const Box box,
  const ExpandedBox ebox,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_bond_num,
  BondDataT<real>* g_bond_list,
  const int* __restrict__ g_hbond_num,
  const int* __restrict__ g_hbond_list,
  real* g_pe,
  real* g_fx,
  real* g_fy,
  real* g_fz,
  real* g_virial)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N)
    return;

  const int tj = params.map_type(g_type[j]);
  if (params.sbp[tj].p_hbond != 1)
    return;

  const int nb_j = g_bond_num[j];
  const int nhb_j = is_small_box ? 1 : g_hbond_num[j];
  if (nb_j == 0 || nhb_j == 0)
    return;

  const int max_bonds = params.ctrl.max_bonds;
  const int max_hbonds = params.ctrl.max_hbonds;
  const double xj = g_x[j];
  const double yj = g_y[j];
  const double zj = g_z[j];
  const real hbond_cut2 = params.ctrl.hbond_cut * params.ctrl.hbond_cut;
  real e_sum_kcal = real(0.0);

  for (int m_i = 0; m_i < nb_j; ++m_i) {
    const size_t idx_ji = static_cast<size_t>(j) * max_bonds + m_i;
    const BondDataT<real>& b_ji = g_bond_list[idx_ji];
    if (b_ji.BO <= real(0.01))
      continue;
    const int i = b_ji.nbr;
    const int ti = params.map_type(g_type[i]);
    if (params.sbp[ti].p_hbond != 2)
      continue;

    if (is_small_box) {
      for (int k = 0; k < N; ++k) {
        const int tk = params.map_type(g_type[k]);
        if (params.sbp[tk].p_hbond != 2)
          continue;
        const HBondParamsT<real>& hbp = params.hbp[params.idx3(ti, tj, tk)];
        if (hbp.r0_hb <= real(0.0))
          continue;
        const double dx0 = g_x[k] - xj;
        const double dy0 = g_y[k] - yj;
        const double dz0 = g_z[k] - zj;
        for (int ia = 0; ia < ebox.num_cells[0]; ++ia) {
          for (int ib = 0; ib < ebox.num_cells[1]; ++ib) {
            for (int ic = 0; ic < ebox.num_cells[2]; ++ic) {
              if (ia == 0 && ib == 0 && ic == 0 && k == j)
                continue;
              real xjk, yjk, zjk;
              apply_mic_small_box<real>(box, ebox, ia, ib, ic, dx0, dy0, dz0, xjk, yjk, zjk);
              const real r2 = xjk * xjk + yjk * yjk + zjk * zjk;
              if (r2 >= hbond_cut2 || r2 < real(1.0e-12))
                continue;
              if (
                k == i && r_fabs(xjk - b_ji.dx) + r_fabs(yjk - b_ji.dy) + r_fabs(zjk - b_ji.dz) <
                            real(1.0e-4)) {
                continue;
              }
              accum_hbond_triplet<real>(
                i,
                j,
                k,
                N,
                idx_ji,
                b_ji,
                xjk,
                yjk,
                zjk,
                r_sqrt(r2),
                hbp,
                g_bond_list,
                e_sum_kcal,
                g_fx,
                g_fy,
                g_fz,
                g_virial);
            }
          }
        }
      }
    } else {
      for (int m_k = 0; m_k < nhb_j; ++m_k) {
        const int k = g_hbond_list[static_cast<size_t>(j) * max_hbonds + m_k];
        if (k == i)
          continue;
        const int tk = params.map_type(g_type[k]);
        const HBondParamsT<real>& hbp = params.hbp[params.idx3(ti, tj, tk)];
        if (hbp.r0_hb <= real(0.0))
          continue;
        real xjk = static_cast<real>(g_x[k] - xj);
        real yjk = static_cast<real>(g_y[k] - yj);
        real zjk = static_cast<real>(g_z[k] - zj);
        apply_mic(box, xjk, yjk, zjk);
        const real r2 = xjk * xjk + yjk * yjk + zjk * zjk;
        if (r2 >= hbond_cut2 || r2 < real(1.0e-12))
          continue;
        accum_hbond_triplet<real>(
          i,
          j,
          k,
          N,
          idx_ji,
          b_ji,
          xjk,
          yjk,
          zjk,
          r_sqrt(r2),
          hbp,
          g_bond_list,
          e_sum_kcal,
          g_fx,
          g_fy,
          g_fz,
          g_virial);
      }
    }
  }

  atomicAdd(&g_pe[j], e_sum_kcal * kcal_to_ev<real>());
}
} // namespace

template <typename real>
void ReaxFFEngine<real>::compute_bonded_terms(
  Box& box,
  bool is_small_box,
  const ExpandedBox& ebox,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position)
{
  const int N = num_atoms_;
  const int grid = (N + BONDED_BLOCK_SIZE - 1) / BONDED_BLOCK_SIZE;

  gpu_bond_energy<real><<<grid, BONDED_BLOCK_SIZE>>>(
    d_params_,
    N,
    type.data(),
    bond_num_.data(),
    bond_list_.data(),
    atom_state_.data(),
    pe_tmp_.data());
  GPU_CHECK_KERNEL

  gpu_lp_over_under<real><<<grid, BONDED_BLOCK_SIZE>>>(
    d_params_,
    N,
    type.data(),
    bond_num_.data(),
    bond_list_.data(),
    atom_state_.data(),
    pe_tmp_.data());
  GPU_CHECK_KERNEL

  gpu_valence_angles<real><<<grid, BONDED_BLOCK_SIZE>>>(
    d_params_,
    N,
    type.data(),
    bond_num_.data(),
    bond_list_.data(),
    atom_state_.data(),
    pe_tmp_.data(),
    f_tmp_.data(),
    f_tmp_.data() + N,
    f_tmp_.data() + 2 * N,
    v_tmp_.data());
  GPU_CHECK_KERNEL

  if (has_torsions_) {
    gpu_torsion_angles<real><<<grid, BONDED_BLOCK_SIZE>>>(
      d_params_,
      N,
      type.data(),
      bond_num_.data(),
      bond_list_.data(),
      atom_state_.data(),
      pe_tmp_.data(),
      f_tmp_.data(),
      f_tmp_.data() + N,
      f_tmp_.data() + 2 * N,
      v_tmp_.data());
    GPU_CHECK_KERNEL
  }

  if (has_hbonds_) {
    if (is_small_box) {
      gpu_hydrogen_bonds<real, true><<<grid, BONDED_BLOCK_SIZE>>>(
        d_params_,
        N,
        box,
        ebox,
        type.data(),
        position.data(),
        position.data() + N,
        position.data() + 2 * N,
        bond_num_.data(),
        bond_list_.data(),
        nullptr,
        nullptr,
        pe_tmp_.data(),
        f_tmp_.data(),
        f_tmp_.data() + N,
        f_tmp_.data() + 2 * N,
        v_tmp_.data());
    } else {
      gpu_hydrogen_bonds<real, false><<<grid, BONDED_BLOCK_SIZE>>>(
        d_params_,
        N,
        box,
        ebox,
        type.data(),
        position.data(),
        position.data() + N,
        position.data() + 2 * N,
        bond_num_.data(),
        bond_list_.data(),
        hbond_num_.data(),
        hbond_list_.data(),
        pe_tmp_.data(),
        f_tmp_.data(),
        f_tmp_.data() + N,
        f_tmp_.data() + 2 * N,
        v_tmp_.data());
    }
    GPU_CHECK_KERNEL
  }
}

template void ReaxFFEngine<float>::compute_bonded_terms(
  Box&, bool, const ExpandedBox&, const GPU_Vector<int>&, const GPU_Vector<double>&);
template void ReaxFFEngine<double>::compute_bonded_terms(
  Box&, bool, const ExpandedBox&, const GPU_Vector<int>&, const GPU_Vector<double>&);

} // namespace reaxff
