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

#pragma once

#include "reaxff_types.cuh"
#include <cmath>

namespace reaxff
{

template <typename real>
REAXFF_HD real r_exp_clamped(real x)
{
  const real lim = (sizeof(real) == 4) ? real(60.0) : real(500.0);
  if (x > lim)
    x = lim;
  if (x < -lim)
    x = -lim;
  return r_exp(x);
}

// Overflow-proof evaluation of f = (2 + exp(a)) / (1 + exp(a) + exp(b))
// and df/dx = (da*exp(a)*(1+exp(a)+exp(b)) - (2+exp(a))*(da*exp(a)+db*exp(b))) /
// (1+exp(a)+exp(b))^2
template <typename real>
REAXFF_HD void eval_exp_ratio_211(real a, real b, real da, real db, real& f_val, real& df_val)
{
  real m = real(0.0);
  if (a > m)
    m = a;
  if (b > m)
    m = b;
  const real em0 = r_exp_clamped(-m);
  const real ea = r_exp_clamped(a - m);
  const real eb = r_exp_clamped(b - m);
  const real num = real(2.0) * em0 + ea;
  const real den = em0 + ea + eb;
  const real inv_den = real(1.0) / den;
  f_val = num * inv_den;
  df_val = (da * ea * den - num * (da * ea + db * eb)) * inv_den * inv_den;
}

template <typename real>
REAXFF_HD void init_taper_coeffs(double r_low, double r_cut, real tap[8])
{
  const double d1 = r_cut - r_low;
  const double d7 = d1 * d1 * d1 * d1 * d1 * d1 * d1;
  const double swa = r_low;
  const double swb = r_cut;
  const double swa2 = swa * swa;
  const double swa3 = swa2 * swa;
  const double swb2 = swb * swb;
  const double swb3 = swb2 * swb;

  tap[7] = static_cast<real>(20.0 / d7);
  tap[6] = static_cast<real>(-70.0 * (swa + swb) / d7);
  tap[5] = static_cast<real>(84.0 * (swa2 + 3.0 * swa * swb + swb2) / d7);
  tap[4] = static_cast<real>(-35.0 * (swa3 + 9.0 * swa2 * swb + 9.0 * swa * swb2 + swb3) / d7);
  tap[3] = static_cast<real>(140.0 * (swa3 * swb + 3.0 * swa2 * swb2 + swa * swb3) / d7);
  tap[2] = static_cast<real>(-210.0 * (swa3 * swb2 + swa2 * swb3) / d7);
  tap[1] = static_cast<real>(140.0 * swa3 * swb3 / d7);
  tap[0] = static_cast<real>(
    (-35.0 * swa3 * swb2 * swb2 + 21.0 * swa2 * swb3 * swb2 - 7.0 * swa * swb3 * swb3 +
     swb3 * swb3 * swb) /
    d7);
}

template <typename real>
REAXFF_HD void
eval_taper(real r, real r_low, real r_cut, const real /*tap*/[8], real& Tap, real& dTap)
{
  if (r <= r_low) {
    Tap = real(1.0);
    dTap = real(0.0);
    return;
  }
  if (r >= r_cut) {
    Tap = real(0.0);
    dTap = real(0.0);
    return;
  }
  const real inv_d = real(1.0) / (r_cut - r_low);
  const real u = (r - r_low) * inv_d;
  const real om = real(1.0) - u;
  const real om2 = om * om;
  const real u2 = u * u;
  Tap = om2 * om2 * (real(1.0) + real(4.0) * u + real(10.0) * u2 + real(20.0) * u2 * u);
  dTap = -real(140.0) * u2 * u * om2 * om * inv_d;
}

template <typename real>
REAXFF_HD real eval_qeq_H_ij(real r, real gamma_inv3, real r_low, real r_cut, const real tap[8])
{
  real Tap, dTap;
  eval_taper(r, r_low, r_cut, tap, Tap, dTap);
  const real denom = r_cbrt(r * r * r + gamma_inv3);
  return Tap * c_qeq_ev<real>() / denom;
}

// Evaluate vdW and unit-charge Coulomb energies & radial derivatives (in eV and eV/A).
// Used both for table construction and as analytic fallback when r < tab_rmin or tab_size == 0.
template <typename real>
REAXFF_HD void eval_nonbonded_components(
  real r,
  const TwoBodyParamsT<real>& twbp,
  real p_vdW1,
  int vdw_type,
  int lgflag,
  real r_low,
  real r_cut,
  const real tap[8],
  real& e_vdw_ev,
  real& dEvdw_dr_ev,
  real& e_coul_unit_ev,
  real& dEcoul_unit_dr_ev)
{
  real Tap, dTap;
  eval_taper(r, r_low, r_cut, tap, Tap, dTap);

  real e_vdw_kcal = real(0.0);
  real dEvdw_dr_kcal = real(0.0);

  if (vdw_type == 1 || vdw_type == 3) {
    const real inv_pvdw = real(1.0) / p_vdW1;
    const real powr = r_pow(r, p_vdW1);
    const real powgi = r_pow(real(1.0) / twbp.gamma_w, p_vdW1);
    const real sum_p = powr + powgi;
    const real fn13 = r_pow(sum_p, inv_pvdw);
    const real exp2 = r_exp(real(0.5) * twbp.alpha * (real(1.0) - fn13 / twbp.r_vdW));
    const real exp1 = exp2 * exp2;
    const real e_raw = twbp.D * (exp1 - real(2.0) * exp2);

    const real dfn13_dr = (fn13 / sum_p) * (powr / r);
    const real de_raw_dr = -twbp.D * (twbp.alpha / twbp.r_vdW) * (exp1 - exp2) * dfn13_dr;

    e_vdw_kcal += Tap * e_raw;
    dEvdw_dr_kcal += dTap * e_raw + Tap * de_raw_dr;
  } else {
    const real exp2 = r_exp(real(0.5) * twbp.alpha * (real(1.0) - r / twbp.r_vdW));
    const real exp1 = exp2 * exp2;
    const real e_raw = twbp.D * (exp1 - real(2.0) * exp2);
    const real de_raw_dr = -twbp.D * (twbp.alpha / twbp.r_vdW) * (exp1 - exp2);

    e_vdw_kcal += Tap * e_raw;
    dEvdw_dr_kcal += dTap * e_raw + Tap * de_raw_dr;
  }

  if (vdw_type == 2 || vdw_type == 3) {
    const real e_core = twbp.ecore * r_exp(twbp.acore * (real(1.0) - r / twbp.rcore));
    const real de_core_dr = -(twbp.acore / twbp.rcore) * e_core;
    e_vdw_kcal += Tap * e_core;
    dEvdw_dr_kcal += dTap * e_core + Tap * de_core_dr;
  }

  if (lgflag && twbp.lgcij > real(0.0)) {
    const real r2 = r * r;
    const real r6 = r2 * r2 * r2;
    const real re2 = twbp.lgre * twbp.lgre;
    const real re6 = re2 * re2 * re2;
    const real denom = r6 + re6;
    const real e_lg = -twbp.lgcij / denom;
    const real de_lg_dr = real(6.0) * twbp.lgcij * (r2 * r2 * r) / (denom * denom);
    e_vdw_kcal += Tap * e_lg;
    dEvdw_dr_kcal += dTap * e_lg + Tap * de_lg_dr;
  }

  e_vdw_ev = e_vdw_kcal * kcal_to_ev<real>();
  dEvdw_dr_ev = dEvdw_dr_kcal * kcal_to_ev<real>();

  const real r2 = r * r;
  const real r3 = r2 * r;
  const real dr3gamij_3 = r3 + twbp.gamma;
  const real dr3gamij_1 = r_cbrt(dr3gamij_3);
  const real inv_denom = real(1.0) / dr3gamij_1;
  const real e_coul_raw = c_ele_ev<real>() * inv_denom;
  const real de_coul_raw_dr = -c_ele_ev<real>() * (r2 / (dr3gamij_3 * dr3gamij_1));

  e_coul_unit_ev = Tap * e_coul_raw;
  dEcoul_unit_dr_ev = dTap * e_coul_raw + Tap * de_coul_raw_dr;
}

template <typename real>
REAXFF_HD void eval_nonbonded_pair(
  real r,
  real qi,
  real qj,
  const TwoBodyParamsT<real>& twbp,
  real p_vdW1,
  int vdw_type,
  int lgflag,
  real r_low,
  real r_cut,
  const real tap[8],
  real& e_vdw_ev,
  real& e_coul_ev,
  real& dE_dr_ev)
{
  real dEvdw_dr_ev, e_coul_unit_ev, dEcoul_unit_dr_ev;
  eval_nonbonded_components<real>(
    r,
    twbp,
    p_vdW1,
    vdw_type,
    lgflag,
    r_low,
    r_cut,
    tap,
    e_vdw_ev,
    dEvdw_dr_ev,
    e_coul_unit_ev,
    dEcoul_unit_dr_ev);
  const real qiqj = qi * qj;
  e_coul_ev = qiqj * e_coul_unit_ev;
  dE_dr_ev = dEvdw_dr_ev + qiqj * dEcoul_unit_dr_ev;
}

// Fast cubic Hermite lookup for QEq H_ij(r) (zero cbrt/taper in inner loop)
template <typename real>
REAXFF_HD real
eval_qeq_H_ij_table(real r, int gti, int gtj, int ti, int tj, const DeviceParamsT<real>& params)
{
  const int ntab = params.ctrl.tab_size;
  if (ntab > 0 && params.lr_table != nullptr && r >= params.ctrl.tab_rmin) {
    const real x = (r - params.ctrl.tab_rmin) * params.ctrl.tab_inv_dr;
    int idx = static_cast<int>(x);
    if (idx >= ntab)
      idx = ntab - 1;
    const real u = x - static_cast<real>(idx);
    const int base = (gti * params.num_gpumd_types + gtj) * (ntab + 1) + idx;
    const LRTableEntryT<real>& e0 = params.lr_table[base];
    const LRTableEntryT<real>& e1 = params.lr_table[base + 1];
    const real d = e1.e_coul - e0.e_coul;
    const real c2 = real(3.0) * d - real(2.0) * e0.m_coul - e1.m_coul;
    const real c3 = e0.m_coul + e1.m_coul - real(2.0) * d;
    const real e_coul_unit = e0.e_coul + u * (e0.m_coul + u * (c2 + u * c3));
    return e_coul_unit * qeq_over_ele<real>();
  }
  const real gamma_inv3 = params.tbp[params.idx2(ti, tj)].gamma;
  return eval_qeq_H_ij<real>(
    r, gamma_inv3, params.ctrl.nonb_low, params.ctrl.nonb_cut, params.ctrl.tap);
}

// Fast cubic Hermite lookup for vdW + Coulomb energy and radial force (zero pow/exp/cbrt)
template <typename real>
REAXFF_HD void eval_nonbonded_table(
  real r,
  real qi,
  real qj,
  int gti,
  int gtj,
  int ti,
  int tj,
  const DeviceParamsT<real>& params,
  real& e_vdw_ev,
  real& e_coul_ev,
  real& dE_dr_ev)
{
  const int ntab = params.ctrl.tab_size;
  if (ntab > 0 && params.lr_table != nullptr && r >= params.ctrl.tab_rmin) {
    const real inv_dr = params.ctrl.tab_inv_dr;
    const real x = (r - params.ctrl.tab_rmin) * inv_dr;
    int idx = static_cast<int>(x);
    if (idx >= ntab)
      idx = ntab - 1;
    const real u = x - static_cast<real>(idx);
    const int base = (gti * params.num_gpumd_types + gtj) * (ntab + 1) + idx;
    const LRTableEntryT<real>& e0 = params.lr_table[base];
    const LRTableEntryT<real>& e1 = params.lr_table[base + 1];

    const real dv = e1.e_vdw - e0.e_vdw;
    const real v2 = real(3.0) * dv - real(2.0) * e0.m_vdw - e1.m_vdw;
    const real v3 = e0.m_vdw + e1.m_vdw - real(2.0) * dv;
    e_vdw_ev = e0.e_vdw + u * (e0.m_vdw + u * (v2 + u * v3));
    const real dEvdw_dr = (e0.m_vdw + u * (real(2.0) * v2 + u * real(3.0) * v3)) * inv_dr;

    const real dc = e1.e_coul - e0.e_coul;
    const real c2 = real(3.0) * dc - real(2.0) * e0.m_coul - e1.m_coul;
    const real c3 = e0.m_coul + e1.m_coul - real(2.0) * dc;
    const real qiqj = qi * qj;
    e_coul_ev = qiqj * (e0.e_coul + u * (e0.m_coul + u * (c2 + u * c3)));
    const real dEcoul_dr = qiqj * (e0.m_coul + u * (real(2.0) * c2 + u * real(3.0) * c3)) * inv_dr;

    dE_dr_ev = dEvdw_dr + dEcoul_dr;
    return;
  }

  eval_nonbonded_pair<real>(
    r,
    qi,
    qj,
    params.tbp[params.idx2(ti, tj)],
    params.gp[28],
    params.ctrl.vdw_type,
    params.ctrl.lgflag,
    params.ctrl.nonb_low,
    params.ctrl.nonb_cut,
    params.ctrl.tap,
    e_vdw_ev,
    e_coul_ev,
    dE_dr_ev);
}

template <typename real>
REAXFF_HD void eval_nonbonded_table_ext(
  real r,
  real qi,
  real qj,
  int gti,
  int gtj,
  int ti,
  int tj,
  const DeviceParamsT<real>& params,
  real& e_vdw_ev,
  real& e_coul_ev,
  real& dE_dr_ev,
  real& dEcoul_unit_dr_ev)
{
  const int ntab = params.ctrl.tab_size;
  if (ntab > 0 && params.lr_table != nullptr && r >= params.ctrl.tab_rmin) {
    const real inv_dr = params.ctrl.tab_inv_dr;
    const real x = (r - params.ctrl.tab_rmin) * inv_dr;
    int idx = static_cast<int>(x);
    if (idx >= ntab)
      idx = ntab - 1;
    const real u = x - static_cast<real>(idx);
    const int base = (gti * params.num_gpumd_types + gtj) * (ntab + 1) + idx;
    const LRTableEntryT<real>& e0 = params.lr_table[base];
    const LRTableEntryT<real>& e1 = params.lr_table[base + 1];

    const real dv = e1.e_vdw - e0.e_vdw;
    const real v2 = real(3.0) * dv - real(2.0) * e0.m_vdw - e1.m_vdw;
    const real v3 = e0.m_vdw + e1.m_vdw - real(2.0) * dv;
    e_vdw_ev = e0.e_vdw + u * (e0.m_vdw + u * (v2 + u * v3));
    const real dEvdw_dr = (e0.m_vdw + u * (real(2.0) * v2 + u * real(3.0) * v3)) * inv_dr;

    const real dc = e1.e_coul - e0.e_coul;
    const real c2 = real(3.0) * dc - real(2.0) * e0.m_coul - e1.m_coul;
    const real c3 = e0.m_coul + e1.m_coul - real(2.0) * dc;
    const real qiqj = qi * qj;
    e_coul_ev = qiqj * (e0.e_coul + u * (e0.m_coul + u * (c2 + u * c3)));
    dEcoul_unit_dr_ev = (e0.m_coul + u * (real(2.0) * c2 + u * real(3.0) * c3)) * inv_dr;
    dE_dr_ev = dEvdw_dr + qiqj * dEcoul_unit_dr_ev;
    return;
  }

  real dEvdw_dr_ev, e_coul_unit_ev;
  eval_nonbonded_components<real>(
    r,
    params.tbp[params.idx2(ti, tj)],
    params.gp[28],
    params.ctrl.vdw_type,
    params.ctrl.lgflag,
    params.ctrl.nonb_low,
    params.ctrl.nonb_cut,
    params.ctrl.tap,
    e_vdw_ev,
    dEvdw_dr_ev,
    e_coul_unit_ev,
    dEcoul_unit_dr_ev);
  const real qiqj = qi * qj;
  e_coul_ev = qiqj * e_coul_unit_ev;
  dE_dr_ev = dEvdw_dr_ev + qiqj * dEcoul_unit_dr_ev;
}

template <typename real>
REAXFF_HD real eval_uncorrected_bo(
  real r,
  const TwoBodyParamsT<real>& twbp,
  real bo_cut,
  real& BO_s,
  real& BO_pi,
  real& BO_pi2,
  real& dBOp_s_dr,
  real& dBOp_pi_dr,
  real& dBOp_pi2_dr)
{
  BO_s = real(0.0);
  BO_pi = real(0.0);
  BO_pi2 = real(0.0);
  dBOp_s_dr = real(0.0);
  dBOp_pi_dr = real(0.0);
  dBOp_pi2_dr = real(0.0);

  real C12 = real(0.0), C34 = real(0.0), C56 = real(0.0);
  real Cln_BOp_s = real(0.0), Cln_BOp_pi = real(0.0), Cln_BOp_pi2 = real(0.0);
  const real inv_r = real(1.0) / r;

  if (twbp.r_s > real(0.0) && twbp.p_bo1 < real(0.0) && twbp.p_bo2 > real(0.0)) {
    C12 = twbp.p_bo1 * r_pow(r / twbp.r_s, twbp.p_bo2);
    BO_s = (real(1.0) + bo_cut) * r_exp(C12);
    Cln_BOp_s = twbp.p_bo2 * C12 * inv_r;
  }
  if (twbp.r_p > real(0.0) && twbp.p_bo3 < real(0.0) && twbp.p_bo4 > real(0.0)) {
    C34 = twbp.p_bo3 * r_pow(r / twbp.r_p, twbp.p_bo4);
    BO_pi = r_exp(C34);
    Cln_BOp_pi = twbp.p_bo4 * C34 * inv_r;
  }
  if (twbp.r_pp > real(0.0) && twbp.p_bo5 < real(0.0) && twbp.p_bo6 > real(0.0)) {
    C56 = twbp.p_bo5 * r_pow(r / twbp.r_pp, twbp.p_bo6);
    BO_pi2 = r_exp(C56);
    Cln_BOp_pi2 = twbp.p_bo6 * C56 * inv_r;
  }

  real BO = BO_s + BO_pi + BO_pi2;
  if (BO < bo_cut) {
    BO_s = BO_pi = BO_pi2 = real(0.0);
    return real(0.0);
  }

  dBOp_s_dr = Cln_BOp_s * BO_s;
  dBOp_pi_dr = Cln_BOp_pi * BO_pi;
  dBOp_pi2_dr = Cln_BOp_pi2 * BO_pi2;

  BO_s -= bo_cut;
  if (BO_s < real(0.0))
    BO_s = real(0.0);
  BO = BO_s + BO_pi + BO_pi2;
  return BO;
}

template <typename real>
REAXFF_HD void eval_corrected_bo(
  const SingleBodyParamsT<real>& sbp_i,
  const SingleBodyParamsT<real>& sbp_j,
  const TwoBodyParamsT<real>& twbp,
  real p_boc1,
  real p_boc2,
  real Delta_p_i,
  real Delta_p_j,
  real Delta_boc_i,
  real Delta_boc_j,
  real BOp_s,
  real BOp_pi,
  real BOp_pi2,
  real& BO,
  real& BO_s,
  real& BO_pi,
  real& BO_pi2,
  real& C1dbo,
  real& C2dbo,
  real& C3dbo,
  real& C1dbopi,
  real& C2dbopi,
  real& C3dbopi,
  real& C4dbopi,
  real& C1dbopi2,
  real& C2dbopi2,
  real& C3dbopi2,
  real& C4dbopi2)
{
  const real BOp = BOp_s + BOp_pi + BOp_pi2;

  real f1 = real(1.0), df1_di = real(0.0), df1_dj = real(0.0);
  real f4 = real(1.0), df4_di = real(0.0), df4_dBOp = real(0.0);
  real f5 = real(1.0), df5_dj = real(0.0), df5_dBOp = real(0.0);

  if (twbp.ovc >= real(0.001)) {
    // Log-sum-exp for f3 (overflow-proof in both FP32 and FP64)
    const real a2i = -p_boc2 * Delta_p_i;
    const real a2j = -p_boc2 * Delta_p_j;
    const real m2 = (a2i > a2j) ? a2i : a2j;
    const real e2i = r_exp_clamped(a2i - m2);
    const real e2j = r_exp_clamped(a2j - m2);
    const real sum_e2 = e2i + e2j;
    const real f3 = (-real(1.0) / p_boc2) * (m2 + r_log(real(0.5) * sum_e2));
    const real inv_sum_e2 = real(1.0) / sum_e2;
    const real df3_di = e2i * inv_sum_e2;
    const real df3_dj = e2j * inv_sum_e2;

    // Shifted exponential scaling for f1 and df1 (eliminates FP32 exp/square overflow)
    const real a1i = -p_boc1 * Delta_p_i;
    const real a1j = -p_boc1 * Delta_p_j;
    real m1 = real(0.0);
    if (a1i > m1)
      m1 = a1i;
    if (a1j > m1)
      m1 = a1j;
    const real s = r_exp_clamped(-m1);
    const real e1i = r_exp_clamped(a1i - m1);
    const real e1j = r_exp_clamped(a1j - m1);
    const real f2s = e1i + e1j;
    const real sf3 = s * f3;

    const real u1_ij = s * sbp_i.valency + f2s;
    const real u1_ji = s * sbp_j.valency + f2s;
    const real d1_ij = u1_ij + sf3;
    const real d1_ji = u1_ji + sf3;
    const real inv_d1_ij = real(1.0) / d1_ij;
    const real inv_d1_ji = real(1.0) / d1_ji;
    f1 = real(0.5) * (u1_ij * inv_d1_ij + u1_ji * inv_d1_ji);

    const real df2s_di = -p_boc1 * e1i;
    const real df2s_dj = -p_boc1 * e1j;
    const real sdf3_di = s * df3_di;
    const real sdf3_dj = s * df3_dj;
    const real inv_d1_ij2 = inv_d1_ij * inv_d1_ij;
    const real inv_d1_ji2 = inv_d1_ji * inv_d1_ji;
    df1_di = real(0.5) * ((sf3 * df2s_di - u1_ij * sdf3_di) * inv_d1_ij2 +
                          (sf3 * df2s_di - u1_ji * sdf3_di) * inv_d1_ji2);
    df1_dj = real(0.5) * ((sf3 * df2s_dj - u1_ij * sdf3_dj) * inv_d1_ij2 +
                          (sf3 * df2s_dj - u1_ji * sdf3_dj) * inv_d1_ji2);
  }

  if (twbp.v13cor >= real(0.001)) {
    const real arg_f4 = -(twbp.p_boc4 * BOp * BOp - Delta_boc_i) * twbp.p_boc3 + twbp.p_boc5;
    const real arg_f5 = -(twbp.p_boc4 * BOp * BOp - Delta_boc_j) * twbp.p_boc3 + twbp.p_boc5;
    f4 = real(1.0) / (real(1.0) + r_exp_clamped(arg_f4));
    f5 = real(1.0) / (real(1.0) + r_exp_clamped(arg_f5));

    // Exact identity: f4^2 * exp(arg_f4) = f4 * (1 - f4), zero 0*Inf=NaN
    const real f4_tmp = -f4 * (real(1.0) - f4) * twbp.p_boc3;
    df4_di = f4_tmp;
    df4_dBOp = f4_tmp * (-real(2.0) * twbp.p_boc4 * BOp);

    const real f5_tmp = -f5 * (real(1.0) - f5) * twbp.p_boc3;
    df5_dj = f5_tmp;
    df5_dBOp = f5_tmp * (-real(2.0) * twbp.p_boc4 * BOp);
  }

  const real f45 = f4 * f5;
  const real f145 = f1 * f45;
  BO = BOp * f145;

  const real f1145 = f1 * f145;
  BO_pi = BOp_pi * f1145;
  BO_pi2 = BOp_pi2 * f1145;
  BO_s = BO - (BO_pi + BO_pi2);
  if (BO_s < real(0.0))
    BO_s = real(0.0);

  const real df45_dBOp = df4_dBOp * f5 + f4 * df5_dBOp;
  C1dbo = f145 + BOp * f1 * df45_dBOp;
  C2dbo = BOp * (df1_di * f45 + f1 * df4_di * f5);
  C3dbo = BOp * (df1_dj * f45 + f1 * f4 * df5_dj);

  C1dbopi = f1145;
  C2dbopi = BOp_pi * f1 * f1 * df45_dBOp;
  C3dbopi = BOp_pi * (real(2.0) * f1 * df1_di * f45 + f1 * f1 * df4_di * f5);
  C4dbopi = BOp_pi * (real(2.0) * f1 * df1_dj * f45 + f1 * f1 * f4 * df5_dj);

  C1dbopi2 = f1145;
  C2dbopi2 = BOp_pi2 * f1 * f1 * df45_dBOp;
  C3dbopi2 = BOp_pi2 * (real(2.0) * f1 * df1_di * f45 + f1 * f1 * df4_di * f5);
  C4dbopi2 = BOp_pi2 * (real(2.0) * f1 * df1_dj * f45 + f1 * f1 * f4 * df5_dj);

  if (BO < real(1.0e-10)) {
    BO = BO_s = BO_pi = BO_pi2 = real(0.0);
    C1dbo = C2dbo = C3dbo = real(0.0);
    C1dbopi = C2dbopi = C3dbopi = C4dbopi = real(0.0);
    C1dbopi2 = C2dbopi2 = C3dbopi2 = C4dbopi2 = real(0.0);
  }
}

template <typename real>
REAXFF_HD void eval_bond_energy(
  const TwoBodyParamsT<real>& twbp,
  real BO_s,
  real BO_pi,
  real BO_pi2,
  real& e_bond_kcal,
  real& dE_dBO,
  real& dE_dBOpi,
  real& dE_dBOpi2)
{
  real CEbo = real(0.0);
  real e_s = real(0.0);

  if (BO_s > real(1.0e-12)) {
    const real pow_BOs_be2 = r_pow(BO_s, twbp.p_be2);
    const real exp_be12 = r_exp(twbp.p_be1 * (real(1.0) - pow_BOs_be2));
    e_s = -twbp.De_s * BO_s * exp_be12;
    CEbo = -twbp.De_s * exp_be12 * (real(1.0) - twbp.p_be1 * twbp.p_be2 * pow_BOs_be2);
  }

  e_bond_kcal = e_s - twbp.De_p * BO_pi - twbp.De_pp * BO_pi2;
  dE_dBO = CEbo;
  dE_dBOpi = -twbp.De_p - CEbo;
  dE_dBOpi2 = -twbp.De_pp - CEbo;
}

// Terminal triple-bond stabilization (C-O / O-C bonds)
template <typename real>
REAXFF_HD bool
is_co_pair(const SingleBodyParamsT<real>& sbp_i, const SingleBodyParamsT<real>& sbp_j)
{
  const bool i_c = (sbp_i.name[0] == 'C' && sbp_i.name[1] == '\0');
  const bool i_o = (sbp_i.name[0] == 'O' && sbp_i.name[1] == '\0');
  const bool j_c = (sbp_j.name[0] == 'C' && sbp_j.name[1] == '\0');
  const bool j_o = (sbp_j.name[0] == 'O' && sbp_j.name[1] == '\0');
  return (i_c && j_o) || (i_o && j_c);
}

template <typename real>
REAXFF_HD void eval_triple_bond_stabilization(
  const real* gp,
  real BO,
  real total_bo_i,
  real total_bo_j,
  real Delta_i,
  real Delta_j,
  real& e_trip_kcal,
  real& dE_dBO,
  real& dE_dDelta_i,
  real& dE_dDelta_j)
{
  e_trip_kcal = real(0.0);
  dE_dBO = real(0.0);
  dE_dDelta_i = real(0.0);
  dE_dDelta_j = real(0.0);

  const real gp10 = gp[10];
  if (r_fabs(gp10) <= real(1.0e-12) || BO < real(1.0))
    return;

  const real gp3 = gp[3];
  const real gp4 = gp[4];
  const real gp7 = gp[7];
  const real diff_bo = BO - real(2.5);
  const real exphu = r_exp_clamped(-gp7 * diff_bo * diff_bo);
  const real exphua1 = r_exp_clamped(-gp3 * (total_bo_i - BO));
  const real exphub1 = r_exp_clamped(-gp3 * (total_bo_j - BO));
  const real exphuov = r_exp_clamped(gp4 * (Delta_i + Delta_j));
  const real hulpov = real(1.0) / (real(1.0) + real(25.0) * exphuov);
  const real sum_ab = exphua1 + exphub1;
  const real pref = gp10 * exphu * hulpov;

  e_trip_kcal = pref * sum_ab;
  dE_dBO = e_trip_kcal * (gp3 - real(2.0) * gp7 * diff_bo);
  const real d_ov = real(25.0) * gp4 * exphuov * hulpov * sum_ab;
  dE_dDelta_i = -pref * (gp3 * exphua1 + d_ov);
  dE_dDelta_j = -pref * (gp3 * exphub1 + d_ov);
}

template <typename real>
REAXFF_HD void eval_atom_lone_pair_state(
  const SingleBodyParamsT<real>& sbp, real p_lp1, real total_bo, AtomBondStateT<real>& st)
{
  st.total_bo = total_bo;
  st.Delta = total_bo - sbp.valency;
  st.Delta_e = total_bo - sbp.valency_e;
  st.Delta_val = total_bo - sbp.valency_val;
  st.Delta_boc_corr = total_bo - sbp.valency_boc;

  const real int_val = r_trunc(real(0.5) * st.Delta_e);
  const real vlpex = st.Delta_e - real(2.0) * int_val;
  const real two_p = real(2.0) + vlpex;
  const real explp1 = r_exp(-p_lp1 * two_p * two_p);
  const real nlp = explp1 - int_val;

  st.vlpex = vlpex;
  st.nlp = nlp;
  st.Delta_lp = sbp.nlp_opt - nlp;
  st.dDelta_lp = real(2.0) * p_lp1 * two_p * explp1;
}

template <typename real>
REAXFF_HD void eval_angle_geometry(
  real xji,
  real yji,
  real zji,
  real dji,
  real xjk,
  real yjk,
  real zjk,
  real djk,
  real& cos_theta,
  real& sin_theta,
  real& theta,
  real dcos_drji[3],
  real dcos_drjk[3])
{
  const real inv_ji = real(1.0) / dji;
  const real inv_jk = real(1.0) / djk;
  const real inv_jijk = inv_ji * inv_jk;
  real c = (xji * xjk + yji * yjk + zji * zjk) * inv_jijk;
  if (c > real(1.0))
    c = real(1.0);
  if (c < -real(1.0))
    c = -real(1.0);
  cos_theta = c;
  theta = r_acos(c);
  sin_theta = r_sin(theta);
  if (sin_theta < real(1.0e-5))
    sin_theta = real(1.0e-5);

  const real inv_ji2 = inv_ji * inv_ji;
  const real inv_jk2 = inv_jk * inv_jk;
  dcos_drji[0] = xjk * inv_jijk - c * xji * inv_ji2;
  dcos_drji[1] = yjk * inv_jijk - c * yji * inv_ji2;
  dcos_drji[2] = zjk * inv_jijk - c * zji * inv_ji2;

  dcos_drjk[0] = xji * inv_jijk - c * xjk * inv_jk2;
  dcos_drjk[1] = yji * inv_jijk - c * yjk * inv_jk2;
  dcos_drjk[2] = zji * inv_jijk - c * zjk * inv_jk2;
}

// Work on directed bond vectors i->j, j->k, k->l. Normalize the plane
// normals before differentiating so nearly linear bonds retain their direction.
struct DihedralVec {
  double x, y, z;
};

REAXFF_HD double dihedral_dot(DihedralVec a, DihedralVec b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

REAXFF_HD double dihedral_det(double a, double b, double c, double d)
{
  const double cd = c * d;
  return fma(a, b, -cd) + fma(-c, d, cd);
}

REAXFF_HD DihedralVec dihedral_cross(DihedralVec a, DihedralVec b)
{
  return {
    dihedral_det(a.y, b.z, a.z, b.y),
    dihedral_det(a.z, b.x, a.x, b.z),
    dihedral_det(a.x, b.y, a.y, b.x)};
}

REAXFF_HD DihedralVec dihedral_scale(DihedralVec a, double s)
{
  return {a.x * s, a.y * s, a.z * s};
}

REAXFF_HD DihedralVec dihedral_add(DihedralVec a, DihedralVec b)
{
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

struct DihedralGeometry {
  DihedralVec u, v, w, n, m; // unit bonds and unit plane normals
  double lu, lv, lw, ln, lm, cosine, s1, s2;
};

template <typename real>
REAXFF_HD bool
eval_dihedral_geometry(const real a[3], const real b[3], const real c[3], DihedralGeometry& g)
{
  const DihedralVec u = {a[0], a[1], a[2]}, v = {b[0], b[1], b[2]}, w = {c[0], c[1], c[2]};
  const DihedralVec n = dihedral_cross(u, v), m = dihedral_cross(v, w);
  g.lu = sqrt(dihedral_dot(u, u));
  g.lv = sqrt(dihedral_dot(v, v));
  g.lw = sqrt(dihedral_dot(w, w));
  g.ln = sqrt(dihedral_dot(n, n));
  g.lm = sqrt(dihedral_dot(m, m));
  g.s1 = g.s2 = 0.0;
  g.cosine = 1.0;
  if (g.lu < 1e-6 || g.lv < 1e-6 || g.lw < 1e-6)
    return false;
  g.s1 = fmin(1.0, g.ln / (g.lu * g.lv));
  g.s2 = fmin(1.0, g.lm / (g.lv * g.lw));
  if (g.ln == 0.0 || g.lm == 0.0)
    return false;
  g.u = dihedral_scale(u, 1.0 / g.lu);
  g.v = dihedral_scale(v, 1.0 / g.lv);
  g.w = dihedral_scale(w, 1.0 / g.lw);
  g.n = dihedral_scale(n, 1.0 / g.ln);
  g.m = dihedral_scale(m, 1.0 / g.lm);
  g.cosine = fmax(-1.0, fmin(1.0, dihedral_dot(g.n, g.m)));
  return true;
}

// Differentiate the same normalized cross products used by the energy.
// Weight the cosine gradient before dividing by the small normal lengths.
template <typename real>
REAXFF_HD void dihedral_energy_gradients(
  const DihedralGeometry& g, double dc, double ds1, double ds2, real ga[3], real gb[3], real gc[3])
{
  const DihedralVec dn =
    dihedral_scale(dihedral_add(g.m, dihedral_scale(g.n, -g.cosine)), dc / g.ln);
  const DihedralVec dm =
    dihedral_scale(dihedral_add(g.n, dihedral_scale(g.m, -g.cosine)), dc / g.lm);
  const double uv = dihedral_dot(g.u, g.v), vw = dihedral_dot(g.v, g.w);
  const DihedralVec du = dihedral_add(
    dihedral_scale(dihedral_cross(g.v, dn), g.lv),
    dihedral_scale(dihedral_cross(g.u, g.n), ds1 * uv / g.lu));
  const DihedralVec dv = dihedral_add(
    dihedral_add(
      dihedral_scale(dihedral_cross(dn, g.u), g.lu), dihedral_scale(dihedral_cross(g.w, dm), g.lw)),
    dihedral_add(
      dihedral_scale(dihedral_cross(g.n, g.v), ds1 * uv / g.lv),
      dihedral_scale(dihedral_cross(g.v, g.m), ds2 * vw / g.lv)));
  const DihedralVec dw = dihedral_add(
    dihedral_scale(dihedral_cross(dm, g.v), g.lv),
    dihedral_scale(dihedral_cross(g.m, g.w), ds2 * vw / g.lw));
  ga[0] = real(du.x);
  ga[1] = real(du.y);
  ga[2] = real(du.z);
  gb[0] = real(dv.x);
  gb[1] = real(dv.y);
  gb[2] = real(dv.z);
  gc[0] = real(dw.x);
  gc[1] = real(dw.y);
  gc[2] = real(dw.z);
}

} // namespace reaxff
