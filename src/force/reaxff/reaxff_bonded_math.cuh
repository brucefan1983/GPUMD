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

#include "reaxff_math.cuh"
#include "reaxff_types.cuh"
#include <cmath>

namespace reaxff
{

template <typename real>
REAXFF_HD void eval_lp_over_under_atom(
  const SingleBodyParamsT<real>& sbp_i,
  const real* gp,
  const AtomBondStateT<real>& st_i,
  real sum_ovun1,
  real sum_ovun2,
  real& e_lp,
  real& e_over,
  real& e_under,
  real& dE_dDelta_i,
  real& dE_dsum_ovun1,
  real& dE_dsum_ovun2)
{
  const real p_ovun3 = gp[32];
  const real p_ovun4 = gp[31];
  const real p_ovun6 = gp[6];
  const real p_ovun7 = gp[8];
  const real p_ovun8 = gp[9];

  const real dlp = st_i.Delta_lp;
  const real ddl_dDe = st_i.dDelta_lp;
  const real inv_lp = real(1.0) / (real(1.0) + r_exp_clamped(-real(75.0) * dlp));
  e_lp = sbp_i.p_lp2 * dlp * inv_lp;
  const real dElp_ddlp =
    sbp_i.p_lp2 * inv_lp * (real(1.0) + real(75.0) * dlp * (real(1.0) - inv_lp));
  const real dE_dDi = dElp_ddlp * ddl_dDe;

  const real dfvl = (sbp_i.mass > real(21.0)) ? real(0.0) : real(1.0);
  const real exp_34 = p_ovun3 * r_exp_clamped(p_ovun4 * sum_ovun2);
  const real F_34 = real(1.0) / (real(1.0) + exp_34);
  const real D_corr = st_i.Delta - dfvl * dlp * F_34;
  const real dDcorr_dDi = real(1.0) - dfvl * F_34 * ddl_dDe;
  const real dDcorr_dS2 = dfvl * dlp * F_34 * (real(1.0) - F_34) * p_ovun4;

  const real B = D_corr + sbp_i.valency + real(1.0e-8);
  const real G_ov = real(1.0) / (real(1.0) + r_exp_clamped(sbp_i.p_ovun2 * D_corr));
  real dEov_dDcorr = real(0.0);
  if (r_fabs(B) > real(1.0e-10)) {
    const real inv_B = real(1.0) / B;
    e_over = sum_ovun1 * (D_corr * inv_B) * G_ov;
    dE_dsum_ovun1 = (D_corr * inv_B) * G_ov;
    dEov_dDcorr = sum_ovun1 * G_ov *
                  ((sbp_i.valency + real(1.0e-8)) * inv_B * inv_B -
                   (D_corr * inv_B) * sbp_i.p_ovun2 * (real(1.0) - G_ov));
  } else {
    e_over = real(0.0);
    dE_dsum_ovun1 = real(0.0);
  }

  const real exp_u6 = r_exp_clamped(p_ovun6 * D_corr);
  const real U2 = real(1.0) / (real(1.0) + r_exp_clamped(-sbp_i.p_ovun2 * D_corr));
  const real U8 = real(1.0) / (real(1.0) + p_ovun7 * r_exp_clamped(p_ovun8 * sum_ovun2));
  const real N_u = real(1.0) - exp_u6;
  e_under = -sbp_i.p_ovun5 * N_u * U2 * U8;

  const real dEun_dDcorr =
    -sbp_i.p_ovun5 * U8 * (-p_ovun6 * exp_u6 * U2 + N_u * sbp_i.p_ovun2 * (real(1.0) - U2) * U2);
  const real dEun_dS2 = -e_under * p_ovun8 * (real(1.0) - U8);

  const real dE_dDcorr = dEov_dDcorr + dEun_dDcorr;
  dE_dDelta_i = dE_dDi + dE_dDcorr * dDcorr_dDi;
  dE_dsum_ovun2 = dE_dDcorr * dDcorr_dS2 + dEun_dS2;
}

template <typename real>
REAXFF_HD bool
is_cc_pair(const SingleBodyParamsT<real>& sbp_i, const SingleBodyParamsT<real>& sbp_j)
{
  return (sbp_i.name[0] == 'C' && sbp_i.name[1] == '\0') &&
         (sbp_j.name[0] == 'C' && sbp_j.name[1] == '\0');
}

// C2 correction (per directed C-C bond on atom i)
template <typename real>
REAXFF_HD void eval_c2_correction(
  real gp5, real BO_ij, real Delta_i, real& e_c2_kcal, real& dE_dBO_ij, real& dE_dDelta_i)
{
  e_c2_kcal = real(0.0);
  dE_dBO_ij = real(0.0);
  dE_dDelta_i = real(0.0);
  if (r_fabs(gp5) <= real(0.001))
    return;

  const real d2 = Delta_i * Delta_i;
  const real d3 = d2 * Delta_i;
  const real shift = BO_ij - Delta_i - real(0.04) * d2 * d2;
  if (shift > real(3.0)) {
    const real exphu = shift - real(3.0);
    e_c2_kcal = gp5 * exphu * exphu;
    const real d_shift = real(2.0) * gp5 * exphu;
    dE_dBO_ij = d_shift;
    dE_dDelta_i = -d_shift * (real(1.0) + real(0.16) * d3);
  }
}

template <typename real>
REAXFF_HD void eval_valence_angle_term(
  const SingleBodyParamsT<real>& sbp_j,
  const ThreeBodyParamT<real>& prm,
  const real* gp,
  real BO_ij,
  real BO_jk,
  real total_bo_i,
  real total_bo_k,
  real Delta_j,
  real Delta_boc_j,
  real Delta_val_j,
  real theta,
  real SBO2,
  real dSBO2_dSBO,
  real& e_val,
  real& e_pen,
  real& e_coa,
  real& dE_dtheta,
  real& dE_dBOij,
  real& dE_dBOjk,
  real& dE_dDelta_j,
  real& dE_dSBO,
  real& dE_dDelta_i,
  real& dE_dDelta_k)
{
  const real p_val6 = gp[14];
  const real p_val10 = gp[17];
  const real p_pen2 = gp[19];
  const real p_pen3 = gp[20];
  const real p_pen4 = gp[21];
  const real p_coa2 = gp[2];
  const real p_coa3 = gp[38];
  const real p_coa4 = gp[30];

  e_val = e_pen = e_coa = real(0.0);
  dE_dtheta = dE_dBOij = dE_dBOjk = dE_dDelta_j = dE_dSBO = dE_dDelta_i = dE_dDelta_k = real(0.0);

  if (r_fabs(prm.p_val1) > real(0.001)) {
    const real exp_v10 = r_exp(-p_val10 * (real(2.0) - SBO2));
    const real theta_00_rad = prm.theta_00 * deg_to_rad<real>();
    const real theta_0 = reax_pi<real>() - theta_00_rad * (real(1.0) - exp_v10);
    const real dtheta0_dSBO = theta_00_rad * p_val10 * exp_v10 * dSBO2_dSBO;

    const real pow_ij = r_pow(BO_ij, prm.p_val4);
    const real exp_ij = r_exp(-sbp_j.p_val3 * pow_ij);
    const real f7_ij = real(1.0) - exp_ij;
    const real df7_ij = sbp_j.p_val3 * prm.p_val4 * (pow_ij / BO_ij) * exp_ij;

    const real pow_jk = r_pow(BO_jk, prm.p_val4);
    const real exp_jk = r_exp(-sbp_j.p_val3 * pow_jk);
    const real f7_jk = real(1.0) - exp_jk;
    const real df7_jk = sbp_j.p_val3 * prm.p_val4 * (pow_jk / BO_jk) * exp_jk;

    real ratio_f8, dratio_f8;
    eval_exp_ratio_211<real>(
      p_val6 * Delta_boc_j, -prm.p_val7 * Delta_boc_j, p_val6, -prm.p_val7, ratio_f8, dratio_f8);
    const real f8 = sbp_j.p_val5 - (sbp_j.p_val5 - real(1.0)) * ratio_f8;
    const real df8 = -(sbp_j.p_val5 - real(1.0)) * dratio_f8;

    const real dth = theta_0 - theta;
    const real exp_th = r_exp(-prm.p_val2 * dth * dth);
    const real ang_term =
      (prm.p_val1 > real(0.0)) ? (prm.p_val1 * (real(1.0) - exp_th)) : (-prm.p_val1 * exp_th);
    const real dang_ddth = real(2.0) * prm.p_val1 * prm.p_val2 * dth * exp_th;

    e_val = f7_ij * f7_jk * f8 * ang_term;
    dE_dBOij += df7_ij * f7_jk * f8 * ang_term;
    dE_dBOjk += f7_ij * df7_jk * f8 * ang_term;
    dE_dDelta_j += f7_ij * f7_jk * df8 * ang_term;
    dE_dtheta += -f7_ij * f7_jk * f8 * dang_ddth;
    dE_dSBO += f7_ij * f7_jk * f8 * dang_ddth * dtheta0_dSBO;
  }

  if (r_fabs(prm.p_pen1) > real(1.0e-10)) {
    real f9, df9;
    eval_exp_ratio_211<real>(-p_pen3 * Delta_j, p_pen4 * Delta_j, -p_pen3, p_pen4, f9, df9);

    const real d_ij = BO_ij - real(2.0);
    const real d_jk = BO_jk - real(2.0);
    const real exp_ij = r_exp(-p_pen2 * d_ij * d_ij);
    const real exp_jk = r_exp(-p_pen2 * d_jk * d_jk);

    e_pen = prm.p_pen1 * f9 * exp_ij * exp_jk;
    dE_dDelta_j += prm.p_pen1 * df9 * exp_ij * exp_jk;
    dE_dBOij += e_pen * (-real(2.0) * p_pen2 * d_ij);
    dE_dBOjk += e_pen * (-real(2.0) * p_pen2 * d_jk);
  }

  if (r_fabs(prm.p_coa1) > real(1.0e-10)) {
    const real inv_c2 = real(1.0) / (real(1.0) + r_exp_clamped(p_coa2 * Delta_val_j));
    const real diff_i = total_bo_i - BO_ij;
    const real diff_k = total_bo_k - BO_jk;
    const real d15_ij = BO_ij - real(1.5);
    const real d15_jk = BO_jk - real(1.5);

    const real exp_c3i = r_exp_clamped(-p_coa3 * diff_i * diff_i);
    const real exp_c3k = r_exp_clamped(-p_coa3 * diff_k * diff_k);
    const real exp_c4ij = r_exp_clamped(-p_coa4 * d15_ij * d15_ij);
    const real exp_c4jk = r_exp_clamped(-p_coa4 * d15_jk * d15_jk);

    e_coa = prm.p_coa1 * inv_c2 * exp_c3i * exp_c3k * exp_c4ij * exp_c4jk;
    dE_dDelta_j += -e_coa * p_coa2 * (real(1.0) - inv_c2);
    dE_dDelta_i += e_coa * (-real(2.0) * p_coa3 * diff_i);
    dE_dDelta_k += e_coa * (-real(2.0) * p_coa3 * diff_k);
    dE_dBOij += e_coa * (real(2.0) * p_coa3 * diff_i - real(2.0) * p_coa4 * d15_ij);
    dE_dBOjk += e_coa * (real(2.0) * p_coa3 * diff_k - real(2.0) * p_coa4 * d15_jk);
  }
}

template <typename real>
REAXFF_HD void eval_torsion_conj_term(
  const FourBodyParamT<real>& prm,
  const real* gp,
  real BO_ij,
  real BO_jk,
  real BO_kl,
  real BO_jk_pi,
  real Delta_val_j,
  real Delta_val_k,
  real cos_omega,
  real sin_ijk,
  real sin_jkl,
  real& e_tors,
  real& e_conj,
  real& dE_dcos_omega,
  real& dE_dsin_ijk,
  real& dE_dsin_jkl,
  real& dE_dBOij,
  real& dE_dBOjk,
  real& dE_dBOkl,
  real& dE_dBOjk_pi,
  real& dE_dDelta_jk)
{
  const real p_tor2 = gp[23];
  const real p_tor3 = gp[24];
  const real p_tor4 = gp[25];
  const real p_cot2 = gp[27];

  const real djk_sum = Delta_val_j + Delta_val_k;
  const real exp_t2_ij = r_exp(-p_tor2 * BO_ij);
  const real exp_t2_jk = r_exp(-p_tor2 * BO_jk);
  const real exp_t2_kl = r_exp(-p_tor2 * BO_kl);
  const real f10_ij = real(1.0) - exp_t2_ij;
  const real f10_jk = real(1.0) - exp_t2_jk;
  const real f10_kl = real(1.0) - exp_t2_kl;
  const real f10 = f10_ij * f10_jk * f10_kl;

  real f11, df11;
  eval_exp_ratio_211<real>(-p_tor3 * djk_sum, p_tor4 * djk_sum, -p_tor3, p_tor4, f11, df11);

  const real arg_v2 = real(2.0) - BO_jk_pi - f11;
  const real exp_v2 = r_exp(prm.p_tor1 * arg_v2 * arg_v2);

  const real c = cos_omega;
  const real c2 = c * c;
  const real cos_2w = real(2.0) * c2 - real(1.0);
  const real cos_3w = real(4.0) * c2 * c - real(3.0) * c;
  const real dcos2w_dc = real(4.0) * c;
  const real dcos3w_dc = real(12.0) * c2 - real(3.0);

  const real V_bracket = real(0.5) * prm.V1 * (real(1.0) + c) +
                         real(0.5) * prm.V2 * exp_v2 * (real(1.0) - cos_2w) +
                         real(0.5) * prm.V3 * (real(1.0) + cos_3w);

  const real dV_dc =
    real(0.5) * prm.V1 - real(0.5) * prm.V2 * exp_v2 * dcos2w_dc + real(0.5) * prm.V3 * dcos3w_dc;

  const real sin_prod = sin_ijk * sin_jkl;
  e_tors = f10 * sin_prod * V_bracket;

  const real dV_darg = prm.V2 * exp_v2 * prm.p_tor1 * arg_v2 * (real(1.0) - cos_2w);
  dE_dBOjk_pi = f10 * sin_prod * (-dV_darg);
  dE_dDelta_jk = f10 * sin_prod * (-dV_darg * df11);

  dE_dBOij = (p_tor2 * exp_t2_ij) * f10_jk * f10_kl * sin_prod * V_bracket;
  dE_dBOjk = f10_ij * (p_tor2 * exp_t2_jk) * f10_kl * sin_prod * V_bracket;
  dE_dBOkl = f10_ij * f10_jk * (p_tor2 * exp_t2_kl) * sin_prod * V_bracket;

  dE_dcos_omega = f10 * sin_prod * dV_dc;
  dE_dsin_ijk = f10 * sin_jkl * V_bracket;
  dE_dsin_jkl = f10 * sin_ijk * V_bracket;

  const real d15_ij = BO_ij - real(1.5);
  const real d15_jk = BO_jk - real(1.5);
  const real d15_kl = BO_kl - real(1.5);
  const real f12 = r_exp(-p_cot2 * (d15_ij * d15_ij + d15_jk * d15_jk + d15_kl * d15_kl));
  const real conj_ang = real(1.0) + (c2 - real(1.0)) * sin_prod;
  e_conj = prm.p_cot1 * f12 * conj_ang;

  dE_dBOij += e_conj * (-real(2.0) * p_cot2 * d15_ij);
  dE_dBOjk += e_conj * (-real(2.0) * p_cot2 * d15_jk);
  dE_dBOkl += e_conj * (-real(2.0) * p_cot2 * d15_kl);
  dE_dcos_omega += prm.p_cot1 * f12 * (real(2.0) * c * sin_prod);
  dE_dsin_ijk += prm.p_cot1 * f12 * (c2 - real(1.0)) * sin_jkl;
  dE_dsin_jkl += prm.p_cot1 * f12 * (c2 - real(1.0)) * sin_ijk;
}

template <typename real>
REAXFF_HD void eval_hbond_term(
  const HBondParamsT<real>& hbp,
  real BO_ij,
  real r_jk,
  real cos_theta,
  real& e_hb,
  real& dE_dBOij,
  real& dE_drjk,
  real& dE_dcos_theta)
{
  const real exp_hb2 = r_exp(-hbp.p_hb2 * BO_ij);
  const real f_bo = real(1.0) - exp_hb2;

  const real inv_rjk = real(1.0) / r_jk;
  const real inv_r0 = real(1.0) / hbp.r0_hb;
  const real exp_hb3 = r_exp(-hbp.p_hb3 * (hbp.r0_hb * inv_rjk + r_jk * inv_r0 - real(2.0)));
  const real d_ratio_dr = -hbp.r0_hb * inv_rjk * inv_rjk + inv_r0;

  const real sin2_half = real(0.5) * (real(1.0) - cos_theta);
  const real sin4_half = sin2_half * sin2_half;

  e_hb = hbp.p_hb1 * f_bo * exp_hb3 * sin4_half;
  dE_dBOij = hbp.p_hb1 * (hbp.p_hb2 * exp_hb2) * exp_hb3 * sin4_half;
  dE_drjk = e_hb * (-hbp.p_hb3 * d_ratio_dr);
  dE_dcos_theta = hbp.p_hb1 * f_bo * exp_hb3 * (-sin2_half);
}

} // namespace reaxff
