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
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace reaxff
{

// Host-side parsed force field stored in full double precision, plus precision choice.
struct ForceFieldHost {
  int num_ff_types = 0;
  int num_gpumd_types = 0;
  int type_map[MAX_GPUMD_TYPES] = {0};
  std::vector<std::string> gpumd_symbols;
  std::string ffield_path;
  bool use_double = false; // controlled by "precision single|double" in reaxff.txt

  double gp[MAX_GLOBAL_PARAMS] = {0.0};
  int n_global = 0;
  ControlParamsT<double> ctrl;

  std::vector<SingleBodyParamsT<double>> sbp;
  std::vector<TwoBodyParamsT<double>> tbp;
  std::vector<ThreeBodyHeaderT<double>> thbp;
  std::vector<FourBodyHeaderT<double>> fbp;
  std::vector<HBondParamsT<double>> hbp;
};

template <typename real>
struct ForceFieldTyped {
  int num_ff_types = 0;
  int num_gpumd_types = 0;
  int type_map[MAX_GPUMD_TYPES] = {0};
  real gp[MAX_GLOBAL_PARAMS] = {real(0.0)};
  ControlParamsT<real> ctrl;

  std::vector<SingleBodyParamsT<real>> sbp;
  std::vector<TwoBodyParamsT<real>> tbp;
  std::vector<ThreeBodyHeaderT<real>> thbp;
  std::vector<FourBodyHeaderT<real>> fbp;
  std::vector<HBondParamsT<real>> hbp;
  std::vector<LRTableEntryT<real>> lr_table;

  DeviceParamsT<real> make_host_view() const
  {
    DeviceParamsT<real> p{};
    p.num_ff_types = num_ff_types;
    p.num_gpumd_types = num_gpumd_types;
    for (int i = 0; i < MAX_GPUMD_TYPES; ++i)
      p.type_map[i] = type_map[i];
    for (int i = 0; i < MAX_GLOBAL_PARAMS; ++i)
      p.gp[i] = gp[i];
    p.ctrl = ctrl;
    p.sbp = sbp.data();
    p.tbp = tbp.data();
    p.thbp = thbp.data();
    p.fbp = fbp.data();
    p.hbp = hbp.data();
    p.lr_table = lr_table.empty() ? nullptr : lr_table.data();
    return p;
  }
};

template <typename real>
inline ForceFieldTyped<real> convert_force_field(const ForceFieldHost& src)
{
  ForceFieldTyped<real> dst;
  dst.num_ff_types = src.num_ff_types;
  dst.num_gpumd_types = src.num_gpumd_types;
  for (int i = 0; i < MAX_GPUMD_TYPES; ++i)
    dst.type_map[i] = src.type_map[i];
  for (int i = 0; i < MAX_GLOBAL_PARAMS; ++i)
    dst.gp[i] = static_cast<real>(src.gp[i]);

  dst.ctrl.nonb_low = static_cast<real>(src.ctrl.nonb_low);
  dst.ctrl.nonb_cut = static_cast<real>(src.ctrl.nonb_cut);
  dst.ctrl.bond_cut = static_cast<real>(src.ctrl.bond_cut);
  dst.ctrl.hbond_cut = static_cast<real>(src.ctrl.hbond_cut);
  dst.ctrl.bo_cut = static_cast<real>(src.ctrl.bo_cut);
  dst.ctrl.thb_cut = static_cast<real>(src.ctrl.thb_cut);
  dst.ctrl.thb_cutsq = static_cast<real>(src.ctrl.thb_cutsq);
  dst.ctrl.vdw_type = src.ctrl.vdw_type;
  dst.ctrl.lgflag = src.ctrl.lgflag;
  dst.ctrl.qeq_flag = src.ctrl.qeq_flag;
  dst.ctrl.qeq_freq = src.ctrl.qeq_freq;
  dst.ctrl.qeq_maxiter = src.ctrl.qeq_maxiter;
  dst.ctrl.qeq_check_freq = src.ctrl.qeq_check_freq;
  dst.ctrl.qeq_tol = static_cast<real>(src.ctrl.qeq_tol);
  dst.ctrl.max_nbrs = src.ctrl.max_nbrs;
  dst.ctrl.max_bonds = src.ctrl.max_bonds;
  dst.ctrl.max_hbonds = src.ctrl.max_hbonds;
  dst.ctrl.tab_size = src.ctrl.tab_size;
  dst.ctrl.tab_rmin = static_cast<real>(src.ctrl.tab_rmin);
  for (int i = 0; i < 8; ++i)
    dst.ctrl.tap[i] = static_cast<real>(src.ctrl.tap[i]);

  dst.sbp.resize(src.sbp.size());
  for (size_t i = 0; i < src.sbp.size(); ++i) {
    const auto& a = src.sbp[i];
    auto& b = dst.sbp[i];
    std::memcpy(b.name, a.name, 4);
    b.r_s = static_cast<real>(a.r_s);
    b.valency = static_cast<real>(a.valency);
    b.mass = static_cast<real>(a.mass);
    b.r_vdw = static_cast<real>(a.r_vdw);
    b.epsilon = static_cast<real>(a.epsilon);
    b.gamma = static_cast<real>(a.gamma);
    b.r_pi = static_cast<real>(a.r_pi);
    b.valency_e = static_cast<real>(a.valency_e);
    b.nlp_opt = static_cast<real>(a.nlp_opt);
    b.alpha = static_cast<real>(a.alpha);
    b.gamma_w = static_cast<real>(a.gamma_w);
    b.valency_boc = static_cast<real>(a.valency_boc);
    b.p_ovun5 = static_cast<real>(a.p_ovun5);
    b.chi = static_cast<real>(a.chi);
    b.eta = static_cast<real>(a.eta);
    b.p_hbond = a.p_hbond;
    b.r_pi_pi = static_cast<real>(a.r_pi_pi);
    b.p_lp2 = static_cast<real>(a.p_lp2);
    b.b_o_131 = static_cast<real>(a.b_o_131);
    b.b_o_132 = static_cast<real>(a.b_o_132);
    b.b_o_133 = static_cast<real>(a.b_o_133);
    b.bcut_acks2 = static_cast<real>(a.bcut_acks2);
    b.p_ovun2 = static_cast<real>(a.p_ovun2);
    b.p_val3 = static_cast<real>(a.p_val3);
    b.valency_val = static_cast<real>(a.valency_val);
    b.p_val5 = static_cast<real>(a.p_val5);
    b.rcore2 = static_cast<real>(a.rcore2);
    b.ecore2 = static_cast<real>(a.ecore2);
    b.acore2 = static_cast<real>(a.acore2);
    b.lgcij = static_cast<real>(a.lgcij);
    b.lgre = static_cast<real>(a.lgre);
  }

  dst.tbp.resize(src.tbp.size());
  for (size_t i = 0; i < src.tbp.size(); ++i) {
    const auto& a = src.tbp[i];
    auto& b = dst.tbp[i];
    b.De_s = static_cast<real>(a.De_s);
    b.De_p = static_cast<real>(a.De_p);
    b.De_pp = static_cast<real>(a.De_pp);
    b.p_be1 = static_cast<real>(a.p_be1);
    b.p_bo5 = static_cast<real>(a.p_bo5);
    b.v13cor = static_cast<real>(a.v13cor);
    b.p_bo6 = static_cast<real>(a.p_bo6);
    b.p_ovun1 = static_cast<real>(a.p_ovun1);
    b.p_be2 = static_cast<real>(a.p_be2);
    b.p_bo3 = static_cast<real>(a.p_bo3);
    b.p_bo4 = static_cast<real>(a.p_bo4);
    b.p_bo1 = static_cast<real>(a.p_bo1);
    b.p_bo2 = static_cast<real>(a.p_bo2);
    b.ovc = static_cast<real>(a.ovc);
    b.r_s = static_cast<real>(a.r_s);
    b.r_p = static_cast<real>(a.r_p);
    b.r_pp = static_cast<real>(a.r_pp);
    b.p_boc3 = static_cast<real>(a.p_boc3);
    b.p_boc4 = static_cast<real>(a.p_boc4);
    b.p_boc5 = static_cast<real>(a.p_boc5);
    b.D = static_cast<real>(a.D);
    b.alpha = static_cast<real>(a.alpha);
    b.r_vdW = static_cast<real>(a.r_vdW);
    b.gamma_w = static_cast<real>(a.gamma_w);
    b.gamma = static_cast<real>(a.gamma);
    b.rcore = static_cast<real>(a.rcore);
    b.ecore = static_cast<real>(a.ecore);
    b.acore = static_cast<real>(a.acore);
    b.lgcij = static_cast<real>(a.lgcij);
    b.lgre = static_cast<real>(a.lgre);
  }

  dst.thbp.resize(src.thbp.size());
  for (size_t i = 0; i < src.thbp.size(); ++i) {
    dst.thbp[i].cnt = src.thbp[i].cnt;
    for (int c = 0; c < MAX_3BODY_PARAM; ++c) {
      const auto& a = src.thbp[i].prm[c];
      auto& b = dst.thbp[i].prm[c];
      b.theta_00 = static_cast<real>(a.theta_00);
      b.p_val1 = static_cast<real>(a.p_val1);
      b.p_val2 = static_cast<real>(a.p_val2);
      b.p_coa1 = static_cast<real>(a.p_coa1);
      b.p_val7 = static_cast<real>(a.p_val7);
      b.p_pen1 = static_cast<real>(a.p_pen1);
      b.p_val4 = static_cast<real>(a.p_val4);
    }
  }

  dst.fbp.resize(src.fbp.size());
  for (size_t i = 0; i < src.fbp.size(); ++i) {
    dst.fbp[i].cnt = src.fbp[i].cnt;
    const auto& a = src.fbp[i].prm[0];
    auto& b = dst.fbp[i].prm[0];
    b.V1 = static_cast<real>(a.V1);
    b.V2 = static_cast<real>(a.V2);
    b.V3 = static_cast<real>(a.V3);
    b.p_tor1 = static_cast<real>(a.p_tor1);
    b.p_cot1 = static_cast<real>(a.p_cot1);
  }

  dst.hbp.resize(src.hbp.size());
  for (size_t i = 0; i < src.hbp.size(); ++i) {
    dst.hbp[i].r0_hb = static_cast<real>(src.hbp[i].r0_hb);
    dst.hbp[i].p_hb1 = static_cast<real>(src.hbp[i].p_hb1);
    dst.hbp[i].p_hb2 = static_cast<real>(src.hbp[i].p_hb2);
    dst.hbp[i].p_hb3 = static_cast<real>(src.hbp[i].p_hb3);
  }

  // Build 1D cubic Hermite lookup table for active GPUMD element pairs (computed in FP64)
  const int ntab = src.ctrl.tab_size;
  const int ngt = src.num_gpumd_types;
  const double rmin = src.ctrl.tab_rmin;
  const double rcut = src.ctrl.nonb_cut;
  if (ntab > 0 && ngt > 0 && rcut > rmin) {
    const double dr = (rcut - rmin) / static_cast<double>(ntab);
    dst.ctrl.tab_dr = static_cast<real>(dr);
    dst.ctrl.tab_inv_dr = static_cast<real>(1.0 / dr);
    const size_t stride = static_cast<size_t>(ntab + 1);
    dst.lr_table.resize(static_cast<size_t>(ngt * ngt) * stride);

    for (int gi = 0; gi < ngt; ++gi) {
      const int ti = src.type_map[gi];
      for (int gj = 0; gj < ngt; ++gj) {
        const int tj = src.type_map[gj];
        const TwoBodyParamsT<double>& twbp = src.tbp[ti * src.num_ff_types + tj];
        const size_t pair_base = static_cast<size_t>(gi * ngt + gj) * stride;
        for (int k = 0; k <= ntab; ++k) {
          const double r = (k == ntab) ? rcut : (rmin + static_cast<double>(k) * dr);
          double e_vdw = 0.0, dEvdw_dr = 0.0, e_coul_u = 0.0, dEcoul_u_dr = 0.0;
          eval_nonbonded_components<double>(
            r,
            twbp,
            src.gp[28],
            src.ctrl.vdw_type,
            src.ctrl.lgflag,
            src.ctrl.nonb_low,
            src.ctrl.nonb_cut,
            src.ctrl.tap,
            e_vdw,
            dEvdw_dr,
            e_coul_u,
            dEcoul_u_dr);
          LRTableEntryT<real>& entry = dst.lr_table[pair_base + static_cast<size_t>(k)];
          entry.e_vdw = static_cast<real>(e_vdw);
          entry.m_vdw = static_cast<real>(dEvdw_dr * dr);
          entry.e_coul = static_cast<real>(e_coul_u);
          entry.m_coul = static_cast<real>(dEcoul_u_dr * dr);
        }
      }
    }
  } else {
    dst.ctrl.tab_size = 0;
    dst.ctrl.tab_dr = real(0.0);
    dst.ctrl.tab_inv_dr = real(0.0);
    dst.lr_table.clear();
  }

  return dst;
}

bool parse_wrapper_and_ffield(
  FILE* fid,
  int num_types,
  const std::string& wrapper_dir,
  ForceFieldHost& ff,
  std::string& error_msg);

bool parse_ffield_file(const std::string& filename, ForceFieldHost& ff, std::string& error_msg);

} // namespace reaxff
