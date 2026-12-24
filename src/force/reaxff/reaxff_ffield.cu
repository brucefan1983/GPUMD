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

#include "reaxff_ffield.cuh"
#include "reaxff_math.cuh"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace reaxff
{

namespace
{

std::string to_upper(std::string s)
{
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string to_lower(std::string s)
{
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::vector<std::string> split_ws(const std::string& line)
{
  std::istringstream iss(line);
  std::vector<std::string> out;
  std::string tok;
  while (iss >> tok) {
    out.push_back(tok);
  }
  return out;
}

bool read_nonempty_line(std::istream& in, std::string& line, int& lineno)
{
  while (std::getline(in, line)) {
    ++lineno;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (!split_ws(line).empty()) {
      return true;
    }
  }
  return false;
}

bool parse_double(
  const std::string& tok, const std::string& file, int lineno, double& out, std::string& err)
{
  if (tok.empty()) {
    err = file + ":" + std::to_string(lineno) + ": empty floating-point token";
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(tok.c_str(), &end);
  if (errno == ERANGE || end != tok.c_str() + tok.size() || !std::isfinite(v)) {
    err = file + ":" + std::to_string(lineno) + ": invalid finite double '" + tok + "'";
    return false;
  }
  out = v;
  return true;
}

bool parse_int(
  const std::string& tok, const std::string& file, int lineno, int& out, std::string& err)
{
  if (tok.empty()) {
    err = file + ":" + std::to_string(lineno) + ": empty integer token";
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(tok.c_str(), &end, 10);
  if (
    errno == ERANGE || end != tok.c_str() + tok.size() || v < std::numeric_limits<int>::min() ||
    v > std::numeric_limits<int>::max()) {
    err = file + ":" + std::to_string(lineno) + ": invalid integer '" + tok + "'";
    return false;
  }
  out = static_cast<int>(v);
  return true;
}

bool check_cols(
  const std::vector<std::string>& toks,
  size_t need,
  const std::string& file,
  int lineno,
  std::string& err)
{
  if (toks.size() < need) {
    err = file + ":" + std::to_string(lineno) + ": expected at least " + std::to_string(need) +
          " columns, found " + std::to_string(toks.size());
    return false;
  }
  return true;
}

int idx2(int a, int b, int ntypes) { return a * ntypes + b; }

int idx3(int a, int b, int c, int ntypes) { return (a * ntypes + b) * ntypes + c; }

void set_torsion(
  ForceFieldHost& ff,
  std::vector<char>& tor_flag,
  const FourBodyParamT<double>& prm,
  int a,
  int b,
  int c,
  int d,
  int priority)
{
  const int ntypes = ff.num_ff_types;
  const size_t id = idx3(a, b, c, ntypes) * ntypes + d;
  if (tor_flag[id] <= priority) {
    tor_flag[id] = priority;
    ff.fbp[id].cnt = 1;
    ff.fbp[id].prm[0] = prm;
  }
}

} // namespace

bool parse_ffield_file(const std::string& filename, ForceFieldHost& ff, std::string& err)
{
  std::ifstream in(filename);
  if (!in.is_open()) {
    err = "Cannot open ReaxFF force field file: " + filename;
    return false;
  }

  std::string line;
  int lineno = 0;

  if (!std::getline(in, line)) {
    err = filename + ": empty file";
    return false;
  }
  ++lineno;

  if (!read_nonempty_line(in, line, lineno)) {
    err = filename + ": missing general parameter count";
    return false;
  }
  auto toks = split_ws(line);
  int n_global = 0;
  if (!parse_int(toks[0], filename, lineno, n_global, err))
    return false;
  if (n_global < 39 || n_global > MAX_GLOBAL_PARAMS) {
    err = filename + ":" + std::to_string(lineno) +
          ": unsupported n_global = " + std::to_string(n_global);
    return false;
  }
  ff.n_global = n_global;
  for (int i = 0; i < MAX_GLOBAL_PARAMS; ++i)
    ff.gp[i] = 0.0;

  for (int i = 0; i < n_global; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in general parameters";
      return false;
    }
    toks = split_ws(line);
    if (!parse_double(toks[0], filename, lineno, ff.gp[i], err))
      return false;
  }

  if (!read_nonempty_line(in, line, lineno)) {
    err = filename + ": missing atom type count";
    return false;
  }
  toks = split_ws(line);
  int ntypes = 0;
  if (!parse_int(toks[0], filename, lineno, ntypes, err))
    return false;
  constexpr int MAX_FF_TYPES = 64;
  if (ntypes <= 0 || ntypes > MAX_FF_TYPES) {
    err = filename + ":" + std::to_string(lineno) + ": invalid atom type count " +
          std::to_string(ntypes) + " (supported range: 1.." + std::to_string(MAX_FF_TYPES) + ")";
    return false;
  }
  ff.num_ff_types = ntypes;
  for (int c = 0; c < 3; ++c) {
    if (!std::getline(in, line)) {
      err = filename + ": unexpected EOF in atom header comments";
      return false;
    }
    ++lineno;
  }

  const size_t nt = static_cast<size_t>(ntypes);
  ff.sbp.assign(nt, SingleBodyParamsT<double>{});
  ff.tbp.assign(nt * nt, TwoBodyParamsT<double>{});
  ff.thbp.assign(nt * nt * nt, ThreeBodyHeaderT<double>{});
  ff.fbp.assign(nt * nt * nt * nt, FourBodyHeaderT<double>{});
  ff.hbp.assign(nt * nt * nt, HBondParamsT<double>{});
  for (auto& hb : ff.hbp)
    hb.r0_hb = -1.0;

  int detected_vdw_type = 0;
  bool vdw_type_mismatch = false;

  for (int i = 0; i < ntypes; ++i) {
    auto& s = ff.sbp[i];
    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in atom block line 1";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 9, filename, lineno, err))
      return false;
    std::string sym = to_upper(toks[0]);
    std::strncpy(s.name, sym.c_str(), 3);
    s.name[3] = '\0';
    if (
      !parse_double(toks[1], filename, lineno, s.r_s, err) ||
      !parse_double(toks[2], filename, lineno, s.valency, err) ||
      !parse_double(toks[3], filename, lineno, s.mass, err) ||
      !parse_double(toks[4], filename, lineno, s.r_vdw, err) ||
      !parse_double(toks[5], filename, lineno, s.epsilon, err) ||
      !parse_double(toks[6], filename, lineno, s.gamma, err) ||
      !parse_double(toks[7], filename, lineno, s.r_pi, err) ||
      !parse_double(toks[8], filename, lineno, s.valency_e, err)) {
      return false;
    }
    s.nlp_opt = 0.5 * (s.valency_e - s.valency);

    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in atom block line 2";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 8, filename, lineno, err))
      return false;
    double eta_half = 0.0, phb = 0.0;
    if (
      !parse_double(toks[0], filename, lineno, s.alpha, err) ||
      !parse_double(toks[1], filename, lineno, s.gamma_w, err) ||
      !parse_double(toks[2], filename, lineno, s.valency_boc, err) ||
      !parse_double(toks[3], filename, lineno, s.p_ovun5, err) ||
      !parse_double(toks[5], filename, lineno, s.chi, err) ||
      !parse_double(toks[6], filename, lineno, eta_half, err) ||
      !parse_double(toks[7], filename, lineno, phb, err)) {
      return false;
    }
    s.eta = 2.0 * eta_half;
    s.p_hbond = static_cast<int>(phb);

    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in atom block line 3";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 7, filename, lineno, err))
      return false;
    if (
      !parse_double(toks[0], filename, lineno, s.r_pi_pi, err) ||
      !parse_double(toks[1], filename, lineno, s.p_lp2, err) ||
      !parse_double(toks[3], filename, lineno, s.b_o_131, err) ||
      !parse_double(toks[4], filename, lineno, s.b_o_132, err) ||
      !parse_double(toks[5], filename, lineno, s.b_o_133, err) ||
      !parse_double(toks[6], filename, lineno, s.bcut_acks2, err)) {
      return false;
    }

    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in atom block line 4";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 8, filename, lineno, err))
      return false;
    if (
      !parse_double(toks[0], filename, lineno, s.p_ovun2, err) ||
      !parse_double(toks[1], filename, lineno, s.p_val3, err) ||
      !parse_double(toks[3], filename, lineno, s.valency_val, err) ||
      !parse_double(toks[4], filename, lineno, s.p_val5, err) ||
      !parse_double(toks[5], filename, lineno, s.rcore2, err) ||
      !parse_double(toks[6], filename, lineno, s.ecore2, err) ||
      !parse_double(toks[7], filename, lineno, s.acore2, err)) {
      return false;
    }

    if (ff.ctrl.lgflag) {
      if (!read_nonempty_line(in, line, lineno)) {
        err = filename + ": unexpected EOF in atom block line 5 (lgvdw)";
        return false;
      }
      toks = split_ws(line);
      if (!check_cols(toks, 2, filename, lineno, err))
        return false;
      if (
        !parse_double(toks[0], filename, lineno, s.lgcij, err) ||
        !parse_double(toks[1], filename, lineno, s.lgre, err)) {
        return false;
      }
    } else {
      s.lgcij = 0.0;
      s.lgre = 0.0;
    }

    int atom_vdw_type = 0;
    if (s.rcore2 > 0.01 && s.acore2 > 0.01) {
      atom_vdw_type = (s.gamma_w > 0.5) ? 3 : 2;
    } else if (s.gamma_w > 0.5) {
      atom_vdw_type = 1;
    }
    if (atom_vdw_type != 0) {
      if (detected_vdw_type == 0) {
        detected_vdw_type = atom_vdw_type;
      } else if (atom_vdw_type != detected_vdw_type) {
        vdw_type_mismatch = true;
      }
    }
  }
  ff.ctrl.vdw_type = (detected_vdw_type == 0) ? 1 : detected_vdw_type;
  if (vdw_type_mismatch) {
    std::fprintf(
      stderr,
      "Warning: ReaxFF force field %s has inconsistent per-element vdW shielding/inner-wall "
      "flags; using first detected vdw_type = %d.\n",
      filename.c_str(),
      ff.ctrl.vdw_type);
  }

  for (int i = 0; i < ntypes; ++i) {
    if (ff.sbp[i].mass < 21.0 && ff.sbp[i].valency_val != ff.sbp[i].valency_boc) {
      ff.sbp[i].valency_val = ff.sbp[i].valency_boc;
    }
  }

  if (!read_nonempty_line(in, line, lineno)) {
    err = filename + ": missing bond parameter count";
    return false;
  }
  toks = split_ws(line);
  int nbonds = 0;
  if (!parse_int(toks[0], filename, lineno, nbonds, err) || nbonds < 0) {
    if (err.empty())
      err = filename + ": invalid bond parameter count";
    return false;
  }
  if (!std::getline(in, line)) {
    err = filename + ": unexpected EOF in bond header comment";
    return false;
  }
  ++lineno;

  for (int i = 0; i < nbonds; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in bond block line 1";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 10, filename, lineno, err))
      return false;
    int j1 = 0, k1 = 0;
    if (
      !parse_int(toks[0], filename, lineno, j1, err) ||
      !parse_int(toks[1], filename, lineno, k1, err)) {
      return false;
    }
    const int j = j1 - 1;
    const int k = k1 - 1;
    if (j < 0 || k < 0 || j >= ntypes || k >= ntypes) {
      err = filename + ":" + std::to_string(lineno) + ": bond atom type index out of range (" +
            std::to_string(j1) + ", " + std::to_string(k1) + "; valid 1.." +
            std::to_string(ntypes) + ")";
      return false;
    }
    double bvals[8] = {0.0};
    for (int c = 0; c < 8; ++c) {
      if (!parse_double(toks[2 + c], filename, lineno, bvals[c], err))
        return false;
    }
    if (j < ntypes && k < ntypes) {
      auto& tjk = ff.tbp[idx2(j, k, ntypes)];
      auto& tkj = ff.tbp[idx2(k, j, ntypes)];
      tjk.De_s = tkj.De_s = bvals[0];
      tjk.De_p = tkj.De_p = bvals[1];
      tjk.De_pp = tkj.De_pp = bvals[2];
      tjk.p_be1 = tkj.p_be1 = bvals[3];
      tjk.p_bo5 = tkj.p_bo5 = bvals[4];
      tjk.v13cor = tkj.v13cor = bvals[5];
      tjk.p_bo6 = tkj.p_bo6 = bvals[6];
      tjk.p_ovun1 = tkj.p_ovun1 = bvals[7];
    }

    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in bond block line 2";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 7, filename, lineno, err))
      return false;
    double b2[7] = {0.0};
    for (int c = 0; c < 7; ++c) {
      if (!parse_double(toks[c], filename, lineno, b2[c], err))
        return false;
    }
    if (j < ntypes && k < ntypes) {
      auto& tjk = ff.tbp[idx2(j, k, ntypes)];
      auto& tkj = ff.tbp[idx2(k, j, ntypes)];
      tjk.p_be2 = tkj.p_be2 = b2[0];
      tjk.p_bo3 = tkj.p_bo3 = b2[1];
      tjk.p_bo4 = tkj.p_bo4 = b2[2];
      tjk.p_bo1 = tkj.p_bo1 = b2[4];
      tjk.p_bo2 = tkj.p_bo2 = b2[5];
      tjk.ovc = tkj.ovc = b2[6];
    }
  }

  for (int i = 0; i < ntypes; ++i) {
    for (int j = i; j < ntypes; ++j) {
      const auto& si = ff.sbp[i];
      const auto& sj = ff.sbp[j];
      auto& tij = ff.tbp[idx2(i, j, ntypes)];
      auto& tji = ff.tbp[idx2(j, i, ntypes)];

      tij.r_s = tji.r_s = (si.r_s > 0.0 && sj.r_s > 0.0) ? 0.5 * (si.r_s + sj.r_s) : 0.0;
      tij.r_p = tji.r_p = (si.r_pi > 0.0 && sj.r_pi > 0.0) ? 0.5 * (si.r_pi + sj.r_pi) : 0.0;
      tij.r_pp = tji.r_pp =
        (si.r_pi_pi > 0.0 && sj.r_pi_pi > 0.0) ? 0.5 * (si.r_pi_pi + sj.r_pi_pi) : 0.0;
      tij.p_boc3 = tji.p_boc3 = std::sqrt(si.b_o_132 * sj.b_o_132);
      tij.p_boc4 = tji.p_boc4 = std::sqrt(si.b_o_131 * sj.b_o_131);
      tij.p_boc5 = tji.p_boc5 = std::sqrt(si.b_o_133 * sj.b_o_133);
      tij.D = tji.D = std::sqrt(si.epsilon * sj.epsilon);
      tij.alpha = tji.alpha = std::sqrt(si.alpha * sj.alpha);
      tij.r_vdW = tji.r_vdW = 2.0 * std::sqrt(si.r_vdw * sj.r_vdw);
      tij.gamma_w = tji.gamma_w = std::sqrt(si.gamma_w * sj.gamma_w);
      tij.gamma = tji.gamma = std::pow(si.gamma * sj.gamma, -1.5);
      tij.rcore = tji.rcore = std::sqrt(si.rcore2 * sj.rcore2);
      tij.ecore = tji.ecore = std::sqrt(si.ecore2 * sj.ecore2);
      tij.acore = tji.acore = std::sqrt(si.acore2 * sj.acore2);
      tij.lgcij = tji.lgcij = std::sqrt(si.lgcij * sj.lgcij);
      tij.lgre = tji.lgre = 2.0 * ff.gp[35] * std::sqrt(si.lgre * sj.lgre);
    }
  }

  if (!read_nonempty_line(in, line, lineno)) {
    err = filename + ": missing off-diagonal parameter count";
    return false;
  }
  toks = split_ws(line);
  int noff = 0;
  if (!parse_int(toks[0], filename, lineno, noff, err) || noff < 0) {
    if (err.empty())
      err = filename + ": invalid off-diagonal parameter count";
    return false;
  }
  for (int i = 0; i < noff; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in off-diagonal block";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 8 + static_cast<size_t>(ff.ctrl.lgflag ? 1 : 0), filename, lineno, err)) {
      return false;
    }
    int j1 = 0, k1 = 0;
    if (
      !parse_int(toks[0], filename, lineno, j1, err) ||
      !parse_int(toks[1], filename, lineno, k1, err)) {
      return false;
    }
    const int j = j1 - 1;
    const int k = k1 - 1;
    if (j < 0 || k < 0 || j >= ntypes || k >= ntypes) {
      err = filename + ":" + std::to_string(lineno) +
            ": off-diagonal atom type index out of range (" + std::to_string(j1) + ", " +
            std::to_string(k1) + "; valid 1.." + std::to_string(ntypes) + ")";
      return false;
    }
    double ovals[7] = {0.0};
    const int n_ov = ff.ctrl.lgflag ? 7 : 6;
    for (int c = 0; c < n_ov; ++c) {
      if (!parse_double(toks[2 + c], filename, lineno, ovals[c], err))
        return false;
    }
    if (j >= 0 && k >= 0 && j < ntypes && k < ntypes) {
      auto& tjk = ff.tbp[idx2(j, k, ntypes)];
      auto& tkj = ff.tbp[idx2(k, j, ntypes)];
      if (ovals[0] > 0.0)
        tjk.D = tkj.D = ovals[0];
      if (ovals[1] > 0.0)
        tjk.r_vdW = tkj.r_vdW = 2.0 * ovals[1];
      if (ovals[2] > 0.0)
        tjk.alpha = tkj.alpha = ovals[2];
      if (ovals[3] > 0.0)
        tjk.r_s = tkj.r_s = ovals[3];
      if (ovals[4] > 0.0)
        tjk.r_p = tkj.r_p = ovals[4];
      if (ovals[5] > 0.0)
        tjk.r_pp = tkj.r_pp = ovals[5];
      if (ff.ctrl.lgflag && ovals[6] >= 0.0)
        tjk.lgcij = tkj.lgcij = ovals[6];
    }
  }

  if (!read_nonempty_line(in, line, lineno)) {
    err = filename + ": missing valence angle parameter count";
    return false;
  }
  toks = split_ws(line);
  int nangles = 0;
  if (!parse_int(toks[0], filename, lineno, nangles, err) || nangles < 0) {
    if (err.empty())
      err = filename + ": invalid valence angle parameter count";
    return false;
  }
  for (int i = 0; i < nangles; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in valence angle block";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 10, filename, lineno, err))
      return false;
    int j1 = 0, k1 = 0, l1 = 0;
    if (
      !parse_int(toks[0], filename, lineno, j1, err) ||
      !parse_int(toks[1], filename, lineno, k1, err) ||
      !parse_int(toks[2], filename, lineno, l1, err)) {
      return false;
    }
    const int j = j1 - 1, k = k1 - 1, l = l1 - 1;
    if (j < 0 || k < 0 || l < 0 || j >= ntypes || k >= ntypes || l >= ntypes) {
      err = filename + ":" + std::to_string(lineno) +
            ": valence angle atom type index out of range (" + std::to_string(j1) + ", " +
            std::to_string(k1) + ", " + std::to_string(l1) + "; valid 1.." +
            std::to_string(ntypes) + ")";
      return false;
    }
    ThreeBodyParamT<double> prm{};
    if (
      !parse_double(toks[3], filename, lineno, prm.theta_00, err) ||
      !parse_double(toks[4], filename, lineno, prm.p_val1, err) ||
      !parse_double(toks[5], filename, lineno, prm.p_val2, err) ||
      !parse_double(toks[6], filename, lineno, prm.p_coa1, err) ||
      !parse_double(toks[7], filename, lineno, prm.p_val7, err) ||
      !parse_double(toks[8], filename, lineno, prm.p_pen1, err) ||
      !parse_double(toks[9], filename, lineno, prm.p_val4, err)) {
      return false;
    }
    if (j >= 0 && k >= 0 && l >= 0 && j < ntypes && k < ntypes && l < ntypes) {
      auto& h1 = ff.thbp[idx3(j, k, l, ntypes)];
      if (h1.cnt >= MAX_3BODY_PARAM) {
        err = filename + ":" + std::to_string(lineno) +
              ": too many valence angle entries for triplet " + std::string(ff.sbp[j].name) + "-" +
              std::string(ff.sbp[k].name) + "-" + std::string(ff.sbp[l].name) + " (maximum " +
              std::to_string(MAX_3BODY_PARAM) + ")";
        return false;
      }
      if (j != l && ff.thbp[idx3(l, k, j, ntypes)].cnt >= MAX_3BODY_PARAM) {
        err = filename + ":" + std::to_string(lineno) +
              ": too many valence angle entries for triplet " + std::string(ff.sbp[l].name) + "-" +
              std::string(ff.sbp[k].name) + "-" + std::string(ff.sbp[j].name) + " (maximum " +
              std::to_string(MAX_3BODY_PARAM) + ")";
        return false;
      }
      h1.prm[h1.cnt++] = prm;
      if (j != l) {
        auto& h2 = ff.thbp[idx3(l, k, j, ntypes)];
        h2.prm[h2.cnt++] = prm;
      }
    }
  }

  std::vector<char> tor_flag(nt * nt * nt * nt, 0);
  if (!read_nonempty_line(in, line, lineno)) {
    err = filename + ": missing torsion parameter count";
    return false;
  }
  toks = split_ws(line);
  int ntors = 0;
  if (!parse_int(toks[0], filename, lineno, ntors, err) || ntors < 0) {
    if (err.empty())
      err = filename + ": invalid torsion parameter count";
    return false;
  }
  for (int i = 0; i < ntors; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      err = filename + ": unexpected EOF in torsion block";
      return false;
    }
    toks = split_ws(line);
    if (!check_cols(toks, 9, filename, lineno, err))
      return false;
    int j1 = 0, k1 = 0, l1 = 0, m1 = 0;
    if (
      !parse_int(toks[0], filename, lineno, j1, err) ||
      !parse_int(toks[1], filename, lineno, k1, err) ||
      !parse_int(toks[2], filename, lineno, l1, err) ||
      !parse_int(toks[3], filename, lineno, m1, err)) {
      return false;
    }
    const int j = j1 - 1, k = k1 - 1, l = l1 - 1, m = m1 - 1;
    if (
      j1 < 0 || j1 > ntypes || m1 < 0 || m1 > ntypes || k < 0 || k >= ntypes || l < 0 ||
      l >= ntypes) {
      err = filename + ":" + std::to_string(lineno) + ": torsion atom type index out of range (" +
            std::to_string(j1) + ", " + std::to_string(k1) + ", " + std::to_string(l1) + ", " +
            std::to_string(m1) + "; valid 1.." + std::to_string(ntypes) +
            ", or 0 wildcard for outer atoms)";
      return false;
    }
    FourBodyParamT<double> prm{};
    if (
      !parse_double(toks[4], filename, lineno, prm.V1, err) ||
      !parse_double(toks[5], filename, lineno, prm.V2, err) ||
      !parse_double(toks[6], filename, lineno, prm.V3, err) ||
      !parse_double(toks[7], filename, lineno, prm.p_tor1, err) ||
      !parse_double(toks[8], filename, lineno, prm.p_cot1, err)) {
      return false;
    }

    // Priority in tor_flag: 2 = exact (j,k,l,m), 1 = single-sided wildcard, 0 = unset/double
    // wildcard
    if (j >= 0 && m >= 0) {
      set_torsion(ff, tor_flag, prm, j, k, l, m, 2);
      set_torsion(ff, tor_flag, prm, m, l, k, j, 2);
    } else if (j < 0 && m >= 0) {
      for (int p = 0; p < ntypes; ++p) {
        set_torsion(ff, tor_flag, prm, p, k, l, m, 1);
        set_torsion(ff, tor_flag, prm, m, l, k, p, 1);
      }
    } else if (j >= 0 && m < 0) {
      for (int o = 0; o < ntypes; ++o) {
        set_torsion(ff, tor_flag, prm, j, k, l, o, 1);
        set_torsion(ff, tor_flag, prm, o, l, k, j, 1);
      }
    } else {
      for (int p = 0; p < ntypes; ++p) {
        for (int o = 0; o < ntypes; ++o) {
          set_torsion(ff, tor_flag, prm, p, k, l, o, 0);
          set_torsion(ff, tor_flag, prm, o, l, k, p, 0);
        }
      }
    }
  }

  if (read_nonempty_line(in, line, lineno)) {
    toks = split_ws(line);
    int nhb = 0;
    if (!parse_int(toks[0], filename, lineno, nhb, err) || nhb < 0) {
      if (err.empty())
        err = filename + ": invalid hydrogen bond parameter count";
      return false;
    }
    for (int i = 0; i < nhb; ++i) {
      if (!read_nonempty_line(in, line, lineno)) {
        err = filename + ": unexpected EOF in hydrogen bond block (expected " +
              std::to_string(nhb) + " entries, found " + std::to_string(i) + ")";
        return false;
      }
      toks = split_ws(line);
      if (!check_cols(toks, 7, filename, lineno, err))
        return false;
      int j1 = 0, k1 = 0, l1 = 0;
      if (
        !parse_int(toks[0], filename, lineno, j1, err) ||
        !parse_int(toks[1], filename, lineno, k1, err) ||
        !parse_int(toks[2], filename, lineno, l1, err)) {
        return false;
      }
      const int j = j1 - 1, k = k1 - 1, l = l1 - 1;
      if (j < 0 || k < 0 || l < 0 || j >= ntypes || k >= ntypes || l >= ntypes) {
        err = filename + ":" + std::to_string(lineno) +
              ": hydrogen bond atom type index out of range (" + std::to_string(j1) + ", " +
              std::to_string(k1) + ", " + std::to_string(l1) + "; valid 1.." +
              std::to_string(ntypes) + ")";
        return false;
      }
      double r0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
      if (
        !parse_double(toks[3], filename, lineno, r0, err) ||
        !parse_double(toks[4], filename, lineno, p1, err) ||
        !parse_double(toks[5], filename, lineno, p2, err) ||
        !parse_double(toks[6], filename, lineno, p3, err)) {
        return false;
      }
      if (j >= 0 && k >= 0 && l >= 0 && j < ntypes && k < ntypes && l < ntypes) {
        auto& hb = ff.hbp[idx3(j, k, l, ntypes)];
        hb.r0_hb = r0;
        hb.p_hb1 = p1;
        hb.p_hb2 = p2;
        hb.p_hb3 = p3;
      }
    }
  }

  ff.ctrl.bo_cut = 0.01 * ff.gp[29];
  ff.ctrl.nonb_low = ff.gp[11];
  ff.ctrl.nonb_cut = ff.gp[12];
  if (ff.ctrl.nonb_low < 0.0 || ff.ctrl.nonb_cut <= ff.ctrl.nonb_low) {
    err = filename + ": invalid taper cutoffs (require 0 <= nonb_low < nonb_cut)";
    return false;
  }
  return true;
}

bool parse_wrapper(
  FILE* fid, int num_types, const std::string& wrapper_dir, ForceFieldHost& ff, std::string& err)
{
  if (num_types <= 0 || num_types > MAX_GPUMD_TYPES) {
    err = "ReaxFF num_types must be in [1, " + std::to_string(MAX_GPUMD_TYPES) + "]";
    return false;
  }
  ff.num_gpumd_types = num_types;
  ff.gpumd_symbols.resize(num_types);

  for (int n = 0; n < num_types; ++n) {
    char sym[16];
    if (std::fscanf(fid, "%15s", sym) != 1) {
      err = "Failed to read element symbol in ReaxFF potential file";
      return false;
    }
    ff.gpumd_symbols[n] = to_upper(std::string(sym));
  }

  char buf[1024];
  ff.ffield_path.clear();
  ff.ctrl.nonb_cut = -1.0;
  ff.ctrl.nonb_low = -1.0;
  int wline = 1;
  const std::string wname = "reaxff wrapper";

  while (std::fgets(buf, sizeof(buf), fid) != nullptr) {
    ++wline;
    std::string line(buf);
    auto hash_pos = line.find('#');
    if (hash_pos != std::string::npos)
      line = line.substr(0, hash_pos);
    auto toks = split_ws(line);
    if (toks.empty())
      continue;

    if (toks.size() != 2) {
      err =
        wname + ":" + std::to_string(wline) + ": expected 'keyword value', got '" + toks[0] + "'";
      return false;
    }

    const std::string key = to_lower(toks[0]);
    const std::string& val = toks[1];
    int ival = 0;
    double dval = 0.0;

    if (key == "ffield") {
      ff.ffield_path = val;
    } else if (key == "precision") {
      const std::string lv = to_lower(val);
      if (lv == "single" || lv == "float" || lv == "fp32") {
        ff.use_double = false;
      } else if (lv == "double" || lv == "fp64") {
        ff.use_double = true;
      } else {
        err = "Invalid ReaxFF precision '" + val + "' (use 'single' or 'double')";
        return false;
      }
    } else if (key == "qeq") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival != 0 && ival != 1) {
        err = "ReaxFF 'qeq' must be 0 or 1";
        return false;
      }
      ff.ctrl.qeq_flag = ival;
    } else if (key == "qeq_tol") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval <= 0.0) {
        err = "ReaxFF 'qeq_tol' must be > 0";
        return false;
      }
      ff.ctrl.qeq_tol = dval;
    } else if (key == "qeq_maxiter") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival <= 0) {
        err = "ReaxFF 'qeq_maxiter' must be > 0";
        return false;
      }
      ff.ctrl.qeq_maxiter = ival;

    } else if (key == "qeq_check_freq") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival <= 0) {
        err = "ReaxFF 'qeq_check_freq' must be >= 1";
        return false;
      }
      ff.ctrl.qeq_check_freq = ival;
    } else if (key == "lgvdw") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival != 0 && ival != 1) {
        err = "ReaxFF 'lgvdw' must be 0 or 1";
        return false;
      }
      ff.ctrl.lgflag = ival;
    } else if (key == "bond_cut") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval <= 0.0) {
        err = "ReaxFF 'bond_cut' must be > 0";
        return false;
      }
      ff.ctrl.bond_cut = dval;
    } else if (key == "hbond_cut") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval < 0.0) {
        err = "ReaxFF 'hbond_cut' must be >= 0";
        return false;
      }
      ff.ctrl.hbond_cut = dval;
    } else if (key == "thb_cut") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval < 0.0) {
        err = "ReaxFF 'thb_cut' must be >= 0";
        return false;
      }
      ff.ctrl.thb_cut = dval;
    } else if (key == "thb_cutsq") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval < 0.0) {
        err = "ReaxFF 'thb_cutsq' must be >= 0";
        return false;
      }
      ff.ctrl.thb_cutsq = dval;
    } else if (key == "nonb_cut") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval <= 0.0) {
        err = "ReaxFF 'nonb_cut' must be > 0";
        return false;
      }
      ff.ctrl.nonb_cut = dval;
    } else if (key == "nonb_low") {
      if (!parse_double(val, wname, wline, dval, err))
        return false;
      if (dval < 0.0) {
        err = "ReaxFF 'nonb_low' must be >= 0";
        return false;
      }
      ff.ctrl.nonb_low = dval;
    } else if (key == "max_nbrs") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival <= 0) {
        err = "ReaxFF 'max_nbrs' must be > 0";
        return false;
      }
      ff.ctrl.max_nbrs = ival;
    } else if (key == "max_bonds") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival <= 0) {
        err = "ReaxFF 'max_bonds' must be > 0";
        return false;
      }
      ff.ctrl.max_bonds = ival;
    } else if (key == "max_hbonds") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival <= 0) {
        err = "ReaxFF 'max_hbonds' must be > 0";
        return false;
      }
      ff.ctrl.max_hbonds = ival;
    } else if (key == "tabulate") {
      if (!parse_int(val, wname, wline, ival, err))
        return false;
      if (ival < 0) {
        err = "ReaxFF 'tabulate' must be >= 0";
        return false;
      }
      ff.ctrl.tab_size = ival;
    } else {
      err = "Unknown keyword in ReaxFF wrapper file: " + toks[0];
      return false;
    }
  }

  if (ff.ffield_path.empty()) {
    err = "ReaxFF wrapper file must specify 'ffield <path_to_ffield.reax>'";
    return false;
  }

  if (!wrapper_dir.empty() && ff.ffield_path[0] != '/') {
    std::ifstream probe(ff.ffield_path);
    if (!probe.is_open())
      ff.ffield_path = wrapper_dir + "/" + ff.ffield_path;
  }
  return true;
}

bool parse_wrapper_and_ffield(
  FILE* fid, int num_types, const std::string& wrapper_dir, ForceFieldHost& ff, std::string& err)
{
  if (!parse_wrapper(fid, num_types, wrapper_dir, ff, err))
    return false;
  const double custom_nonb_low = ff.ctrl.nonb_low;
  const double custom_nonb_cut = ff.ctrl.nonb_cut;
  const auto& resolved_path = ff.ffield_path;
  if (!parse_ffield_file(resolved_path, ff, err))
    return false;
  if (custom_nonb_low >= 0.0)
    ff.ctrl.nonb_low = custom_nonb_low;
  if (custom_nonb_cut > 0.0)
    ff.ctrl.nonb_cut = custom_nonb_cut;
  if (ff.ctrl.nonb_low < 0.0 || ff.ctrl.nonb_cut <= ff.ctrl.nonb_low) {
    err = "Invalid ReaxFF nonbonded taper cutoffs: require 0 <= nonb_low < nonb_cut";
    return false;
  }

  for (int n = 0; n < num_types; ++n) {
    int found = -1;
    for (int j = 0; j < ff.num_ff_types; ++j) {
      if (ff.gpumd_symbols[n] == std::string(ff.sbp[j].name)) {
        found = j;
        break;
      }
    }
    if (found < 0) {
      err = "Element '" + ff.gpumd_symbols[n] + "' not found in force field file " + resolved_path;
      return false;
    }
    ff.type_map[n] = found;
  }

  // Validate vdW denominators only for active GPUMD element pairs (leaves unused placeholders
  // untouched)
  const int vdw_type = ff.ctrl.vdw_type;
  if ((vdw_type == 1 || vdw_type == 3) && (!std::isfinite(ff.gp[28]) || ff.gp[28] <= 0.0)) {
    err = resolved_path + ": invalid general parameter gp[28] (p_vdW1) for shielded vdW";
    return false;
  }
  for (int gi = 0; gi < num_types; ++gi) {
    const int ti = ff.type_map[gi];
    for (int gj = gi; gj < num_types; ++gj) {
      const int tj = ff.type_map[gj];
      const auto& twbp = ff.tbp[ti * ff.num_ff_types + tj];
      const std::string pair_name = ff.gpumd_symbols[gi] + "-" + ff.gpumd_symbols[gj];
      if (!std::isfinite(twbp.r_vdW) || twbp.r_vdW <= 0.0) {
        err = resolved_path + ": invalid r_vdW <= 0 for active pair " + pair_name;
        return false;
      }
      if (
        (vdw_type == 1 || vdw_type == 3) && (!std::isfinite(twbp.gamma_w) || twbp.gamma_w <= 0.0)) {
        err = resolved_path + ": invalid gamma_w <= 0 for active pair " + pair_name +
              " under vdw_type " + std::to_string(vdw_type);
        return false;
      }
      if ((vdw_type == 2 || vdw_type == 3) && (!std::isfinite(twbp.rcore) || twbp.rcore <= 0.0)) {
        err = resolved_path + ": invalid rcore <= 0 for active pair " + pair_name +
              " under vdw_type " + std::to_string(vdw_type);
        return false;
      }
    }
  }
  return true;
}

} // namespace reaxff
