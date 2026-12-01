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

#include "reaxff_ffield.cuh"
#include "reaxff_math.cuh"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace reaxff
{

namespace
{

std::string to_upper(std::string s)
{
  for (char& c : s)
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

std::string to_lower(std::string s)
{
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::vector<std::string> split_ws(const std::string& line)
{
  std::istringstream iss(line);
  std::vector<std::string> out;
  std::string tok;
  while (iss >> tok)
    out.push_back(tok);
  return out;
}

bool read_nonempty_line(std::istream& in, std::string& line, int& lineno)
{
  while (std::getline(in, line)) {
    ++lineno;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (!split_ws(line).empty())
      return true;
  }
  return false;
}

double parse_double(const std::string& tok, const std::string& file, int lineno)
{
  try {
    return std::stod(tok);
  } catch (...) {
    throw std::runtime_error(
      file + ":" + std::to_string(lineno) + ": invalid double '" + tok + "'");
  }
}

int parse_int(const std::string& tok, const std::string& file, int lineno)
{
  try {
    return std::stoi(tok);
  } catch (...) {
    throw std::runtime_error(file + ":" + std::to_string(lineno) + ": invalid int '" + tok + "'");
  }
}

void check_cols(
  const std::vector<std::string>& toks, size_t need, const std::string& file, int lineno)
{
  if (toks.size() < need) {
    throw std::runtime_error(
      file + ":" + std::to_string(lineno) + ": expected at least " + std::to_string(need) +
      " columns, found " + std::to_string(toks.size()));
  }
}

} // namespace

void parse_ffield_file(const std::string& filename, ForceFieldHost& ff)
{
  std::ifstream in(filename);
  if (!in.is_open()) {
    throw std::runtime_error("Cannot open ReaxFF force field file: " + filename);
  }

  std::string line;
  int lineno = 0;

  if (!std::getline(in, line))
    throw std::runtime_error(filename + ": empty file");
  ++lineno;

  if (!read_nonempty_line(in, line, lineno)) {
    throw std::runtime_error(filename + ": missing general parameter count");
  }
  auto toks = split_ws(line);
  int n_global = parse_int(toks[0], filename, lineno);
  if (n_global < 39 || n_global > MAX_GLOBAL_PARAMS) {
    throw std::runtime_error(
      filename + ":" + std::to_string(lineno) +
      ": unsupported n_global = " + std::to_string(n_global));
  }
  ff.n_global = n_global;
  for (int i = 0; i < MAX_GLOBAL_PARAMS; ++i)
    ff.gp[i] = 0.0;

  for (int i = 0; i < n_global; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in general parameters");
    }
    toks = split_ws(line);
    ff.gp[i] = parse_double(toks[0], filename, lineno);
  }

  if (!read_nonempty_line(in, line, lineno)) {
    throw std::runtime_error(filename + ": missing atom type count");
  }
  toks = split_ws(line);
  const int ntypes = parse_int(toks[0], filename, lineno);
  if (ntypes <= 0)
    throw std::runtime_error(filename + ": invalid atom type count");
  ff.num_ff_types = ntypes;
  for (int c = 0; c < 3; ++c) {
    if (!std::getline(in, line)) {
      throw std::runtime_error(filename + ": unexpected EOF in atom header comments");
    }
    ++lineno;
  }

  ff.sbp.assign(ntypes, SingleBodyParamsT<double>{});
  ff.tbp.assign(ntypes * ntypes, TwoBodyParamsT<double>{});
  ff.thbp.assign(ntypes * ntypes * ntypes, ThreeBodyHeaderT<double>{});
  ff.fbp.assign(ntypes * ntypes * ntypes * ntypes, FourBodyHeaderT<double>{});
  ff.hbp.assign(ntypes * ntypes * ntypes, HBondParamsT<double>{});
  for (auto& hb : ff.hbp)
    hb.r0_hb = -1.0;

  auto idx2 = [ntypes](int a, int b) { return a * ntypes + b; };
  auto idx3 = [ntypes](int a, int b, int c) { return (a * ntypes + b) * ntypes + c; };
  auto idx4 = [ntypes](int a, int b, int c, int d) {
    return ((a * ntypes + b) * ntypes + c) * ntypes + d;
  };

  int detected_vdw_type = 0;

  for (int i = 0; i < ntypes; ++i) {
    auto& s = ff.sbp[i];
    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in atom block line 1");
    }
    toks = split_ws(line);
    check_cols(toks, 9, filename, lineno);
    std::string sym = to_upper(toks[0]);
    std::strncpy(s.name, sym.c_str(), 3);
    s.name[3] = '\0';
    s.r_s = parse_double(toks[1], filename, lineno);
    s.valency = parse_double(toks[2], filename, lineno);
    s.mass = parse_double(toks[3], filename, lineno);
    s.r_vdw = parse_double(toks[4], filename, lineno);
    s.epsilon = parse_double(toks[5], filename, lineno);
    s.gamma = parse_double(toks[6], filename, lineno);
    s.r_pi = parse_double(toks[7], filename, lineno);
    s.valency_e = parse_double(toks[8], filename, lineno);
    s.nlp_opt = 0.5 * (s.valency_e - s.valency);

    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in atom block line 2");
    }
    toks = split_ws(line);
    check_cols(toks, 8, filename, lineno);
    s.alpha = parse_double(toks[0], filename, lineno);
    s.gamma_w = parse_double(toks[1], filename, lineno);
    s.valency_boc = parse_double(toks[2], filename, lineno);
    s.p_ovun5 = parse_double(toks[3], filename, lineno);
    s.chi = parse_double(toks[5], filename, lineno);
    s.eta = 2.0 * parse_double(toks[6], filename, lineno);
    s.p_hbond = static_cast<int>(parse_double(toks[7], filename, lineno));

    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in atom block line 3");
    }
    toks = split_ws(line);
    check_cols(toks, 7, filename, lineno);
    s.r_pi_pi = parse_double(toks[0], filename, lineno);
    s.p_lp2 = parse_double(toks[1], filename, lineno);
    s.b_o_131 = parse_double(toks[3], filename, lineno);
    s.b_o_132 = parse_double(toks[4], filename, lineno);
    s.b_o_133 = parse_double(toks[5], filename, lineno);
    s.bcut_acks2 = parse_double(toks[6], filename, lineno);

    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in atom block line 4");
    }
    toks = split_ws(line);
    check_cols(toks, 8, filename, lineno);
    s.p_ovun2 = parse_double(toks[0], filename, lineno);
    s.p_val3 = parse_double(toks[1], filename, lineno);
    s.valency_val = parse_double(toks[3], filename, lineno);
    s.p_val5 = parse_double(toks[4], filename, lineno);
    s.rcore2 = parse_double(toks[5], filename, lineno);
    s.ecore2 = parse_double(toks[6], filename, lineno);
    s.acore2 = parse_double(toks[7], filename, lineno);

    if (ff.ctrl.lgflag) {
      if (!read_nonempty_line(in, line, lineno)) {
        throw std::runtime_error(filename + ": unexpected EOF in atom block line 5 (lgvdw)");
      }
      toks = split_ws(line);
      check_cols(toks, 2, filename, lineno);
      s.lgcij = parse_double(toks[0], filename, lineno);
      s.lgre = parse_double(toks[1], filename, lineno);
    } else {
      s.lgcij = 0.0;
      s.lgre = 0.0;
    }

    if (s.rcore2 > 0.01 && s.acore2 > 0.01) {
      if (s.gamma_w > 0.5) {
        if (detected_vdw_type == 0)
          detected_vdw_type = 3;
      } else {
        if (detected_vdw_type == 0)
          detected_vdw_type = 2;
      }
    } else if (s.gamma_w > 0.5) {
      if (detected_vdw_type == 0)
        detected_vdw_type = 1;
    }
  }
  ff.ctrl.vdw_type = (detected_vdw_type == 0) ? 1 : detected_vdw_type;

  for (int i = 0; i < ntypes; ++i) {
    if (ff.sbp[i].mass < 21.0 && ff.sbp[i].valency_val != ff.sbp[i].valency_boc) {
      ff.sbp[i].valency_val = ff.sbp[i].valency_boc;
    }
  }

  if (!read_nonempty_line(in, line, lineno)) {
    throw std::runtime_error(filename + ": missing bond parameter count");
  }
  toks = split_ws(line);
  const int nbonds = parse_int(toks[0], filename, lineno);
  if (!std::getline(in, line)) {
    throw std::runtime_error(filename + ": unexpected EOF in bond header comment");
  }
  ++lineno;

  for (int i = 0; i < nbonds; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in bond block line 1");
    }
    toks = split_ws(line);
    check_cols(toks, 10, filename, lineno);
    const int j = parse_int(toks[0], filename, lineno) - 1;
    const int k = parse_int(toks[1], filename, lineno) - 1;
    if (j < 0 || k < 0) {
      throw std::runtime_error(
        filename + ":" + std::to_string(lineno) + ": invalid bond atom index");
    }
    if (j < ntypes && k < ntypes) {
      auto& tjk = ff.tbp[idx2(j, k)];
      auto& tkj = ff.tbp[idx2(k, j)];
      tjk.De_s = tkj.De_s = parse_double(toks[2], filename, lineno);
      tjk.De_p = tkj.De_p = parse_double(toks[3], filename, lineno);
      tjk.De_pp = tkj.De_pp = parse_double(toks[4], filename, lineno);
      tjk.p_be1 = tkj.p_be1 = parse_double(toks[5], filename, lineno);
      tjk.p_bo5 = tkj.p_bo5 = parse_double(toks[6], filename, lineno);
      tjk.v13cor = tkj.v13cor = parse_double(toks[7], filename, lineno);
      tjk.p_bo6 = tkj.p_bo6 = parse_double(toks[8], filename, lineno);
      tjk.p_ovun1 = tkj.p_ovun1 = parse_double(toks[9], filename, lineno);
    }

    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in bond block line 2");
    }
    toks = split_ws(line);
    check_cols(toks, 7, filename, lineno);
    if (j < ntypes && k < ntypes) {
      auto& tjk = ff.tbp[idx2(j, k)];
      auto& tkj = ff.tbp[idx2(k, j)];
      tjk.p_be2 = tkj.p_be2 = parse_double(toks[0], filename, lineno);
      tjk.p_bo3 = tkj.p_bo3 = parse_double(toks[1], filename, lineno);
      tjk.p_bo4 = tkj.p_bo4 = parse_double(toks[2], filename, lineno);
      tjk.p_bo1 = tkj.p_bo1 = parse_double(toks[4], filename, lineno);
      tjk.p_bo2 = tkj.p_bo2 = parse_double(toks[5], filename, lineno);
      tjk.ovc = tkj.ovc = (toks.size() >= 7) ? parse_double(toks[6], filename, lineno) : 0.0;
    }
  }

  for (int i = 0; i < ntypes; ++i) {
    for (int j = i; j < ntypes; ++j) {
      const auto& si = ff.sbp[i];
      const auto& sj = ff.sbp[j];
      auto& tij = ff.tbp[idx2(i, j)];
      auto& tji = ff.tbp[idx2(j, i)];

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
    throw std::runtime_error(filename + ": missing off-diagonal parameter count");
  }
  toks = split_ws(line);
  const int noff = parse_int(toks[0], filename, lineno);
  for (int i = 0; i < noff; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in off-diagonal block");
    }
    toks = split_ws(line);
    check_cols(toks, 8 + static_cast<size_t>(ff.ctrl.lgflag ? 1 : 0), filename, lineno);
    const int j = parse_int(toks[0], filename, lineno) - 1;
    const int k = parse_int(toks[1], filename, lineno) - 1;
    if (j >= 0 && k >= 0 && j < ntypes && k < ntypes) {
      auto& tjk = ff.tbp[idx2(j, k)];
      auto& tkj = ff.tbp[idx2(k, j)];
      double val = parse_double(toks[2], filename, lineno);
      if (val > 0.0)
        tjk.D = tkj.D = val;
      val = parse_double(toks[3], filename, lineno);
      if (val > 0.0)
        tjk.r_vdW = tkj.r_vdW = 2.0 * val;
      val = parse_double(toks[4], filename, lineno);
      if (val > 0.0)
        tjk.alpha = tkj.alpha = val;
      val = parse_double(toks[5], filename, lineno);
      if (val > 0.0)
        tjk.r_s = tkj.r_s = val;
      val = parse_double(toks[6], filename, lineno);
      if (val > 0.0)
        tjk.r_p = tkj.r_p = val;
      val = parse_double(toks[7], filename, lineno);
      if (val > 0.0)
        tjk.r_pp = tkj.r_pp = val;
      if (ff.ctrl.lgflag) {
        val = parse_double(toks[8], filename, lineno);
        if (val >= 0.0)
          tjk.lgcij = tkj.lgcij = val;
      }
    }
  }

  if (!read_nonempty_line(in, line, lineno)) {
    throw std::runtime_error(filename + ": missing valence angle parameter count");
  }
  toks = split_ws(line);
  const int nangles = parse_int(toks[0], filename, lineno);
  for (int i = 0; i < nangles; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in valence angle block");
    }
    toks = split_ws(line);
    check_cols(toks, 10, filename, lineno);
    const int j = parse_int(toks[0], filename, lineno) - 1;
    const int k = parse_int(toks[1], filename, lineno) - 1;
    const int l = parse_int(toks[2], filename, lineno) - 1;
    if (j >= 0 && k >= 0 && l >= 0 && j < ntypes && k < ntypes && l < ntypes) {
      auto& h1 = ff.thbp[idx3(j, k, l)];
      if (h1.cnt < MAX_3BODY_PARAM) {
        ThreeBodyParamT<double> prm{};
        prm.theta_00 = parse_double(toks[3], filename, lineno);
        prm.p_val1 = parse_double(toks[4], filename, lineno);
        prm.p_val2 = parse_double(toks[5], filename, lineno);
        prm.p_coa1 = parse_double(toks[6], filename, lineno);
        prm.p_val7 = parse_double(toks[7], filename, lineno);
        prm.p_pen1 = parse_double(toks[8], filename, lineno);
        prm.p_val4 = parse_double(toks[9], filename, lineno);
        h1.prm[h1.cnt++] = prm;
        if (j != l) {
          auto& h2 = ff.thbp[idx3(l, k, j)];
          if (h2.cnt < MAX_3BODY_PARAM)
            h2.prm[h2.cnt++] = prm;
        }
      }
    }
  }

  std::vector<char> tor_flag(ntypes * ntypes * ntypes * ntypes, 0);
  if (!read_nonempty_line(in, line, lineno)) {
    throw std::runtime_error(filename + ": missing torsion parameter count");
  }
  toks = split_ws(line);
  const int ntors = parse_int(toks[0], filename, lineno);
  for (int i = 0; i < ntors; ++i) {
    if (!read_nonempty_line(in, line, lineno)) {
      throw std::runtime_error(filename + ": unexpected EOF in torsion block");
    }
    toks = split_ws(line);
    check_cols(toks, 9, filename, lineno);
    const int j = parse_int(toks[0], filename, lineno) - 1;
    const int k = parse_int(toks[1], filename, lineno) - 1;
    const int l = parse_int(toks[2], filename, lineno) - 1;
    const int m = parse_int(toks[3], filename, lineno) - 1;
    FourBodyParamT<double> prm{};
    prm.V1 = parse_double(toks[4], filename, lineno);
    prm.V2 = parse_double(toks[5], filename, lineno);
    prm.V3 = parse_double(toks[6], filename, lineno);
    prm.p_tor1 = parse_double(toks[7], filename, lineno);
    prm.p_cot1 = parse_double(toks[8], filename, lineno);

    if (j >= 0 && m >= 0) {
      if (j < ntypes && k >= 0 && k < ntypes && l >= 0 && l < ntypes && m < ntypes) {
        tor_flag[idx4(j, k, l, m)] = 1;
        tor_flag[idx4(m, l, k, j)] = 1;
        ff.fbp[idx4(j, k, l, m)].cnt = 1;
        ff.fbp[idx4(j, k, l, m)].prm[0] = prm;
        ff.fbp[idx4(m, l, k, j)].cnt = 1;
        ff.fbp[idx4(m, l, k, j)].prm[0] = prm;
      }
    } else if (k >= 0 && k < ntypes && l >= 0 && l < ntypes) {
      for (int p = 0; p < ntypes; ++p) {
        for (int o = 0; o < ntypes; ++o) {
          if (tor_flag[idx4(p, k, l, o)] == 0) {
            ff.fbp[idx4(p, k, l, o)].cnt = 1;
            ff.fbp[idx4(p, k, l, o)].prm[0] = prm;
          }
          if (tor_flag[idx4(o, l, k, p)] == 0) {
            ff.fbp[idx4(o, l, k, p)].cnt = 1;
            ff.fbp[idx4(o, l, k, p)].prm[0] = prm;
          }
        }
      }
    }
  }

  if (read_nonempty_line(in, line, lineno)) {
    toks = split_ws(line);
    const int nhb = parse_int(toks[0], filename, lineno);
    for (int i = 0; i < nhb; ++i) {
      if (!read_nonempty_line(in, line, lineno))
        break;
      toks = split_ws(line);
      check_cols(toks, 7, filename, lineno);
      const int j = parse_int(toks[0], filename, lineno) - 1;
      const int k = parse_int(toks[1], filename, lineno) - 1;
      const int l = parse_int(toks[2], filename, lineno) - 1;
      if (j >= 0 && k >= 0 && l >= 0 && j < ntypes && k < ntypes && l < ntypes) {
        auto& hb = ff.hbp[idx3(j, k, l)];
        hb.r0_hb = parse_double(toks[3], filename, lineno);
        hb.p_hb1 = parse_double(toks[4], filename, lineno);
        hb.p_hb2 = parse_double(toks[5], filename, lineno);
        hb.p_hb3 = parse_double(toks[6], filename, lineno);
      }
    }
  }

  ff.ctrl.bo_cut = 0.01 * ff.gp[29];
  ff.ctrl.nonb_low = ff.gp[11];
  ff.ctrl.nonb_cut = ff.gp[12];
  init_taper_coeffs<double>(ff.ctrl.nonb_low, ff.ctrl.nonb_cut, ff.ctrl.tap);
}

void parse_wrapper_and_ffield(
  FILE* fid, int num_types, const std::string& wrapper_dir, ForceFieldHost& ff)
{
  if (num_types <= 0 || num_types > MAX_GPUMD_TYPES) {
    throw std::runtime_error(
      "ReaxFF num_types must be in [1, " + std::to_string(MAX_GPUMD_TYPES) + "]");
  }
  ff.num_gpumd_types = num_types;
  ff.gpumd_symbols.resize(num_types);

  for (int n = 0; n < num_types; ++n) {
    char sym[16];
    if (std::fscanf(fid, "%15s", sym) != 1) {
      throw std::runtime_error("Failed to read element symbol in ReaxFF potential file");
    }
    ff.gpumd_symbols[n] = to_upper(std::string(sym));
  }

  char buf[1024];
  bool has_ffield = false;
  bool override_nonb_cut = false;
  bool override_nonb_low = false;
  double custom_nonb_cut = 10.0;
  double custom_nonb_low = 0.0;

  while (std::fgets(buf, sizeof(buf), fid) != nullptr) {
    std::string line(buf);
    auto hash_pos = line.find('#');
    if (hash_pos != std::string::npos)
      line = line.substr(0, hash_pos);
    auto toks = split_ws(line);
    if (toks.empty())
      continue;

    const std::string key = to_lower(toks[0]);
    if (key == "ffield" && toks.size() >= 2) {
      ff.ffield_path = toks[1];
      has_ffield = true;
    } else if (key == "precision" && toks.size() >= 2) {
      const std::string val = to_lower(toks[1]);
      if (val == "single" || val == "float" || val == "fp32") {
        ff.use_double = false;
      } else if (val == "double" || val == "fp64") {
        ff.use_double = true;
      } else {
        throw std::runtime_error(
          "Invalid ReaxFF precision '" + toks[1] + "' (use 'single' or 'double')");
      }
    } else if (key == "qeq" && toks.size() >= 2) {
      ff.ctrl.qeq_flag = std::stoi(toks[1]);
    } else if (key == "qeq_tol" && toks.size() >= 2) {
      ff.ctrl.qeq_tol = std::stod(toks[1]);
    } else if (key == "qeq_maxiter" && toks.size() >= 2) {
      ff.ctrl.qeq_maxiter = std::stoi(toks[1]);
    } else if (key == "qeq_freq" && toks.size() >= 2) {
      ff.ctrl.qeq_freq = std::max(1, std::stoi(toks[1]));
    } else if (key == "qeq_check_freq" && toks.size() >= 2) {
      ff.ctrl.qeq_check_freq = std::max(1, std::stoi(toks[1]));
    } else if (key == "lgvdw" && toks.size() >= 2) {
      ff.ctrl.lgflag = std::stoi(toks[1]);
    } else if (key == "bond_cut" && toks.size() >= 2) {
      ff.ctrl.bond_cut = std::stod(toks[1]);
    } else if (key == "hbond_cut" && toks.size() >= 2) {
      ff.ctrl.hbond_cut = std::stod(toks[1]);
    } else if (key == "thb_cut" && toks.size() >= 2) {
      ff.ctrl.thb_cut = std::stod(toks[1]);
    } else if (key == "thb_cutsq" && toks.size() >= 2) {
      ff.ctrl.thb_cutsq = std::stod(toks[1]);
    } else if (key == "nonb_cut" && toks.size() >= 2) {
      custom_nonb_cut = std::stod(toks[1]);
      override_nonb_cut = true;
    } else if (key == "nonb_low" && toks.size() >= 2) {
      custom_nonb_low = std::stod(toks[1]);
      override_nonb_low = true;
    } else if (key == "max_nbrs" && toks.size() >= 2) {
      ff.ctrl.max_nbrs = std::stoi(toks[1]);
    } else if (key == "max_bonds" && toks.size() >= 2) {
      ff.ctrl.max_bonds = std::stoi(toks[1]);
    } else if (key == "max_hbonds" && toks.size() >= 2) {
      ff.ctrl.max_hbonds = std::stoi(toks[1]);
    } else if (key == "tabulate" && toks.size() >= 2) {
      ff.ctrl.tab_size = std::max(0, std::stoi(toks[1]));
    } else {
      throw std::runtime_error("Unknown or incomplete keyword in ReaxFF wrapper file: " + toks[0]);
    }
  }

  if (!has_ffield) {
    throw std::runtime_error("ReaxFF wrapper file must specify 'ffield <path_to_ffield.reax>'");
  }

  std::string resolved_path = ff.ffield_path;
  if (!wrapper_dir.empty() && !resolved_path.empty() && resolved_path[0] != '/') {
    std::ifstream probe(resolved_path);
    if (!probe.is_open())
      resolved_path = wrapper_dir + "/" + ff.ffield_path;
  }

  parse_ffield_file(resolved_path, ff);

  if (override_nonb_low)
    ff.ctrl.nonb_low = custom_nonb_low;
  if (override_nonb_cut)
    ff.ctrl.nonb_cut = custom_nonb_cut;
  if (override_nonb_low || override_nonb_cut) {
    init_taper_coeffs<double>(ff.ctrl.nonb_low, ff.ctrl.nonb_cut, ff.ctrl.tap);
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
      throw std::runtime_error(
        "Element '" + ff.gpumd_symbols[n] + "' not found in force field file " + resolved_path);
    }
    ff.type_map[n] = found;
  }
}

} // namespace reaxff
