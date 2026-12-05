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
compute_react_count: distance-based transient-bond species, bond, coordination
and reaction-event statistics for variable-topology MD.

The host analysis uses GPUMD's Box and a local periodic cell list. The Action
adapter parses run.in and copies the current positions and types to the host.

Major contributors:
  Hanxiang Chen: Initial implementation.
------------------------------------------------------------------------------*/

#include "compute_react_count.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{

constexpr int MAXELEMS = 32;

inline size_t xyz_offset(int atom_index) { return static_cast<size_t>(atom_index) * 3; }

struct DefaultElement {
  const char* symbol;
  double radius;
  int valence;
};

// Atom bond-perception radii and valence defaults follow ReaxTools.
static const DefaultElement DEFAULT_ELEMENTS[] = {
  {"H", 1.05, 1},  {"He", 1.40, 0}, {"Li", 1.82, 1}, {"Be", 2.00, 2}, {"B", 2.00, 3},
  {"C", 1.70, 4},  {"N", 1.55, 4},  {"O", 1.70, 2},  {"F", 1.35, 1},  {"Ne", 1.54, 0},
  {"Na", 1.36, 1}, {"Mg", 1.18, 2}, {"Al", 2.00, 3}, {"Si", 2.10, 4}, {"P", 1.80, 6},
  {"S", 1.80, 6},  {"Cl", 2.27, 7}, {"Ar", 1.88, 0}, {"K", 1.76, 1},  {"Ca", 1.37, 2},
  {"Fe", 2.00, 6}, {"Co", 2.00, 3}, {"Ni", 1.63, 2}, {"Cu", 1.90, 2}, {"Zn", 1.39, 2},
  {"Br", 1.85, 7}, {"I", 1.98, 7},  {"X", 0.0, 0},
};

inline void fail(const std::string& message) { PRINT_INPUT_ERROR(message.c_str()); }

inline std::vector<std::string> split_commas(const std::string& text)
{
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    const size_t comma = text.find(',', start);
    const std::string item = text.substr(start, comma - start);
    const size_t begin = item.find_first_not_of(" \t");
    if (begin == std::string::npos)
      fail("compute_react_count comma-separated values cannot be empty.");
    const size_t end = item.find_last_not_of(" \t");
    out.push_back(item.substr(begin, end - begin + 1));
    if (comma == std::string::npos)
      break;
    start = comma + 1;
  }
  return out;
}

inline bool is_element_symbol(const std::string& symbol)
{
  static const std::vector<std::string> symbols = split_commas(
    "H,He,Li,Be,B,C,N,O,F,Ne,Na,Mg,Al,Si,P,S,Cl,Ar,K,Ca,Sc,Ti,V,Cr,Mn,Fe,Co,Ni,Cu,Zn,Ga,Ge,As,Se,"
    "Br,Kr,Rb,Sr,Y,Zr,Nb,Mo,Tc,Ru,Rh,Pd,Ag,Cd,In,Sn,Sb,Te,I,Xe,Cs,Ba,La,Ce,Pr,Nd,Pm,Sm,Eu,Gd,Tb,Dy,"
    "Ho,Er,Tm,Yb,Lu,Hf,Ta,W,Re,Os,Ir,Pt,Au,Hg,Tl,Pb,Bi,Po,At,Rn,Fr,Ra,Ac,Th,Pa,U,Np,Pu,Am,Cm,Bk,Cf,"
    "Es,Fm,Md,No,Lr,Rf,Db,Sg,Bh,Hs,Mt,Ds,Rg,Cn,Nh,Fl,Mc,Lv,Ts,Og,X");
  return std::find(symbols.begin(), symbols.end(), symbol) != symbols.end();
}

inline bool parse_bool(const std::string& text, bool& value)
{
  if (text == "yes" || text == "true" || text == "1") {
    value = true;
    return true;
  }
  if (text == "no" || text == "false" || text == "0") {
    value = false;
    return true;
  }
  return false;
}

struct Config {
  std::string output_base;
  int nfreq = 1;
  double cutoff = 1.2; // Global effective bond-perception parameter.
  int max_neigh = 10;
  std::vector<std::string> elements; // type 0 .. ntypes-1
  std::vector<double> radius;        // Atom bond-perception radius for each type.
  std::vector<int> valence;
  std::vector<std::string> order{"C", "H", "N", "O"};
  bool events = false;
  bool require_balance = false;
  bool valence_all_set = false;
  int valence_all = 0;
  int perception = 0; // 0 = reax (atom-index-order greedy), 1 = mutual nearest

  void make_elements(
    const std::vector<std::string>& symbols,
    const std::map<std::string, double>& radius_override,
    const std::map<std::string, int>& valence_override)
  {
    elements = symbols;
    radius.assign(elements.size(), 0.0);
    valence.assign(elements.size(), 0);

    for (const auto& entry : radius_override) {
      if (
        !is_element_symbol(entry.first) ||
        std::find(elements.begin(), elements.end(), entry.first) == elements.end())
        fail("compute_react_count radius override does not match a configured element.");
    }
    for (const auto& entry : valence_override) {
      if (
        !is_element_symbol(entry.first) ||
        std::find(elements.begin(), elements.end(), entry.first) == elements.end())
        fail("compute_react_count valence override does not match a configured element.");
    }

    for (size_t t = 0; t < elements.size(); ++t) {
      const std::string& sym = elements[t];
      if (!is_element_symbol(sym))
        fail("compute_react_count element symbols must be valid elements or X.");
      bool has_default = false;
      for (const auto& entry : DEFAULT_ELEMENTS) {
        if (sym == entry.symbol) {
          radius[t] = entry.radius;
          valence[t] = entry.valence;
          has_default = true;
          break;
        }
      }
      auto rit = radius_override.find(sym);
      if (rit != radius_override.end())
        radius[t] = rit->second;
      if (valence_all_set)
        valence[t] = valence_all;
      auto vit = valence_override.find(sym);
      if (vit != valence_override.end())
        valence[t] = vit->second;
      const bool needs_radius = sym != "X" && !has_default;
      const bool needs_valence = (sym == "X" || !has_default) && radius[t] > 0.0;
      if (
        (needs_radius && rit == radius_override.end()) ||
        (needs_valence && vit == valence_override.end() && !valence_all_set))
        fail("compute_react_count requires a radius for elements without defaults and a valence "
             "for positive-radius X or elements without defaults.");
    }
  }

  std::string element_of(int type) const
  {
    if (type >= 0 && type < static_cast<int>(elements.size()) && !elements[type].empty())
      return elements[type];
    return std::to_string(type);
  }

  int max_valence() const
  {
    int value = 0;
    for (size_t i = 0; i < valence.size(); ++i) {
      if (radius[i] > 0.0)
        value = std::max(value, valence[i]);
    }
    return value;
  }
};

// Active NEP types include species that semi-grand MC may introduce later.
// Atom observations alone cannot identify those initially absent types.
inline std::vector<std::string> infer_elements(
  int ntypes,
  const std::vector<int>& types,
  const std::vector<std::string>& atom_symbols,
  const std::vector<std::string>& active_symbols)
{
  if (static_cast<int>(active_symbols.size()) == ntypes)
    return active_symbols;
  std::vector<std::string> symbols(ntypes);
  for (size_t i = 0; i < types.size(); ++i) {
    const int t = types[i];
    if (t >= 0 && t < ntypes && symbols[t].empty())
      symbols[t] = atom_symbols[i];
  }
  for (int t = 0; t < ntypes; ++t) {
    if (symbols[t].empty())
      fail("cannot infer an absent atom type; specify the complete element list");
  }
  return symbols;
}

inline int box_pbc(const Box& box, int d)
{
  return d == 0 ? box.pbc_x : (d == 1 ? box.pbc_y : box.pbc_z);
}

inline int cell_index(double fractional, int bins, int periodic)
{
  if (!std::isfinite(fractional))
    fail("compute_react_count received a non-finite fractional coordinate.");
  if (!periodic)
    return 0;
  fractional -= std::floor(fractional);
  return std::min(static_cast<int>(std::floor(fractional * bins)), bins - 1);
}

// The inverse lattice is current after get_inverse(); Box::thickness_* is
// only a neighbor-list cache and can be zero or stale (small boxes, NPT).
inline double box_thickness(const Box& box, int d)
{
  const int row = 9 + 3 * d;
  const double x = box.cpu_h[row];
  const double y = box.cpu_h[row + 1];
  const double z = box.cpu_h[row + 2];
  return 1.0 / std::hypot(std::hypot(x, y), z);
}

// Use GPUMD's component-wise fractional MIC after wrapping each atom. This keeps
// the result invariant when either atom is translated by periodic lattice vectors.
inline void
box_mic(const Box& box, const double* pi, const double* pj, double& x, double& y, double& z)
{
  const double* h = box.cpu_h;
  double sx = h[9] * pi[0] + h[10] * pi[1] + h[11] * pi[2];
  double sy = h[12] * pi[0] + h[13] * pi[1] + h[14] * pi[2];
  double sz = h[15] * pi[0] + h[16] * pi[1] + h[17] * pi[2];
  double tx = h[9] * pj[0] + h[10] * pj[1] + h[11] * pj[2];
  double ty = h[12] * pj[0] + h[13] * pj[1] + h[14] * pj[2];
  double tz = h[15] * pj[0] + h[16] * pj[1] + h[17] * pj[2];
  if (box.pbc_x) {
    sx -= std::floor(sx);
    tx -= std::floor(tx);
  }
  if (box.pbc_y) {
    sy -= std::floor(sy);
    ty -= std::floor(ty);
  }
  if (box.pbc_z) {
    sz -= std::floor(sz);
    tz -= std::floor(tz);
  }
  sx -= tx;
  sy -= ty;
  sz -= tz;
  if (box.pbc_x)
    sx -= std::nearbyint(sx);
  if (box.pbc_y)
    sy -= std::nearbyint(sy);
  if (box.pbc_z)
    sz -= std::nearbyint(sz);
  x = h[0] * sx + h[1] * sy + h[2] * sz;
  y = h[3] * sx + h[4] * sy + h[5] * sz;
  z = h[6] * sx + h[7] * sy + h[8] * sz;
}

struct SpecInfo {
  std::string formula;
  std::map<std::string, int> elems;
  int atoms = 0;
};

struct MoleculeRec {
  int count = 0;
  std::array<int, MAXELEMS> elems{};
};

uint64_t find_event_root(std::unordered_map<uint64_t, uint64_t>& parent, uint64_t key)
{
  uint64_t root = key;
  while (parent[root] != root)
    root = parent[root];
  while (parent[key] != key) {
    const uint64_t next = parent[key];
    parent[key] = root;
    key = next;
  }
  return root;
}

class Engine
{
public:
  explicit Engine(Config config) : cfg_(std::move(config)) {}

  ~Engine() { close(); }

  void open(int number_of_atoms)
  {
    n_ = number_of_atoms;
    ntypes_ = static_cast<int>(cfg_.elements.size());
    if (ntypes_ <= 0)
      fail("no elements are defined");
    if (ntypes_ > MAXELEMS)
      fail("too many atom types");

    maxbond_ = std::min(std::max(1, cfg_.max_valence()), std::max(1, n_ - 1));

    // ReaxTools uses the mean atom bond-perception radius multiplied by the
    // global effective bond-perception parameter as the pair distance cutoff.
    rc_ = 0.0;
    max_bond_radius_ = 0.0;
    for (int a = 0; a < ntypes_; ++a) {
      for (int b = 0; b < ntypes_; ++b) {
        if (cfg_.radius[a] <= 0.0 || cfg_.radius[b] <= 0.0)
          continue;
        const double pair_radius = 0.5 * (cfg_.radius[a] + cfg_.radius[b]) * cfg_.cutoff;
        const float pair_radius_float =
          0.5f * (static_cast<float>(cfg_.radius[a]) + static_cast<float>(cfg_.radius[b])) *
          static_cast<float>(cfg_.cutoff);
        const float pair_radius_sq = pair_radius_float * pair_radius_float;
        if (
          !std::isfinite(pair_radius) || !std::isfinite(pair_radius_float) ||
          !std::isfinite(pair_radius_sq) || !(pair_radius_sq > 0.0f))
          fail("compute_react_count bond radius is outside the supported single-precision range.");
        rc_ = std::max(rc_, pair_radius);
        max_bond_radius_ = std::max(max_bond_radius_, static_cast<double>(pair_radius_float));
      }
    }
    if (rc_ <= 0.0) {
      std::printf("    Warning: compute_react_count has no positive element radii; "
                  "reaction analysis is disabled for this run.\n");
      enabled_ = false;
      return;
    }
    enabled_ = true;
    // Candidate margin protects the exact float-threshold test from cell
    // boundary roundoff.  The exact test below still uses the physical bond
    // radius, so the margin only affects the candidate list.
    rc_ = std::max(rc_, max_bond_radius_) + 0.05;

    nbond_.assign(n_, 0);
    bond_idx_.assign(static_cast<size_t>(n_) * maxbond_, -1);
    parent_.assign(n_, 0);
    if (cfg_.events) {
      cur_formula_id_.assign(n_, 0);
      prev_formula_id_.assign(n_, 0);
      cur_molecule_id_.assign(n_, -1);
      prev_molecule_id_.assign(n_, -1);
    }
    cell_of_.assign(n_, 0);
    cell_x_.assign(n_, 0);
    cell_y_.assign(n_, 0);
    cell_z_.assign(n_, 0);
    if (cfg_.perception == 1)
      selected_.assign(n_, {});

    open_output();
  }

  bool enabled() const { return enabled_; }

  void close()
  {
    if (fspecies_)
      std::fclose(fspecies_);
    if (fbond_)
      std::fclose(fbond_);
    if (fcoord_)
      std::fclose(fcoord_);
    if (fevents_)
      std::fclose(fevents_);
    fspecies_ = fbond_ = fcoord_ = fevents_ = nullptr;
  }

  void step(long long step, int number_of_atoms, const int* type, const double* pos, const Box& box)
  {
    if (!enabled_)
      return;
    if (number_of_atoms != n_)
      fail("atom count changed during the run");
    if (box.is_small_box(max_bond_radius_))
      PRINT_INPUT_ERROR("compute_react_count box is too small for the maximum bond cutoff.");
    type_ = type;
    pos_ = pos;
    box_ = &box;
    for (int d = 0; d < 3; ++d)
      thickness_[d] = box_thickness(box, d);

    build_topology();
    label_molecules();
    build_records();
    write_counts(step);
    do_events(step);

    if (fspecies_)
      std::fflush(fspecies_);
    if (fbond_)
      std::fflush(fbond_);
    if (fcoord_)
      std::fflush(fcoord_);
    if (fevents_)
      std::fflush(fevents_);
  }

private:
  struct Candidate {
    float rel;
    int index;
  };

  static bool candidate_less(const Candidate& a, const Candidate& b)
  {
    if (a.rel != b.rel)
      return a.rel < b.rel;
    return a.index < b.index;
  }

  Config cfg_;
  bool enabled_ = false;
  double thickness_[3]{};
  int n_ = 0;
  int ntypes_ = 0;
  int maxbond_ = 1;
  double rc_ = 0.0;
  double max_bond_radius_ = 0.0;

  const int* type_ = nullptr;
  const double* pos_ = nullptr;
  const Box* box_ = nullptr;

  FILE* fspecies_ = nullptr;
  FILE* fbond_ = nullptr;
  FILE* fcoord_ = nullptr;
  FILE* fevents_ = nullptr;

  std::vector<int> nbond_;
  std::vector<int> bond_idx_;
  std::vector<int> parent_;
  std::vector<int> cell_of_;
  std::vector<int> cell_x_;
  std::vector<int> cell_y_;
  std::vector<int> cell_z_;
  std::vector<std::vector<int>> selected_;

  std::vector<uint64_t> cur_formula_id_;
  std::vector<uint64_t> prev_formula_id_;
  std::vector<int> cur_molecule_id_;
  std::vector<int> prev_molecule_id_;
  std::map<std::string, uint64_t> formula_ids_;
  uint64_t next_formula_id_ = 1;

  bool first_frame_ = true;
  uint64_t event_id_ = 0;
  std::map<std::string, int> species_counts_;
  std::unordered_map<int, SpecInfo> prev_registry_;
  std::unordered_map<int, SpecInfo> curr_registry_;

  FILE* open_append(const std::string& path, const char* header)
  {
    FILE* fp = my_fopen(path.c_str(), "a+");
    std::fseek(fp, 0, SEEK_END);
    const long size = std::ftell(fp);
    if (size == 0)
      std::fprintf(fp, "%s", header);
    return fp;
  }

  void open_output()
  {
    fspecies_ = open_append(cfg_.output_base + ".species.out", "# step formula count\n");
    fbond_ = open_append(cfg_.output_base + ".bond.out", "# step pair count\n");
    fcoord_ = open_append(cfg_.output_base + ".coord.out", "# step element coordination count\n");
    if (cfg_.events)
      fevents_ = open_append(
        cfg_.output_base + ".events.out",
        "# step event_id n_reactants n_products reactants products balanced atom_conserved\n");
  }

  int find_root(std::vector<int>& parent, int i)
  {
    int root = i;
    while (parent[root] != root)
      root = parent[root];
    while (parent[i] != i) {
      const int next = parent[i];
      parent[i] = root;
      i = next;
    }
    return root;
  }

  void unite_min(std::vector<int>& parent, int a, int b)
  {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a == b)
      return;
    if (a < b)
      parent[b] = a;
    else
      parent[a] = b;
  }

  int nx_ = 1, ny_ = 1, nz_ = 1;
  std::vector<int> cell_count_;
  std::vector<int> cell_start_;
  std::vector<int> cell_contents_;

  int make_bins(double thickness, int pbc) const
  {
    if (!pbc)
      return 1;
    if (!(thickness > 0.0) || !std::isfinite(thickness) || !(rc_ > 0.0))
      fail("invalid periodic box thickness or bond cutoff");
    const double raw = std::floor(thickness / rc_);
    if (!std::isfinite(raw) || raw > static_cast<double>(std::numeric_limits<int>::max() - 1))
      fail("periodic cell count exceeds the supported range");
    return std::max(1, static_cast<int>(raw));
  }

  void build_cells()
  {
    nx_ = make_bins(thickness_[0], box_pbc(*box_, 0));
    ny_ = make_bins(thickness_[1], box_pbc(*box_, 1));
    nz_ = make_bins(thickness_[2], box_pbc(*box_, 2));

    constexpr size_t MAX_CELLS = 4000000;
    if (static_cast<size_t>(nx_) > MAX_CELLS / static_cast<size_t>(ny_) / static_cast<size_t>(nz_))
      fail(
        "periodic cell grid is too large; use a smaller box or analyze the trajectory separately");
    const size_t ncells =
      static_cast<size_t>(nx_) * static_cast<size_t>(ny_) * static_cast<size_t>(nz_);
    cell_count_.assign(ncells, 0);
    cell_start_.assign(ncells + 1, 0);
    cell_contents_.assign(n_, 0);

    for (int i = 0; i < n_; ++i) {
      const double* p = pos_ + xyz_offset(i);
      const double sx = box_->cpu_h[9] * p[0] + box_->cpu_h[10] * p[1] + box_->cpu_h[11] * p[2];
      const double sy = box_->cpu_h[12] * p[0] + box_->cpu_h[13] * p[1] + box_->cpu_h[14] * p[2];
      const double sz = box_->cpu_h[15] * p[0] + box_->cpu_h[16] * p[1] + box_->cpu_h[17] * p[2];
      const int ix = cell_index(sx, nx_, box_->pbc_x);
      const int iy = cell_index(sy, ny_, box_->pbc_y);
      const int iz = cell_index(sz, nz_, box_->pbc_z);
      cell_x_[i] = ix;
      cell_y_[i] = iy;
      cell_z_[i] = iz;
      const int c = ix + nx_ * (iy + ny_ * iz);
      cell_of_[i] = c;
      ++cell_count_[c];
    }

    int sum = 0;
    for (size_t c = 0; c < ncells; ++c) {
      cell_start_[c] = sum;
      sum += cell_count_[c];
    }
    cell_start_[ncells] = sum;

    std::vector<int> cursor = cell_start_;
    for (int i = 0; i < n_; ++i) {
      const int c = cell_of_[i];
      cell_contents_[cursor[c]++] = i;
    }
  }

  void collect_candidates(int i, std::vector<Candidate>& candidates) const
  {
    candidates.clear();
    const int ti = type_[i];
    const double ri = cfg_.radius[ti];
    if (ri <= 0.0)
      return;

    const double* pi = pos_ + xyz_offset(i);

    const int ix = cell_x_[i];
    const int iy = cell_y_[i];
    const int iz = cell_z_[i];

    int xc[3], yc[3], zc[3];
    int nxc = 0, nyc = 0, nzc = 0;
    xc[nxc++] = ix;
    yc[nyc++] = iy;
    zc[nzc++] = iz;
    if (box_pbc(*box_, 0) && nx_ > 1) {
      xc[nxc++] = (ix + 1) % nx_;
      if (nx_ > 2) {
        const int prev = (ix + nx_ - 1) % nx_;
        if (prev != xc[0] && prev != xc[1])
          xc[nxc++] = prev;
      }
    }
    if (box_pbc(*box_, 1) && ny_ > 1) {
      yc[nyc++] = (iy + 1) % ny_;
      if (ny_ > 2) {
        const int prev = (iy + ny_ - 1) % ny_;
        if (prev != yc[0] && prev != yc[1])
          yc[nyc++] = prev;
      }
    }
    if (box_pbc(*box_, 2) && nz_ > 1) {
      zc[nzc++] = (iz + 1) % nz_;
      if (nz_ > 2) {
        const int prev = (iz + nz_ - 1) % nz_;
        if (prev != zc[0] && prev != zc[1])
          zc[nzc++] = prev;
      }
    }

    for (int zz = 0; zz < nzc; ++zz) {
      const int jz = zc[zz];
      for (int yy = 0; yy < nyc; ++yy) {
        const int jy = yc[yy];
        for (int xx = 0; xx < nxc; ++xx) {
          const int jx = xc[xx];
          const int c = jx + nx_ * (jy + ny_ * jz);
          const int begin = cell_start_[c];
          const int end = cell_start_[c + 1];
          for (int m = begin; m < end; ++m) {
            const int j = cell_contents_[m];
            if (j == i)
              continue;
            const int tj = type_[j];
            const double rj = cfg_.radius[tj];
            if (rj <= 0.0)
              continue;

            const float bond_r = 0.5f * (static_cast<float>(ri) + static_cast<float>(rj)) *
                                 static_cast<float>(cfg_.cutoff);
            const float bond_sq = bond_r * bond_r;
            const double* pj = pos_ + xyz_offset(j);
            double ddx, ddy, ddz;
            box_mic(*box_, pi, pj, ddx, ddy, ddz);
            const float dist_sq = static_cast<float>(ddx * ddx + ddy * ddy + ddz * ddz);
            if (!std::isfinite(dist_sq) || dist_sq > bond_sq)
              continue;
            const float rel = dist_sq / bond_sq;
            if (rel >= 1.0f)
              continue;
            candidates.push_back({rel, j});
          }
        }
      }
    }

    std::sort(candidates.begin(), candidates.end(), candidate_less);
    if (static_cast<int>(candidates.size()) > cfg_.max_neigh)
      candidates.resize(cfg_.max_neigh);
  }

  bool has_bond(int i, int j) const
  {
    for (int k = 0; k < nbond_[i]; ++k)
      if (bond_idx_[static_cast<size_t>(i) * maxbond_ + k] == j)
        return true;
    return false;
  }

  void add_bond(int i, int j)
  {
    if (nbond_[i] >= maxbond_ || nbond_[j] >= maxbond_)
      return;
    bond_idx_[static_cast<size_t>(i) * maxbond_ + nbond_[i]++] = j;
    bond_idx_[static_cast<size_t>(j) * maxbond_ + nbond_[j]++] = i;
  }

  void build_topology()
  {
    std::fill(nbond_.begin(), nbond_.end(), 0);
    std::fill(bond_idx_.begin(), bond_idx_.end(), -1);
    build_cells();

    std::vector<Candidate> candidates;
    candidates.reserve(64);

    if (cfg_.perception == 0) {
      for (int i = 0; i < n_; ++i) {
        const int vi = cfg_.valence[type_[i]];
        if (vi <= 0)
          continue;
        collect_candidates(i, candidates);
        for (const Candidate& c : candidates) {
          if (nbond_[i] >= vi)
            break;
          const int j = c.index;
          const int vj = cfg_.valence[type_[j]];
          if (vj <= 0 || nbond_[j] >= vj)
            continue;
          if (has_bond(i, j))
            continue;
          add_bond(i, j);
        }
      }
    } else {
      for (int i = 0; i < n_; ++i) {
        selected_[i].clear();
        const int vi = cfg_.valence[type_[i]];
        if (vi <= 0)
          continue;
        collect_candidates(i, candidates);
        const int nsel = std::min(vi, static_cast<int>(candidates.size()));
        selected_[i].reserve(nsel);
        for (int k = 0; k < nsel; ++k)
          selected_[i].push_back(candidates[k].index);
      }

      for (int i = 0; i < n_; ++i) {
        const int vi = cfg_.valence[type_[i]];
        if (vi <= 0)
          continue;
        for (int j : selected_[i]) {
          if (nbond_[i] >= vi)
            break;
          const int vj = cfg_.valence[type_[j]];
          if (vj <= 0 || nbond_[j] >= vj)
            continue;
          if (std::find(selected_[j].begin(), selected_[j].end(), i) == selected_[j].end())
            continue;
          if (has_bond(i, j))
            continue;
          add_bond(i, j);
        }
      }
    }
  }

  void label_molecules()
  {
    for (int i = 0; i < n_; ++i)
      parent_[i] = i;
    for (int i = 0; i < n_; ++i) {
      for (int k = 0; k < nbond_[i]; ++k) {
        const int j = bond_idx_[static_cast<size_t>(i) * maxbond_ + k];
        if (j >= 0)
          unite_min(parent_, i, j);
      }
    }
    for (int i = 0; i < n_; ++i)
      parent_[i] = find_root(parent_, i);
  }

  std::string formula_of(const std::map<std::string, int>& counts) const
  {
    std::map<std::string, int> left = counts;
    std::string out;
    for (const auto& sym : cfg_.order) {
      auto it = left.find(sym);
      if (it == left.end())
        continue;
      if (it->second > 0) {
        out += sym;
        if (it->second > 1)
          out += std::to_string(it->second);
      }
      left.erase(it);
    }
    for (const auto& kv : left) {
      if (kv.second <= 0)
        continue;
      out += kv.first;
      if (kv.second > 1)
        out += std::to_string(kv.second);
    }
    return out;
  }

  void build_records()
  {
    std::unordered_map<int, MoleculeRec> local;
    local.reserve(n_ / 2 + 1);
    for (int i = 0; i < n_; ++i) {
      if (cfg_.radius[type_[i]] <= 0.0)
        continue;
      const int root = parent_[i];
      MoleculeRec& rec = local[root];
      rec.count += 1;
      rec.elems[type_[i]] += 1;
    }

    std::vector<uint64_t> root_formula_id;
    if (cfg_.events) {
      root_formula_id.assign(n_, 0);
      curr_registry_.clear();
      curr_registry_.reserve(local.size());
    }
    species_counts_.clear();

    for (const auto& kv : local) {
      const MoleculeRec& rec = kv.second;
      std::map<std::string, int> elems;
      for (int t = 0; t < ntypes_; ++t) {
        if (rec.elems[t] > 0)
          elems[cfg_.element_of(t)] += rec.elems[t];
      }
      const std::string formula = formula_of(elems);
      species_counts_[formula] += 1;
      if (cfg_.events) {
        auto formula_it = formula_ids_.find(formula);
        if (formula_it == formula_ids_.end())
          formula_it = formula_ids_.emplace(formula, next_formula_id_++).first;
        root_formula_id[kv.first] = formula_it->second;
        curr_registry_[kv.first] = SpecInfo{formula, elems, rec.count};
      }
    }

    if (cfg_.events) {
      for (int i = 0; i < n_; ++i) {
        if (cfg_.radius[type_[i]] <= 0.0) {
          cur_formula_id_[i] = 0;
          cur_molecule_id_[i] = -1;
        } else {
          cur_formula_id_[i] = root_formula_id[parent_[i]];
          cur_molecule_id_[i] = parent_[i];
        }
      }
    }
  }

  void write_counts(long long step)
  {
    for (const auto& kv : species_counts_)
      std::fprintf(fspecies_, "%lld %s %d\n", step, kv.first.c_str(), kv.second);

    const int stride = ntypes_;
    std::vector<int> pair_counts(static_cast<size_t>(stride) * stride, 0);
    for (int i = 0; i < n_; ++i) {
      const int ti = type_[i];
      for (int k = 0; k < nbond_[i]; ++k) {
        const int j = bond_idx_[static_cast<size_t>(i) * maxbond_ + k];
        if (j < 0 || i > j)
          continue;
        const int tj = type_[j];
        pair_counts[static_cast<size_t>(ti) * stride + tj] += 1;
      }
    }

    std::map<std::string, int> pairs;
    for (int a = 0; a < ntypes_; ++a) {
      for (int b = a; b < ntypes_; ++b) {
        int count = pair_counts[static_cast<size_t>(a) * stride + b];
        if (a != b)
          count += pair_counts[static_cast<size_t>(b) * stride + a];
        if (count == 0)
          continue;
        std::string x = cfg_.element_of(a);
        std::string y = cfg_.element_of(b);
        if (x < y)
          std::swap(x, y);
        pairs[x + "-" + y] += count;
      }
    }
    for (const auto& kv : pairs)
      std::fprintf(fbond_, "%lld %s %d\n", step, kv.first.c_str(), kv.second);

    const int ncoord = maxbond_ + 1;
    std::vector<int> coord_counts(static_cast<size_t>(ntypes_) * ncoord, 0);
    for (int i = 0; i < n_; ++i) {
      if (cfg_.radius[type_[i]] <= 0.0)
        continue;
      int c = nbond_[i];
      if (c > maxbond_)
        c = maxbond_;
      coord_counts[static_cast<size_t>(type_[i]) * ncoord + c] += 1;
    }

    std::map<std::pair<std::string, int>, int> coordination;
    for (int t = 0; t < ntypes_; ++t) {
      if (cfg_.radius[t] <= 0.0)
        continue;
      int maxc = cfg_.valence[t] > 0 ? cfg_.valence[t] : 0;
      if (maxc > maxbond_)
        maxc = maxbond_;
      for (int c = 0; c <= maxc; ++c) {
        coordination[{cfg_.element_of(t), c}] += coord_counts[static_cast<size_t>(t) * ncoord + c];
      }
    }
    for (const auto& entry : coordination)
      std::fprintf(
        fcoord_,
        "%lld %s %d %d\n",
        step,
        entry.first.first.c_str(),
        entry.first.second,
        entry.second);
  }

  void store_current_state()
  {
    prev_formula_id_ = cur_formula_id_;
    prev_molecule_id_ = cur_molecule_id_;
    prev_registry_ = curr_registry_;
  }

  void do_events(long long step)
  {
    if (!cfg_.events)
      return;

    if (first_frame_) {
      store_current_state();
      first_frame_ = false;
      return;
    }

    struct Change {
      int old_molecule;
      int new_molecule;
      bool old_active;
      bool new_active;
    };
    std::vector<Change> changes;
    changes.reserve(n_ / 8 + 1);
    for (int i = 0; i < n_; ++i) {
      const bool old_active = prev_molecule_id_[i] >= 0;
      const bool new_active = cur_molecule_id_[i] >= 0;
      const bool formula_changed =
        old_active && new_active && prev_formula_id_[i] != cur_formula_id_[i];
      if (old_active != new_active || formula_changed)
        changes.push_back({prev_molecule_id_[i], cur_molecule_id_[i], old_active, new_active});
    }

    if (changes.empty()) {
      store_current_state();
      return;
    }

    std::unordered_map<uint64_t, uint64_t> uf;
    uf.reserve(changes.size() * 2);
    for (int i = 0; i < n_; ++i) {
      const bool old_active = prev_molecule_id_[i] >= 0;
      const bool new_active = cur_molecule_id_[i] >= 0;
      const uint64_t old_node = old_active ? static_cast<uint64_t>(prev_molecule_id_[i]) : 0;
      const uint64_t new_node = new_active ? static_cast<uint64_t>(n_) + cur_molecule_id_[i] : 0;
      if (old_active)
        uf.emplace(old_node, old_node);
      if (new_active)
        uf.emplace(new_node, new_node);
      if (old_active && new_active) {
        const uint64_t old_root = find_event_root(uf, old_node);
        const uint64_t new_root = find_event_root(uf, new_node);
        if (old_root != new_root)
          uf[new_root] = old_root;
      }
    }

    std::set<uint64_t> changed_roots;
    for (const Change& c : changes) {
      const uint64_t node = c.old_active ? static_cast<uint64_t>(c.old_molecule)
                                         : static_cast<uint64_t>(n_) + c.new_molecule;
      changed_roots.insert(find_event_root(uf, node));
    }

    using MoleculeSets = std::pair<std::set<int>, std::set<int>>;
    std::map<uint64_t, MoleculeSets> groups;
    for (const auto& entry : uf) {
      const uint64_t node = entry.first;
      const uint64_t root = find_event_root(uf, node);
      if (changed_roots.count(root) == 0)
        continue;
      if (node < static_cast<uint64_t>(n_))
        groups[root].first.insert(static_cast<int>(node));
      else
        groups[root].second.insert(static_cast<int>(node - n_));
    }

    std::map<uint64_t, MoleculeSets> comps;
    for (const auto& group : groups) {
      uint64_t key = UINT64_MAX;
      for (int root : group.second.first)
        key = std::min(key, static_cast<uint64_t>(root));
      for (int root : group.second.second)
        key = std::min(key, static_cast<uint64_t>(n_) + root);
      comps.emplace(key, group.second);
    }

    for (const auto& kv : comps) {
      std::map<std::string, int> reactant_mols;
      std::map<std::string, int> product_mols;
      std::map<std::string, int> reactant_elems;
      std::map<std::string, int> product_elems;
      int old_atoms = 0;
      int new_atoms = 0;

      for (int root : kv.second.first) {
        auto it = prev_registry_.find(root);
        if (it == prev_registry_.end())
          continue;
        old_atoms += it->second.atoms;
        reactant_mols[it->second.formula] += 1;
        for (const auto& e : it->second.elems)
          reactant_elems[e.first] += e.second;
      }
      for (int root : kv.second.second) {
        auto it = curr_registry_.find(root);
        if (it == curr_registry_.end())
          continue;
        new_atoms += it->second.atoms;
        product_mols[it->second.formula] += 1;
        for (const auto& e : it->second.elems)
          product_elems[e.first] += e.second;
      }

      const bool balanced = (reactant_elems == product_elems);
      const bool atom_conserved = (old_atoms == new_atoms);
      if (cfg_.require_balance && !balanced)
        continue;

      if (event_id_ == std::numeric_limits<uint64_t>::max())
        fail("compute_react_count event ID range is exhausted.");

      std::string rtext;
      for (const auto& e : reactant_mols) {
        for (int n = 0; n < e.second; ++n) {
          if (!rtext.empty())
            rtext += "+";
          rtext += e.first;
        }
      }
      std::string ptext;
      for (const auto& e : product_mols) {
        for (int n = 0; n < e.second; ++n) {
          if (!ptext.empty())
            ptext += "+";
          ptext += e.first;
        }
      }
      if (rtext.empty())
        rtext = "-";
      if (ptext.empty())
        ptext = "-";

      std::fprintf(
        fevents_,
        "%lld %llu %d %d %s %s %d %d\n",
        step,
        static_cast<unsigned long long>(event_id_++),
        static_cast<int>(kv.second.first.size()),
        static_cast<int>(kv.second.second.size()),
        rtext.c_str(),
        ptext.c_str(),
        balanced ? 1 : 0,
        atom_conserved ? 1 : 0);
    }

    store_current_state();
  }
};

} // namespace

struct ComputeReactCount::State {
  Config cfg_;
  std::vector<std::string> element_list_;
  std::map<std::string, double> radius_override_;
  std::map<std::string, int> valence_override_;
  int n_atoms_ = 0;
  std::vector<int> type_host_;
  std::vector<double> position_host_;
  std::vector<double> xyz_host_;
  std::unique_ptr<Engine> engine_;
};

ComputeReactCount::ComputeReactCount(const std::vector<std::string>& tokens) : state_(new State)
{
  parse(tokens);
  action_name = "compute_react_count";
}

ComputeReactCount::~ComputeReactCount() = default;

void ComputeReactCount::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  ::Box& box,
  Force& force)
{
  (void)number_of_steps;
  (void)time_step;
  (void)integrate;
  (void)group;
  (void)box;
  (void)force;

  state_->n_atoms_ = atom.number_of_atoms;
  const int ntypes = static_cast<int>(atom.cpu_type_size.size());
  if (ntypes <= 0)
    PRINT_INPUT_ERROR("compute_react_count found no atom types.");
  if (ntypes > MAXELEMS)
    PRINT_INPUT_ERROR("compute_react_count supports at most 32 atom types.");

  std::vector<std::string> symbols(ntypes);
  if (!state_->element_list_.empty()) {
    if (static_cast<int>(state_->element_list_.size()) != ntypes)
      PRINT_INPUT_ERROR("compute_react_count element list does not match the "
                        "number of types.");
    symbols = state_->element_list_;
  } else {
    symbols =
      infer_elements(ntypes, atom.cpu_type, atom.cpu_atom_symbol, get_compact_nep_species());
  }

  state_->cfg_.make_elements(symbols, state_->radius_override_, state_->valence_override_);
  state_->engine_.reset(new Engine(state_->cfg_));
  state_->engine_->open(state_->n_atoms_);
  if (!state_->engine_->enabled())
    return;

  std::printf("Compute transient-bond reaction statistics.\n");
  std::printf(
    "    interval %d steps, output base %s\n",
    state_->cfg_.nfreq,
    state_->cfg_.output_base.c_str());
  std::printf(
    "    cutoff %.3f, max_neigh %d, perception %s\n",
    state_->cfg_.cutoff,
    state_->cfg_.max_neigh,
    state_->cfg_.perception == 0 ? "reax" : "mutual");
  std::printf("    %d atoms, %d types", state_->n_atoms_, ntypes);
  for (int t = 0; t < ntypes; ++t)
    std::printf(
      " %s(r=%.2f,v=%d)", symbols[t].c_str(), state_->cfg_.radius[t], state_->cfg_.valence[t]);
  std::printf("\n");
}

void ComputeReactCount::end_of_step(
  const int number_of_steps,
  int step,
  const int fixed_group,
  const int move_group,
  const double global_time,
  const double temperature,
  Integrate& integrate,
  ::Box& box,
  std::vector<Group>& group,
  GPU_Vector<double>& thermo,
  Atom& atom,
  Force& force)
{
  (void)number_of_steps;
  (void)fixed_group;
  (void)move_group;
  (void)global_time;
  (void)temperature;
  (void)integrate;
  (void)group;
  (void)thermo;
  (void)force;

  if (!state_->engine_->enabled() || (step + 1) % state_->cfg_.nfreq != 0)
    return;
  if (atom.number_of_atoms != state_->n_atoms_)
    PRINT_INPUT_ERROR("compute_react_count atom count changed during the run.");

  if (static_cast<int>(state_->type_host_.size()) != state_->n_atoms_) {
    state_->type_host_.resize(state_->n_atoms_);
    state_->position_host_.resize(static_cast<size_t>(state_->n_atoms_) * 3);
    state_->xyz_host_.resize(static_cast<size_t>(state_->n_atoms_) * 3);
  }
  atom.type.copy_to_host(state_->type_host_.data());
  atom.position_per_atom.copy_to_host(state_->position_host_.data());
  // GPUMD stores positions as x[N], y[N], z[N]; the core uses xyzxyz.
  const size_t n = static_cast<size_t>(state_->n_atoms_);
  for (int i = 0; i < state_->n_atoms_; ++i) {
    const size_t atom_index = static_cast<size_t>(i);
    const size_t xyz = xyz_offset(i);
    state_->xyz_host_[xyz] = state_->position_host_[atom_index];
    state_->xyz_host_[xyz + 1] = state_->position_host_[n + atom_index];
    state_->xyz_host_[xyz + 2] = state_->position_host_[2 * n + atom_index];
  }

  state_->engine_->step(
    step + 1, state_->n_atoms_, state_->type_host_.data(), state_->xyz_host_.data(), box);
}

void ComputeReactCount::post_run(
  Atom& atom,
  ::Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  (void)atom;
  (void)box;
  (void)integrate;
  (void)number_of_steps;
  (void)time_step;
  (void)temperature;
  if (state_->engine_)
    state_->engine_->close();
  state_->engine_.reset();
}

std::string ComputeReactCount::token_value(const std::vector<std::string>& tokens, int& i)
{
  if (i + 1 >= static_cast<int>(tokens.size()))
    PRINT_INPUT_ERROR("compute_react_count keyword is missing a value.");
  return tokens[++i];
}

std::pair<std::string, std::string> ComputeReactCount::split_pair(const std::string& text)
{
  const size_t pos = text.find(':');
  if (pos == std::string::npos)
    PRINT_INPUT_ERROR("compute_react_count radius/valence value must be E:value.");
  return {text.substr(0, pos), text.substr(pos + 1)};
}

void ComputeReactCount::parse(const std::vector<std::string>& tokens)
{
  if (tokens.size() < 3)
    PRINT_INPUT_ERROR("compute_react_count should have 2 parameters: "
                      "interval output_base.");

  if (!is_valid_int(tokens[1], &state_->cfg_.nfreq) || state_->cfg_.nfreq <= 0)
    PRINT_INPUT_ERROR("compute_react_count interval should be a positive integer.");
  state_->cfg_.output_base = tokens[2];

  for (int i = 3; i < static_cast<int>(tokens.size()); ++i) {
    const std::string& key = tokens[i];
    if (key == "cutoff") {
      if (
        !is_valid_real(token_value(tokens, i), &state_->cfg_.cutoff) ||
        !std::isfinite(state_->cfg_.cutoff) || state_->cfg_.cutoff <= 0.0)
        PRINT_INPUT_ERROR("compute_react_count cutoff should be positive.");
    } else if (key == "element") {
      state_->element_list_ = split_commas(token_value(tokens, i));
      if (state_->element_list_.empty())
        PRINT_INPUT_ERROR("compute_react_count element list is empty.");
    } else if (key == "radius") {
      for (const std::string& entry : split_commas(token_value(tokens, i))) {
        const auto pair = split_pair(entry);
        double value = 0.0;
        if (!is_valid_real(pair.second, &value) || !std::isfinite(value) || value < 0.0)
          PRINT_INPUT_ERROR("compute_react_count radius should be non-negative.");
        state_->radius_override_[pair.first] = value;
      }
    } else if (key == "valence") {
      for (const std::string& entry : split_commas(token_value(tokens, i))) {
        const auto pair = split_pair(entry);
        int value = 0;
        if (!is_valid_int(pair.second, &value) || value < 0)
          PRINT_INPUT_ERROR("compute_react_count valence should be non-negative.");
        if (pair.first == "*") {
          state_->cfg_.valence_all_set = true;
          state_->cfg_.valence_all = value;
        } else {
          state_->valence_override_[pair.first] = value;
        }
      }
    } else if (key == "max_neigh") {
      if (
        !is_valid_int(token_value(tokens, i), &state_->cfg_.max_neigh) ||
        state_->cfg_.max_neigh <= 0)
        PRINT_INPUT_ERROR("compute_react_count max_neigh should be positive.");
    } else if (key == "order") {
      state_->cfg_.order = split_commas(token_value(tokens, i));
      for (const std::string& symbol : state_->cfg_.order) {
        if (!is_element_symbol(symbol))
          PRINT_INPUT_ERROR("compute_react_count order should use valid elements or X.");
      }
    } else if (key == "events") {
      if (!parse_bool(token_value(tokens, i), state_->cfg_.events))
        PRINT_INPUT_ERROR("compute_react_count events should be yes/no.");
    } else if (key == "require_balance") {
      if (!parse_bool(token_value(tokens, i), state_->cfg_.require_balance))
        PRINT_INPUT_ERROR("compute_react_count require_balance should be yes/no.");
      if (state_->cfg_.require_balance)
        state_->cfg_.events = true;
    } else if (key == "perception") {
      const std::string value = token_value(tokens, i);
      if (value == "reax")
        state_->cfg_.perception = 0;
      else if (value == "mutual")
        state_->cfg_.perception = 1;
      else
        PRINT_INPUT_ERROR("compute_react_count perception should be reax or mutual.");
    } else {
      PRINT_INPUT_ERROR("compute_react_count has an unknown keyword.");
    }
  }
  if (state_->cfg_.require_balance)
    state_->cfg_.events = true;
}
