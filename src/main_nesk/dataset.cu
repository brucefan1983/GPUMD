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
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "dataset.cuh"
#include "parameters.cuh"
#include "utilities/error.cuh"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
void draw_batch(
  std::vector<int>& permutation,
  std::size_t& cursor,
  const int batch_size,
  std::mt19937& rng,
  std::vector<int>& batch)
{
  const std::size_t n = permutation.size();
  if (n == 0 || batch_size <= 0 || static_cast<std::size_t>(batch_size) > n) {
    PRINT_INPUT_ERROR("Invalid cursor batch request.");
  }

  batch.clear();
  batch.reserve(batch_size);

  if (cursor + batch_size <= n) {
    for (int t = 0; t < batch_size; ++t) {
      batch.push_back(permutation[cursor + t]);
    }
    cursor += batch_size;
    if (cursor == n) {
      cursor = 0;
      std::shuffle(permutation.begin(), permutation.end(), rng);
    }
    return;
  }

  std::vector<int> old_tail;
  for (std::size_t p = cursor; p < n; ++p) {
    batch.push_back(permutation[p]);
    old_tail.push_back(permutation[p]);
  }

  std::shuffle(permutation.begin(), permutation.end(), rng);
  std::stable_partition(permutation.begin(), permutation.end(), [&](int value) {
    return std::find(old_tail.begin(), old_tail.end(), value) == old_tail.end();
  });

  const int need = batch_size - static_cast<int>(batch.size());
  for (int t = 0; t < need; ++t) {
    batch.push_back(permutation[t]);
  }
  cursor = need;
}

class XYZInput
{
public:
  explicit XYZInput(const std::string& filename) : filename_(filename)
  {
    input_.open(filename);
    if (!input_.is_open()) {
      fail("Failed to open dataset");
    }
  }

  bool read(Dataset& data, const Parameters& para)
  {
    std::string line;
    std::vector<std::string> tokens;
    while (std::getline(input_, line)) {
      ++line_;
      tokens = get_tokens(line);
      if (!tokens.empty()) {
        break;
      }
    }
    if (tokens.empty()) {
      return false;
    }
    if (tokens.size() != 1) {
      fail("Expected one atom count");
    }
    const int na = positive_int(tokens[0]);
    const auto fields = header(read_line());
    const int nk = positive_int(field(fields, "nkpoints"));
    const bool has_bands = fields.count("bands") != 0;
    if (has_bands != (fields.count("nbands") != 0)) {
      fail("bands and nbands must be supplied together");
    }
    if (!has_bands && !para.prediction) {
      fail("Training data require reference bands and nbands");
    }
    const int nb = has_bands ? positive_int(field(fields, "nbands")) : 0;
    const long long capacity = static_cast<long long>(na) * para.orbitals_per_atom;
    if (capacity > std::numeric_limits<int>::max()) {
      fail("NeSK band capacity exceeds the supported integer range");
    }
    const int available =
      has_bands ? std::min(nb, static_cast<int>(capacity)) : static_cast<int>(capacity);
    const int band_max = para.prediction && para.band_max == 0 ? available : para.band_max;
    if (
      para.band_min < 0 || band_max <= para.band_min || (has_bands && band_max > nb) ||
      band_max - para.band_min > capacity) {
      fail("band_range exceeds reference or NeSK band capacity");
    }
    auto values = get_tokens(field(fields, "lattice"));
    if (values.size() != 9) {
      fail("Lattice requires nine values");
    }
    for (int i = 0; i < 9; ++i) {
      data.structure_.lattice[i / 3][i % 3] = real(values[i]);
    }
    values = get_tokens(field(fields, "kpoints"));
    if (values.size() != static_cast<std::size_t>(nk) * 3) {
      fail("kpoints requires 3 * nkpoints values");
    }
    data.kpoints_.resize(nk);
    for (int k = 0; k < nk; ++k) {
      for (int d = 0; d < 3; ++d) {
        data.kpoints_[k][d] = real(values[3 * static_cast<std::size_t>(k) + d]);
      }
    }
    if (has_bands) {
      values = get_tokens(field(fields, "bands"));
      if (values.size() != static_cast<std::size_t>(nk) * nb) {
        fail("bands requires nkpoints * nbands values");
      }
      data.bands_.assign(nk, std::vector<double>(band_max - para.band_min));
      for (int k = 0; k < nk; ++k) {
        for (int n = 0; n < nb; ++n) {
          const double value = real(values[static_cast<std::size_t>(k) * nb + n]);
          if (n >= para.band_min && n < band_max) {
            data.bands_[k][n - para.band_min] = value;
          }
        }
      }
    }
    const auto pbc = fields.find("pbc");
    if (pbc != fields.end()) {
      values = get_tokens(pbc->second);
      if (values.size() != 3) {
        fail("pbc requires three true values");
      }
      for (auto value : values) {
        lower(value);
        if (value != "t" && value != "true" && value != "1") {
          fail("NeSK requires periodicity in all three lattice directions");
        }
      }
    }
    std::string properties = field(fields, "properties");
    std::replace(properties.begin(), properties.end(), ':', ' ');
    values = get_tokens(properties);
    if (values.size() % 3 != 0) {
      fail("Invalid Properties declaration");
    }
    int columns = 0, species = -1, position = -1;
    for (std::size_t i = 0; i < values.size(); i += 3) {
      const int count = positive_int(values[i + 2]);
      if (count > std::numeric_limits<int>::max() - columns) {
        fail("Too many Properties columns");
      }
      if (values[i] == "species") {
        if (species >= 0 || values[i + 1] != "S" || count != 1) {
          fail("Expected species:S:1 once");
        }
        species = columns;
      } else if (values[i] == "pos") {
        if (position >= 0 || values[i + 1] != "R" || count != 3) {
          fail("Expected pos:R:3 once");
        }
        position = columns;
      }
      columns += count;
    }
    if (species < 0 || position < 0) {
      fail("Properties must include species:S:1 and pos:R:3");
    }
    data.structure_.num_atoms = na;
    for (int i = 0; i < na; ++i) {
      tokens = get_tokens(read_line());
      if (tokens.size() != static_cast<std::size_t>(columns)) {
        fail("Atom row does not match Properties");
      }
      const auto& symbol = tokens[species];
      const auto type = std::find(para.elements.begin(), para.elements.end(), symbol);
      if (type == para.elements.end()) {
        fail("Unknown element '" + symbol + "'; it is not listed by type");
      }
      Dataset::Atom atom;
      atom.type = static_cast<int>(type - para.elements.begin());
      for (int d = 0; d < 3; ++d) {
        atom.position[d] = real(tokens[position + d]);
      }
      data.structure_.atoms.push_back(atom);
    }
    return true;
  }

private:
  void fail(const std::string& message) const
  {
    PRINT_INPUT_ERROR((message + " at " + filename_ + ":" + std::to_string(line_) + ".").c_str());
  }

  std::string read_line()
  {
    std::string line;
    ++line_;
    if (!std::getline(input_, line)) {
      fail("Unexpected end of XYZ frame");
    }
    return line;
  }

  int positive_int(const std::string& token) const
  {
    std::istringstream input(token);
    int value = 0;
    if (!(input >> value) || input.peek() != std::char_traits<char>::eof() || value <= 0) {
      fail("Expected positive integer, got '" + token + "'");
    }
    return value;
  }

  double real(const std::string& token) const
  {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(value)) {
      fail("Invalid number '" + token + "'");
    }
    return value;
  }

  static void lower(std::string& text)
  {
    for (char& c : text) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }

  std::map<std::string, std::string> header(const std::string& line) const
  {
    std::istringstream input(line);
    std::map<std::string, std::string> fields;
    std::string key, value;
    while (std::getline(input >> std::ws, key, '=')) {
      const auto tokens = get_tokens(key);
      if (tokens.size() != 1 || input.eof()) {
        fail("Expected key=value in XYZ header");
      }
      key = tokens[0];
      input >> std::ws;
      if (input.peek() == '\"' || input.peek() == '\'') {
        const char quote = static_cast<char>(input.get());
        if (
          !std::getline(input, value, quote) || input.eof() ||
          (input.peek() != std::char_traits<char>::eof() &&
           !std::isspace(static_cast<unsigned char>(input.peek())))) {
          fail("Unclosed or misplaced quote in XYZ header");
        }
      } else if (!(input >> value)) {
        fail("Missing XYZ header value");
      }
      lower(key);
      if (!fields.emplace(key, value).second) {
        fail("Duplicate XYZ header key '" + key + "'");
      }
    }
    return fields;
  }

  const std::string&
  field(const std::map<std::string, std::string>& fields, const std::string& key) const
  {
    const auto entry = fields.find(key);
    if (entry == fields.end()) {
      fail("Missing XYZ header key '" + key + "'");
    }
    return entry->second;
  }

  std::string filename_;
  std::ifstream input_;
  int line_ = 0;
};

double determinant(const std::array<std::array<double, 3>, 3>& a)
{
  return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
         a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
         a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
}

std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b)
{
  return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}

double norm(const std::array<double, 3>& a)
{
  return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

int image_count(const double height, const double cutoff)
{
  const double count = std::ceil(cutoff / height) + 1.0;
  if (!(height > 0.0) || !std::isfinite(count) || count >= std::numeric_limits<int>::max()) {
    PRINT_INPUT_ERROR("Cell and cutoff require an invalid number of periodic images.");
  }
  return static_cast<int>(count);
}

int image_center(
  const std::array<double, 3>& r,
  const std::array<double, 3>& v,
  const double signed_volume,
  const int count)
{
  const double center = -std::round((r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) / signed_volume);
  if (!std::isfinite(center) || std::abs(center) > std::numeric_limits<int>::max() - count - 1) {
    PRINT_INPUT_ERROR("Atom positions require an invalid periodic image index.");
  }
  return static_cast<int>(center);
}

bool canonical_bond(int i, int j, int sx, int sy, int sz)
{
  if (sx > 0) {
    return true;
  }
  if (sx < 0) {
    return false;
  }
  if (sy > 0) {
    return true;
  }
  if (sy < 0) {
    return false;
  }
  if (sz > 0) {
    return true;
  }
  if (sz < 0) {
    return false;
  }
  return j > i;
}
} // namespace

DatasetCollection::DatasetCollection(const Parameters& para, const std::string& filename)
{
  XYZInput input(filename);
  while (true) {
    Dataset data;
    if (!input.read(data, para)) {
      break;
    }
    if (!structures_.empty() && has_reference() != !data.bands_.empty()) {
      PRINT_INPUT_ERROR(
        (filename + ": frames must consistently include or omit reference bands.").c_str());
    }
    const double volume = std::abs(determinant(data.structure_.lattice));
    if (!std::isfinite(volume) || volume < 1.0e-12) {
      PRINT_INPUT_ERROR(("Invalid lattice in " + filename + ", frame " +
                         std::to_string(structures_.size() + 1) + ".")
                          .c_str());
    }
    if (!para.prediction) {
      data.build_cartesian_kpoints();
    }
    data.build_neighbors(para, volume);
    structures_.push_back(std::move(data));
  }
  if (structures_.empty()) {
    PRINT_INPUT_ERROR(("No XYZ frames in " + filename + ".").c_str());
  }
}

void DatasetCollection::resolve_prediction_band_range(Parameters& para)
{
  if (!para.prediction || para.band_max != 0) {
    return;
  }
  int count = std::numeric_limits<int>::max();
  for (const auto& data : structures_) {
    const int available = data.bands_.empty() ? data.structure_.num_atoms * para.orbitals_per_atom
                                              : static_cast<int>(data.bands_.front().size());
    count = std::min(count, available);
  }
  para.resolve_prediction_band_count(count);
  for (auto& data : structures_) {
    for (auto& bands : data.bands_) {
      bands.resize(count);
    }
  }
}

void Dataset::build_cartesian_kpoints()
{
  constexpr double two_pi = 6.2831853071795864769;
  const auto& a1 = structure_.lattice[0];
  const auto& a2 = structure_.lattice[1];
  const auto& a3 = structure_.lattice[2];
  const auto c23 = cross(a2, a3);
  const auto c31 = cross(a3, a1);
  const auto c12 = cross(a1, a2);
  const double signed_volume = a1[0] * c23[0] + a1[1] * c23[1] + a1[2] * c23[2];

  std::array<std::array<double, 3>, 3> b{};
  for (int d = 0; d < 3; ++d) {
    b[0][d] = two_pi * c23[d] / signed_volume;
    b[1][d] = two_pi * c31[d] / signed_volume;
    b[2][d] = two_pi * c12[d] / signed_volume;
  }

  kpoints_cart_.resize(kpoints_.size());
  for (std::size_t ik = 0; ik < kpoints_.size(); ++ik) {
    for (int d = 0; d < 3; ++d) {
      kpoints_cart_[ik][d] =
        kpoints_[ik][0] * b[0][d] + kpoints_[ik][1] * b[1][d] + kpoints_[ik][2] * b[2][d];
    }
  }
}

void Dataset::build_neighbors(const Parameters& para, const double volume)
{
  neighbors_radial_.clear();
  neighbors_angular_.clear();
  hopping_bonds_.clear();

  const auto& a = structure_.lattice[0];
  const auto& b = structure_.lattice[1];
  const auto& c = structure_.lattice[2];

  const auto bc = cross(b, c);
  const auto ca = cross(c, a);
  const auto ab = cross(a, b);
  const double signed_volume = determinant(structure_.lattice);
  const double h_a = volume / norm(bc);
  const double h_b = volume / norm(ca);
  const double h_c = volume / norm(ab);

  const int na = image_count(h_a, para.rc_radial);
  const int nb = image_count(h_b, para.rc_radial);
  const int nc = image_count(h_c, para.rc_radial);

  const double rc_radial2 = para.rc_radial * para.rc_radial;
  const double rc_angular2 = para.rc_angular * para.rc_angular;
  const double rc_hopping2 = para.rc_hopping * para.rc_hopping;
  const double tiny = 1.0e-20;

  for (int i = 0; i < structure_.num_atoms; ++i) {
    const auto& ri = structure_.atoms[i].position;
    for (int j = 0; j < structure_.num_atoms; ++j) {
      const auto& rj = structure_.atoms[j].position;
      const std::array<double, 3> r12 = {{rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]}};
      const int mx = image_center(r12, bc, signed_volume, na);
      const int my = image_center(r12, ca, signed_volume, nb);
      const int mz = image_center(r12, ab, signed_volume, nc);
      for (int sx = mx - na; sx <= mx + na; ++sx) {
        for (int sy = my - nb; sy <= my + nb; ++sy) {
          for (int sz = mz - nc; sz <= mz + nc; ++sz) {
            if (i == j && sx == 0 && sy == 0 && sz == 0) {
              continue;
            }

            const double dx = rj[0] + sx * a[0] + sy * b[0] + sz * c[0] - ri[0];
            const double dy = rj[1] + sx * a[1] + sy * b[1] + sz * c[1] - ri[1];
            const double dz = rj[2] + sx * a[2] + sy * b[2] + sz * c[2] - ri[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < tiny || !(r2 < rc_radial2)) {
              continue;
            }

            const Neighbor neighbor{i, j, sx, sy, sz, dx, dy, dz, std::sqrt(r2)};
            neighbors_radial_.push_back(neighbor);
            if (r2 < rc_angular2) {
              neighbors_angular_.push_back(neighbor);
            }
            if (r2 < rc_hopping2 && canonical_bond(i, j, sx, sy, sz)) {
              hopping_bonds_.push_back(neighbor);
            }
          }
        }
      }
    }
  }
}

void DatasetCollection::print_summary(const char* title) const
{
  std::size_t total_atoms = 0, total_kpoints = 0;
  for (const auto& data : structures_) {
    total_atoms += data.structure_.num_atoms;
    total_kpoints += data.kpoints_.size();
  }
  print_line_1();
  printf("%s\n", title);
  print_line_2();
  printf("Number of structures     = %zu\n", structures_.size());
  printf("Total number of atoms    = %zu\n", total_atoms);
  printf("Total number of k-points = %zu\n", total_kpoints);
}

DatasetCollection::Batch::Batch(const Parameters& para, const DatasetCollection& dataset)
  : structure_rng_(static_cast<unsigned int>(para.seed) ^ 0x6a09e667U)
{
  if (para.prediction) {
    return;
  }
  const int num_structures = dataset.size();
  if (num_structures == 0 || para.k_batch <= 0) {
    PRINT_INPUT_ERROR("Batch requires data and a positive batch size.");
  }
  structure_permutation_.resize(num_structures);
  std::iota(structure_permutation_.begin(), structure_permutation_.end(), 0);
  std::shuffle(structure_permutation_.begin(), structure_permutation_.end(), structure_rng_);

  k_permutations_.resize(num_structures);
  k_cursors_.assign(num_structures, 0);
  k_indices_.resize(num_structures);
  k_rngs_.reserve(num_structures);

  for (int s = 0; s < num_structures; ++s) {
    const int nk = static_cast<int>(dataset[s].kpoints_.size());
    if (nk <= 0) {
      PRINT_INPUT_ERROR("Every dataset structure requires at least one k-point.");
    }

    auto& permutation = k_permutations_[s];
    permutation.resize(nk);
    std::iota(permutation.begin(), permutation.end(), 0);

    const unsigned int k_seed =
      static_cast<unsigned int>(para.seed) + static_cast<unsigned int>(s) * 0x9e3779b9U;
    k_rngs_.emplace_back(k_seed);
    std::shuffle(permutation.begin(), permutation.end(), k_rngs_.back());

    k_indices_[s].resize(std::min(para.k_batch, nk));
  }
}

int DatasetCollection::Batch::next()
{
  const int s = structure_permutation_[structure_cursor_++];
  if (structure_cursor_ == structure_permutation_.size()) {
    structure_cursor_ = 0;
    std::shuffle(structure_permutation_.begin(), structure_permutation_.end(), structure_rng_);
  }
  draw_batch(
    k_permutations_[s],
    k_cursors_[s],
    static_cast<int>(k_indices_[s].size()),
    k_rngs_[s],
    k_indices_[s]);
  return s;
}

int DatasetCollection::Batch::estimated_steps_per_epoch() const
{
  double total_k = 0.0;
  double mean_k_batch = 0.0;
  for (std::size_t s = 0; s < k_permutations_.size(); ++s) {
    total_k += static_cast<double>(k_permutations_[s].size());
    mean_k_batch += static_cast<double>(k_indices_[s].size());
  }
  mean_k_batch /= static_cast<double>(k_permutations_.size());
  return std::max(1, static_cast<int>(std::ceil(total_k / mean_k_batch)));
}
