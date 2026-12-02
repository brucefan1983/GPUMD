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
Read fixed-topology molecular parameters and atom assignments.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "input.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <utility>

namespace
{

class Records
{
public:
  explicit Records(const char* filename) : filename_(filename), input_(filename)
  {
    if (!input_) {
      fail("cannot open file");
    }
  }

  void fail(const std::string& reason) const
  {
    PRINT_INPUT_ERROR((filename_ + ":" + std::to_string(line_number_) + ": " + reason).c_str());
  }

  bool next()
  {
    std::string line;
    while (std::getline(input_, line)) {
      ++line_number_;
      fields_ = get_tokens_without_comments(line);
      if (!fields_.empty()) {
        return true;
      }
    }
    ++line_number_;
    if (input_.bad()) {
      fail("error reading file");
    }
    return false;
  }

  void row(size_t count, const char* format)
  {
    if (!next() || fields_.size() != count) {
      fail(std::string("expected ") + format);
    }
  }

  int count(const char* keyword)
  {
    row(2, keyword);
    if (fields_[0] != keyword) {
      fail(std::string("expected section ") + keyword);
    }
    return integer(1);
  }

  int integer(size_t column) const
  {
    // Interpret numbered records as decimal, including entries with leading zeros.
    const std::string& token = fields_[column];
    const size_t first = token.find_first_not_of('0');
    int value = 0;
    if (
      token.find_first_not_of("0123456789") != std::string::npos ||
      (first != std::string::npos && !is_valid_int(token.c_str() + first, &value))) {
      fail("expected a nonnegative integer, found '" + token + "'");
    }
    return value;
  }

  double real(size_t column) const
  {
    double value;
    if (!is_valid_real(fields_[column], &value)) {
      fail("expected a finite number, found '" + fields_[column] + "'");
    }
    return value;
  }

  float as_float(double value, const char* field) const
  {
    if (!(std::abs(value) <= std::numeric_limits<float>::max())) {
      fail(std::string(field) + " exceeds the single-precision range");
    }
    const float result = static_cast<float>(value);
    if (result == 0.0f && value != 0.0) {
      fail(std::string(field) + " is too small to represent in single precision");
    }
    return result;
  }

  int section_count(std::set<std::string>& seen) const
  {
    if (fields_.size() != 2) {
      fail("expected a section name and count");
    }
    if (!seen.insert(fields_[0]).second) {
      fail("unexpected repeated section '" + fields_[0] + "'");
    }
    return integer(1);
  }

  std::vector<std::string> fields_;

private:
  std::string filename_;
  std::ifstream input_;
  size_t line_number_ = 0;
};

void read_harmonic_types(Records& file, int count, bool is_angle, MolecularInput& data)
{
  const char* format = is_angle ? "<angle type ID> <force constant> <equilibrium angle in degrees>"
                                : "<bond type ID> <force constant> <equilibrium length>";
  struct HarmonicType {
    float k_, equilibrium_, pi_minus_theta0_;
  };
  std::map<int, HarmonicType> parameters;
  for (int t = 0; t < count; ++t) {
    file.row(3, format);
    const int id = file.integer(0);
    const double k = file.real(1);
    const double equilibrium = file.real(2);
    if (k < 0.0) {
      file.fail("harmonic force constant must be nonnegative");
    }
    HarmonicType parameter = {};
    parameter.k_ = file.as_float(k, "harmonic force constant");
    if (is_angle) {
      if (equilibrium < 0.0 || equilibrium > 180.0) {
        file.fail("equilibrium angle must lie in [0, 180] degrees");
      }
      const double radians_per_degree = std::acos(-1.0) / 180.0;
      parameter.equilibrium_ = file.as_float(equilibrium * radians_per_degree, "equilibrium angle");
      // Convert the supplement independently so near-straight equilibria retain their precision.
      parameter.pi_minus_theta0_ =
        file.as_float((180.0 - equilibrium) * radians_per_degree, "equilibrium angle supplement");
    } else {
      if (equilibrium <= 0.0) {
        file.fail("bond equilibrium length must be positive");
      }
      parameter.equilibrium_ = file.as_float(equilibrium, "bond equilibrium length");
    }
    if (id >= count || !parameters.emplace(id, parameter).second) {
      file.fail(
        is_angle ? "invalid or duplicate angle type ID" : "invalid or duplicate bond type ID");
    }
  }
  auto& constants = is_angle ? data.angle_k_ : data.bond_k_;
  auto& equilibria = is_angle ? data.angle_theta0_ : data.bond_r0_;
  for (const auto& parameter : parameters) {
    constants.push_back(parameter.second.k_);
    equilibria.push_back(parameter.second.equilibrium_);
    if (is_angle) {
      data.angle_pi_minus_theta0_.push_back(parameter.second.pi_minus_theta0_);
    }
  }
}

void read_dihedral_types(Records& file, int count, MolecularInput& data)
{
  std::map<int, MolecularDihedralType> types;
  for (int t = 0; t < count; ++t) {
    file.row(4, "<dihedral type ID> <amplitude> <multiplicity> <phase in degrees>");
    const int id = file.integer(0);
    const double k = file.real(1);
    const int multiplicity = file.integer(2);
    const double phase = std::remainder(file.real(3), 360.0) / 180.0;
    if (k < 0.0 || multiplicity == 0) {
      file.fail("dihedral amplitude must be nonnegative and multiplicity must be positive");
    }
    const MolecularDihedralType type = {
      file.as_float(k, "dihedral amplitude"), multiplicity, phase};
    if (id >= count || !types.emplace(id, type).second) {
      file.fail("invalid or duplicate dihedral type ID");
    }
  }
  for (const auto& entry : types) {
    data.dihedral_types_.push_back(entry.second);
  }
}

void read_improper_types(Records& file, int count, MolecularInput& data)
{
  std::map<int, MolecularImproperType> types;
  for (int t = 0; t < count; ++t) {
    file.row(3, "<improper type ID> <force constant> <equilibrium angle in degrees>");
    const int id = file.integer(0);
    const double k = file.real(1), equilibrium = file.real(2);
    if (k < 0.0) {
      file.fail("improper force constant must be nonnegative");
    }
    if (equilibrium < -180.0 || equilibrium > 180.0) {
      file.fail("improper equilibrium angle must lie in [-180, 180] degrees");
    }
    const MolecularImproperType type = {
      file.as_float(k, "improper force constant"), equilibrium / 180.0};
    if (id >= count || !types.emplace(id, type).second) {
      file.fail("invalid or duplicate improper type ID");
    }
  }
  for (const auto& entry : types) {
    data.improper_types_.push_back(entry.second);
  }
}

std::vector<std::string> read_forcefield(const char* filename, MolecularInput& data)
{
  Records file(filename);
  if (
    !file.next() || file.fields_.size() < 3 || file.fields_[0] != "molecular" ||
    static_cast<size_t>(file.integer(1)) != file.fields_.size() - 2) {
    file.fail("expected molecular <element count> <element symbols>");
  }
  const std::set<std::string> elements(file.fields_.begin() + 2, file.fields_.end());
  if (elements.size() != file.fields_.size() - 2) {
    file.fail("duplicate element in molecular header");
  }

  file.row(2, "cutoff <distance>");
  if (
    file.fields_[0] != "cutoff" || (data.cutoff_ = file.real(1)) <= 0.0 ||
    !std::isfinite(data.cutoff_ * data.cutoff_) || data.cutoff_ * data.cutoff_ == 0.0) {
    file.fail("cutoff must be positive with a representable squared distance");
  }
  file.as_float(data.cutoff_ * data.cutoff_, "squared LJ cutoff");
  data.num_types_ = file.count("types");
  if (data.num_types_ == 0 || data.num_types_ > std::numeric_limits<int>::max() / data.num_types_) {
    file.fail("the LJ type table must fit in the kernel index range");
  }
  std::vector<std::string> symbols(data.num_types_);
  for (int t = 0; t < data.num_types_; ++t) {
    file.row(2, "<type ID> <element>");
    const int id = file.integer(0);
    if (id >= data.num_types_ || !symbols[id].empty() || !elements.count(file.fields_[1])) {
      file.fail("invalid or duplicate type ID, or element missing from molecular header");
    }
    symbols[id] = file.fields_[1];
  }

  const int count = file.count("pairs");
  if (count != static_cast<long long>(data.num_types_) * (data.num_types_ + 1) / 2) {
    file.fail("pairs must contain every upper-triangular type pair exactly once");
  }
  const int table_size = data.num_types_ * data.num_types_;
  data.c6_.assign(table_size, -1.0f);
  data.c12_.resize(table_size);
  for (int pair = 0; pair < count; ++pair) {
    file.row(4, "<type i> <type j> <sigma> <epsilon>");
    const int i = file.integer(0);
    const int j = file.integer(1);
    if (i > j || j >= data.num_types_) {
      file.fail("type pair must satisfy 0 <= i <= j < type count");
    }
    const int ij = i * data.num_types_ + j;
    const int ji = j * data.num_types_ + i;
    if (data.c6_[ij] >= 0.0f) {
      file.fail("duplicate LJ type pair");
    }
    const double sigma = file.real(2);
    const double epsilon = file.real(3);
    if (sigma < 0.0 || epsilon < 0.0 || (epsilon > 0.0 && sigma == 0.0)) {
      file.fail("sigma and epsilon must be nonnegative; positive epsilon requires positive sigma");
    }
    double c6 = 0.0;
    double c12 = 0.0;
    if (epsilon > 0.0) {
      const double s2 = sigma * sigma;
      const double s6 = s2 * s2 * s2;
      c6 = 4.0 * epsilon * s6;
      c12 = c6 * s6;
      if (!std::isfinite(c6) || !std::isfinite(c12) || c6 == 0.0 || c12 == 0.0) {
        file.fail("LJ coefficients are outside the representable range");
      }
    }
    data.c6_[ij] = data.c6_[ji] = file.as_float(c6, "LJ C6 coefficient");
    data.c12_[ij] = data.c12_[ji] = file.as_float(c12, "LJ C12 coefficient");
  }
  std::set<std::string> seen;
  while (file.next()) {
    if (file.fields_[0] == "pppm") {
      if (file.fields_.size() != 2 || data.pppm_spacing_ != 0.0) {
        file.fail("expected one pppm <mesh spacing> record");
      }
      data.pppm_spacing_ = file.real(1);
      if (data.pppm_spacing_ < 0.2 || data.pppm_spacing_ > 2.0) {
        file.fail("PPPM mesh spacing must be between 0.2 and 2.0 angstroms");
      }
      continue;
    }
    const int entries = file.section_count(seen);
    if (file.fields_[0] == "dihedral_types") {
      read_dihedral_types(file, entries, data);
    } else if (file.fields_[0] == "improper_types") {
      read_improper_types(file, entries, data);
    } else if (file.fields_[0] == "angle_types" || file.fields_[0] == "bond_types") {
      read_harmonic_types(file, entries, file.fields_[0] == "angle_types", data);
    } else {
      file.fail("unexpected force-field section '" + file.fields_[0] + "'");
    }
  }
  return symbols;
}

template <typename T>
void store_pairs(
  int n,
  const std::map<std::pair<int, int>, T>& pairs,
  std::vector<int>& offsets,
  std::vector<int>& partners,
  std::vector<T>& values)
{
  offsets.resize(static_cast<size_t>(n) + 1, 0);
  for (const auto& pair : pairs) {
    ++offsets[pair.first.first + 1];
    ++offsets[pair.first.second + 1];
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  partners.resize(2 * pairs.size());
  values.resize(partners.size());
  std::vector<int> next = offsets;
  // Ordered (i,j), i<j: each row receives its smaller partners first, then its larger partners.
  for (const auto& pair : pairs) {
    const int i = pair.first.first;
    const int j = pair.first.second;
    const int ij = next[i]++;
    const int ji = next[j]++;
    partners[ij] = j;
    partners[ji] = i;
    values[ij] = values[ji] = pair.second;
  }
}

std::pair<int, int> atom_pair(Records& file, int n)
{
  const int i = file.integer(0);
  const int j = file.integer(1);
  if (i >= n || j >= n || i == j) {
    file.fail("expected two distinct atom IDs from model.xyz");
  }
  return std::minmax(i, j);
}

void read_special_pairs(Records& file, int n, int count, MolecularInput& data)
{
  std::map<std::pair<int, int>, std::pair<float, float>> pairs;
  for (int p = 0; p < count; ++p) {
    file.row(4, "<atom i> <atom j> <LJ weight> <Coulomb weight>");
    const auto pair = atom_pair(file, n);
    const double lj = file.real(2);
    const double coulomb = file.real(3);
    if (lj < 0.0 || lj > 1.0 || coulomb < 0.0 || coulomb > 1.0) {
      file.fail("special pair weights must lie in [0, 1]");
    }
    if (!pairs
           .emplace(
             pair,
             std::make_pair(
               file.as_float(lj, "special LJ weight"),
               file.as_float(coulomb, "special Coulomb weight")))
           .second) {
      file.fail("duplicate special pair");
    }
  }
  std::vector<std::pair<float, float>> weights;
  store_pairs(n, pairs, data.offsets_, data.partners_, weights);
  for (const auto& weight : weights) {
    data.lj_weights_.push_back(weight.first);
    data.coulomb_weights_.push_back(weight.second);
  }
}

void read_bonds(Records& file, int n, int count, MolecularInput& data)
{
  if (count == 0) {
    return;
  }
  if (data.bond_k_.empty()) {
    file.fail("bonds require bond_types in the force-field file");
  }
  std::map<std::pair<int, int>, int> pairs;
  for (int p = 0; p < count; ++p) {
    file.row(3, "<atom i> <atom j> <bond type ID>");
    const auto pair = atom_pair(file, n);
    const int type = file.integer(2);
    if (static_cast<size_t>(type) >= data.bond_k_.size()) {
      file.fail("bond type ID is out of range");
    }
    if (!pairs.emplace(pair, type).second) {
      file.fail("duplicate bond");
    }
  }
  store_pairs(n, pairs, data.bond_offsets_, data.bond_partners_, data.bond_types_);
}

void read_angles(Records& file, int n, int count, MolecularInput& data)
{
  if (count == 0) {
    return;
  }
  const long long pairs_per_center = static_cast<long long>(n - 1) * (n - 2) / 2;
  // Compare ceil(count / n) to avoid overflowing the number of possible triplets.
  if (
    count > std::numeric_limits<int>::max() / 3 ||
    (static_cast<long long>(count) + n - 1) / n > pairs_per_center) {
    file.fail("angle count exceeds the number of possible or indexable angles");
  }
  if (data.angle_k_.empty()) {
    file.fail("angles require angle_types in the force-field file");
  }
  std::set<std::array<int, 3>> seen;
  data.angle_offsets_.resize(static_cast<size_t>(n) + 1, 0);
  for (int a = 0; a < count; ++a) {
    file.row(4, "<atom i> <central atom j> <atom k> <angle type ID>");
    const MolecularAngle angle = {
      file.integer(0), file.integer(1), file.integer(2), file.integer(3)};
    if (
      angle.first_ >= n || angle.center_ >= n || angle.last_ >= n ||
      angle.first_ == angle.center_ || angle.last_ == angle.center_ ||
      angle.first_ == angle.last_) {
      file.fail("angle requires three distinct atom IDs from model.xyz");
    }
    if (static_cast<size_t>(angle.type_) >= data.angle_k_.size()) {
      file.fail("angle type ID is out of range");
    }
    const std::array<int, 3> key = {
      std::min(angle.first_, angle.last_), angle.center_, std::max(angle.first_, angle.last_)};
    if (!seen.insert(key).second) {
      file.fail("duplicate angle");
    }
    data.angles_.push_back(angle);
    ++data.angle_offsets_[angle.first_ + 1];
    ++data.angle_offsets_[angle.center_ + 1];
    ++data.angle_offsets_[angle.last_ + 1];
  }
  std::partial_sum(
    data.angle_offsets_.begin(), data.angle_offsets_.end(), data.angle_offsets_.begin());
  data.angle_indices_.resize(3 * count);
  std::vector<int> next = data.angle_offsets_;
  for (int a = 0; a < count; ++a) {
    const MolecularAngle& angle = data.angles_[a];
    data.angle_indices_[next[angle.first_]++] = a;
    data.angle_indices_[next[angle.center_]++] = a;
    data.angle_indices_[next[angle.last_]++] = a;
  }
}

void read_dihedrals(Records& file, int n, int count, bool improper, MolecularInput& data)
{
  if (count == 0) {
    return;
  }
  const std::string kind = improper ? "improper" : "dihedral";
  const size_t num_types = improper ? data.improper_types_.size() : data.dihedral_types_.size();
  auto& terms = improper ? data.impropers_ : data.dihedrals_;
  auto& offsets = improper ? data.improper_offsets_ : data.dihedral_offsets_;
  auto& indices = improper ? data.improper_indices_ : data.dihedral_indices_;
  if (count > std::numeric_limits<int>::max() / 4) {
    file.fail(kind + " count exceeds the kernel index range");
  }
  if (num_types == 0) {
    file.fail(kind + "s require " + kind + "_types in the force-field file");
  }
  std::set<std::array<int, 5>> seen;
  offsets.resize(static_cast<size_t>(n) + 1, 0);
  for (int t = 0; t < count; ++t) {
    file.row(
      5,
      improper ? "<atom i> <atom j> <atom k> <atom l> <improper type ID>"
               : "<atom i> <atom j> <atom k> <atom l> <dihedral type ID>");
    MolecularDihedral term = {
      {file.integer(0), file.integer(1), file.integer(2), file.integer(3)}, file.integer(4)};
    for (int k = 0; k < 4; ++k) {
      const int id = term.atoms_[k];
      if (id >= n || std::find(term.atoms_, term.atoms_ + k, id) != term.atoms_ + k) {
        file.fail(kind + " requires four distinct atom IDs from model.xyz");
      }
      ++offsets[id + 1];
    }
    if (static_cast<size_t>(term.type_) >= num_types) {
      file.fail(kind + " type ID is out of range");
    }
    if (!improper && term.atoms_[0] > term.atoms_[3]) {
      std::reverse(term.atoms_, term.atoms_ + 4);
    }
    if (!seen.insert({term.atoms_[0], term.atoms_[1], term.atoms_[2], term.atoms_[3], term.type_})
           .second) {
      file.fail("duplicate " + kind + " term");
    }
    terms.push_back(term);
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  std::vector<int> next = offsets;
  indices.resize(4 * count);
  for (int t = 0; t < count; ++t) {
    for (int k = 0; k < 4; ++k) {
      indices[next[terms[t].atoms_[k]]++] = 4 * t + k;
    }
  }
}

void read_topology_sections(Records& file, int n, MolecularInput& data)
{
  std::set<std::string> seen;
  while (file.next()) {
    const int count = file.section_count(seen);
    if (file.fields_[0] == "angles") {
      read_angles(file, n, count, data);
    } else if (file.fields_[0] == "dihedrals" || file.fields_[0] == "impropers") {
      read_dihedrals(file, n, count, file.fields_[0] == "impropers", data);
    } else if (file.fields_[0] == "bonds" || file.fields_[0] == "special_pairs") {
      if (
        count > std::numeric_limits<int>::max() / 2 ||
        count > static_cast<long long>(n) * (n - 1) / 2) {
        file.fail("pair count exceeds the number of possible or indexable pairs");
      }
      if (file.fields_[0] == "bonds") {
        read_bonds(file, n, count, data);
      } else {
        read_special_pairs(file, n, count, data);
      }
    } else {
      file.fail("unexpected topology section '" + file.fields_[0] + "'");
    }
  }
}

} // namespace

MolecularInput read_molecular_input(
  const char* forcefield,
  const char* topology,
  const int number_of_atoms,
  const std::vector<std::string>& atom_symbols)
{
  MolecularInput data;
  const std::vector<std::string> symbols = read_forcefield(forcefield, data);
  Records file(topology);
  const int n = file.count("atoms");
  if (n == 0 || n != number_of_atoms || static_cast<size_t>(n) != atom_symbols.size()) {
    file.fail("atom count must match model.xyz");
  }
  data.types_.resize(n);
  data.charges_.resize(n);
  long double total_charge = 0.0L, absolute_charge = 0.0L;
  for (int i = 0; i < n; ++i) {
    file.row(2, "<force-field type ID> <charge>");
    const int type = file.integer(0);
    if (type >= data.num_types_ || symbols[type] != atom_symbols[i]) {
      file.fail("force-field type does not match atom " + std::to_string(i) + " in model.xyz");
    }
    const double charge = file.real(1);
    data.charges_[i] = file.as_float(charge, "atomic charge");
    total_charge += charge;
    absolute_charge += std::abs(charge);
    data.types_[i] = type;
  }
  if (std::abs(total_charge) > 1.e-10L * absolute_charge) {
    file.fail("fixed-charge Ewald requires an electrically neutral cell");
  }
  read_topology_sections(file, n, data);
  return data;
}
