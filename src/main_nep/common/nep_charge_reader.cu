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

#include "main_nep/xyz_reader.cuh"
#include "nep_charge_parameters.cuh"
#include "nep_charge_reader.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_slab.cuh"
#include <algorithm>
#include <cmath>

namespace
{
void check_slab_geometry(const Structure& structure, float cutoff)
{
  if (!is_nep_slab_cell(structure.box_original)) {
    PRINT_INPUT_ERROR("Slab requires in-plane a and b vectors and a positive c vector along z.");
  }
  for (int n = 0; n < structure.num_atom; ++n) {
    if (
      !std::isfinite(structure.x[n]) || !std::isfinite(structure.y[n]) ||
      !std::isfinite(structure.z[n])) {
      PRINT_INPUT_ERROR("Slab positions must be finite.");
    }
  }
  const auto bounds = std::minmax_element(structure.z.begin(), structure.z.end());
  if (!nep_slab_positions_inside(structure.box_original[8], *bounds.first, *bounds.second)) {
    PRINT_INPUT_ERROR("Slab atoms must lie within 0 <= z < Lz.");
  }
  if (!nep_slab_has_vacuum(structure.box_original[8], *bounds.first, *bounds.second, cutoff)) {
    PRINT_INPUT_ERROR("Slab vacuum gap must exceed the maximum cutoff.");
  }
}
} // namespace

void NEP_Charge_Reader::read_structure(const XYZ_Record& record, Structure& structure)
{
  read_nep_boundaries(record, structure, true);
  NEP_Energy_Reader::read_structure(record, structure);
  if (structure.pbc == 3) {
    check_slab_geometry(structure, para_.rc_radial_max);
  }
  labels_.emplace_back();
  auto& label = labels_.back();
  const auto& tokens = record.tokens;
  const auto& xyz_filename = record.filename;
  int line_number = record.comment_line_number;
  // get total charge (optional; default is 0)
  for (const auto& token : tokens) {
    const std::string charge_string = "charge=";
    if (token.substr(0, charge_string.length()) == charge_string) {
      const double charge = get_double_from_token(
        token.substr(charge_string.length(), token.length()), xyz_filename.c_str(), line_number);
      if (structure.pbc == 3 && charge != 0.0) {
        PRINT_INPUT_ERROR("Slab correction requires charge=0.");
      }
      label.charge = charge;
    }
  }

  int bec_offset = record.get_property_offset("bec", 'R', 9);
  label.has_bec = bec_offset >= 0;
  label.bec.resize(structure.num_atom * 9);
  if (label.has_bec) {
    charge_parameters_.has_bec = true;
    for (int na = 0; na < structure.num_atom; ++na) {
      for (int d = 0; d < 9; ++d) {
        label.bec[na * 9 + d] = get_double_from_token(
          record.atoms[na][d + bec_offset], xyz_filename.c_str(), line_number + na + 1);
      }
    }
  }
}

void NEP_Charge_Reader::print_summary(const std::vector<Structure>& structures) const
{
  print_nep_boundaries(structures);
}

const char*
NEP_Charge_Reader::energy_difference_conflict(const Structure& a, const Structure& b) const
{
  const char* conflict = NEP_Energy_Reader::energy_difference_conflict(a, b);
  if (conflict && labels_[a.index_in_file].charge != labels_[b.index_in_file].charge) {
    return "differ only in charge=, for which a qNEP model predicts no meaningful energy "
           "difference.";
  }
  return conflict;
}

void NEP_Charge_Reader::prepare_dataset(Dataset& dataset)
{
  NEP_Energy_Reader::prepare_dataset(dataset);
  charge_data_.create(dataset).construct(dataset, labels_);
}
