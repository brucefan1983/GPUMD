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

#include "utilities/common.cuh"
#include "xyz_output.cuh"
#include <cstdlib>

void XYZ_Output::begin(
  int rows,
  const std::vector<std::string>& symbols,
  const std::vector<int>& types,
  int precision,
  const int* ids,
  bool packed)
{
  rows_ = rows;
  stride_ = packed ? size_t(rows) : types.size();
  format_ = precision == 9 ? " %.9g" : precision == 16 ? " %.16g" : " %.17g";
  symbols_ = &symbols;
  types_ = types.data();
  ids_ = ids;
  packed_ = packed;
  columns_.clear();
  groups_.clear();
}

void XYZ_Output::add(const double* values, int width)
{
  for (int d = 0; d < width && rows_; ++d)
    columns_.push_back({values + d * stride_, nullptr, Unit::Raw, false});
}

void XYZ_Output::add(const float* values, int width)
{
  for (int d = 0; d < width && rows_; ++d)
    columns_.push_back({nullptr, values + d * stride_, Unit::Raw, false});
}

void XYZ_Output::mass(const double* values)
{
  columns_.push_back({values, nullptr, Unit::Raw, true});
}

void XYZ_Output::velocity(const double* values, bool replica)
{
  const Unit unit = replica ? Unit::ReplicaVelocity : Unit::Velocity;
  for (int d = 0; d < 3 && rows_; ++d)
    columns_.push_back({values + d * stride_, nullptr, unit, false});
}

void XYZ_Output::virial(const double* values, const int* order)
{
  for (int d = 0; d < 9 && rows_; ++d)
    add(values + order[d] * stride_);
}

double XYZ_Output::Column::get(int row, int id) const
{
  const int i = global ? id : row;
  if (scalar)
    return scalar[i];
  if (unit == Unit::Velocity)
    return number[i] * (1.0 / TIME_UNIT_CONVERSION);
  if (unit == Unit::ReplicaVelocity)
    return number[i] / TIME_UNIT_CONVERSION;
  return number[i];
}

void XYZ_Output::write(FILE* file, bool restart)
{
  for (int n = 0; n < rows_; ++n) {
    const int id = ids_ ? ids_[n] : n;
    fprintf(file, "%s", (*symbols_)[types_[id]].c_str());
    for (const auto& column : columns_)
      fprintf(file, format_, column.get(packed_ ? n : id, id));
    for (const int* group : groups_)
      fprintf(file, " %d", group[id]);
    fputs(restart ? " \n" : "\n", file);
  }
  if (fflush(file) || ferror(file)) {
    fprintf(stderr, "Failed to write XYZ data.\n");
    exit(1);
  }
}
