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
#include "atom.cuh"
#include "group.cuh"
#include <algorithm>
struct Local_Atoms {
  Atom& atom;
  gpuStream_t stream;
  const int* global_id = nullptr;
  int index = 0;
  const Group& group(const Group& group, int = 0) const { return group; }
  const Group& group(const std::vector<Group>& groups, int method) const { return groups[method]; }
  const std::vector<Group>& groups(const std::vector<Group>& groups) const { return groups; }
  std::vector<Group>& groups(std::vector<Group>& groups) const { return groups; }
};
class Local_Atom_Range
{
public:
  Local_Atom_Range(Atom& atom, gpuStream_t stream = nullptr) : atoms_{atom, stream} {}
  Atom& global() const { return atoms_.atom; }
  int number_of_atoms() const { return global().number_of_atoms; }
  int size() const { return 1; }
  const Local_Atoms* begin() const { return &atoms_; }
  const Local_Atoms* end() const { return &atoms_ + 1; }
  void gather(GPU_Vector<double> Atom::* field, std::vector<double>& values) const
  {
    const auto& data = global().*field;
    values.resize(data.size());
    data.copy_to_host(values.data());
  }
  void scatter(GPU_Vector<double> Atom::* field, const std::vector<double>& values) const
  {
    auto& data = global().*field;
    if (data.size() != values.size())
      PRINT_INPUT_ERROR("Atom field size mismatch.");
    data.copy_from_host(values.data());
  }
  void update_unwrapped_position(const Box& box) const { global().update_unwrapped_position(box); }
  void enable_unwrapped_position() const { global().enable_unwrapped_position(); }
  const double* read_partials(
    const GPU_Vector<double>* partial,
    double* values,
    size_t width,
    bool include_empty = false) const
  {
    if (include_empty || number_of_atoms()) {
      if (atoms_.stream)
        CHECK(gpuStreamSynchronize(atoms_.stream));
      partial->copy_to_host(values, width);
    } else
      std::fill_n(values, width, 0.0);
    return values;
  }
  void reduce_sum(
    const GPU_Vector<double>* partial,
    double* values,
    size_t width,
    bool include_empty = false) const
  {
    read_partials(partial, values, width, include_empty);
  }

private:
  Local_Atoms atoms_;
};
inline Local_Atom_Range make_atom_range(Atom& atom, gpuStream_t stream = nullptr)
{
  return {atom, stream};
}
