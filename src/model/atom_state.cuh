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
#include "local_atoms.cuh"
template <typename T, bool component_major = false>
class Atom_State
{
public:
  void initialize(Local_Atom_Range atoms, size_t width = 1)
  {
    initialize(atoms.number_of_atoms(), width);
  }
  void initialize(int count, size_t width = 1)
  {
    width_ = width;
    fields_.resize(1);
    if (fields_[0].size() != width * count)
      fields_[0].resize_reuse(width * count);
  }
  void gather(std::vector<T>& values)
  {
    if (width_ != 1)
      PRINT_INPUT_ERROR("Expected one scalar per atom.");
    values.resize(fields_[0].size());
    fields_[0].copy_to_host(values.data());
  }
  void scatter(const std::vector<T>& values)
  {
    if (width_ != 1 || values.size() != fields_[0].size())
      PRINT_INPUT_ERROR("Atom state size mismatch.");
    fields_[0].copy_from_host(values.data(), values.size());
  }
  void update() {}
  void initialize_group(Local_Atom_Range, const Group& group, int label, int)
  {
    initialize(group.cpu_size[label]);
  }
  int global_id(int, int i) const { return i; }
  Local_Atom_Range get_local_atoms(Atom& atom) const { return make_atom_range(atom); }
  std::vector<GPU_Vector<T>>& fields() { return fields_; }
  GPU_Vector<T>& field(const Local_Atoms& local_atoms) { return fields_[local_atoms.index]; }
  T* data(int index) { return fields_[index].data(); }

private:
  size_t width_ = 1;
  std::vector<GPU_Vector<T>> fields_;
};
