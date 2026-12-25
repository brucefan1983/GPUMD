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
  static_assert(
    !component_major || sizeof(T) == 1 || sizeof(T) == 4 || sizeof(T) == 8,
    "Component-major atom state requires 1-, 4- or 8-byte elements.");

public:
  void initialize(Local_Atom_Range atoms, size_t width = 1)
  {
    initialize(atoms.partitions(), atoms.number_of_atoms(), width);
  }

  void initialize(MultiGPU* multi, int n, size_t width = 1)
  {
    if (multi) {
      initialize(*multi, -1, 0, width);
    } else {
      multi_ = nullptr;
      width_ = width;
      layout_.reset();
      fields_.resize(1);
      if (fields_[0].size() != width * n)
        fields_[0].resize_reuse(width * n);
    }
  }

  void initialize(MultiGPU& multi, int group = -1, int method = 0, size_t width = 1)
  {
    if (
      multi_ == &multi && layout_ && layout_->generation == multi.atom_generation() &&
      layout_->label == group && layout_->method == method && width_ == width)
      return;
    multi_ = &multi;
    width_ = width;
    layout_ = multi.atom_layout(group, method);
    fields_.resize(multi.number_of_partitions());
    for (int p = 0; p < multi.number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(multi.device_id(p));
      const size_t size = width * layout_->ids[p].size();
      if (fields_[p].size() != size)
        fields_[p].resize_reuse(size);
    }
  }

  void check_scalar_layout() const
  {
    if (width_ != 1 || (layout_ && layout_->label >= 0))
      PRINT_INPUT_ERROR("Expected one scalar per atom.");
  }

  void gather(std::vector<T>& values)
  {
    check_scalar_layout();
    if (multi_)
      multi_->gather<T>(nullptr, values, fields_.data());
    else {
      values.resize(fields_[0].size());
      fields_[0].copy_to_host(values.data());
    }
  }
  void scatter(const std::vector<T>& values)
  {
    check_scalar_layout();
    if (values.size() != (multi_ ? size_t(multi_->number_of_atoms()) : fields_[0].size()))
      PRINT_INPUT_ERROR("Atom state size mismatch.");
    if (multi_)
      multi_->scatter<T>(nullptr, values, fields_.data());
    else
      fields_[0].copy_from_host(values.data(), values.size());
  }
  void update() { update(multi_); }

  void update(MultiGPU* multi)
  {
    if (multi)
      update(*multi);
  }

  void update(MultiGPU& multi)
  {
    if (!layout_ || layout_->generation == multi.atom_generation())
      return;
    auto next = multi.atom_layout(layout_->label, layout_->method);
    const auto* route = multi.state_routes(*layout_, *next);
    const int count = multi.number_of_partitions();
    const size_t bytes = width_ * sizeof(T);
    for (int p = 0; p < count; ++p) {
      if (!route[p].active)
        continue;
      const size_t size = layout_->ids[p].size();
      if (size * width_ != fields_[p].size())
        PRINT_INPUT_ERROR("Per-atom state has an unexpected size.");
      multi.pack_state(p, route[p], size, bytes, component_major ? width_ : 1, data(p));
    }
    multi.transfer_state(route, next->ids, bytes);
    for (int p = 0; p < count; ++p) {
      if (!route[p].active)
        continue;
      gpu_detail::Device_Guard guard(multi.device_id(p));
      const size_t size = next->ids[p].size();
      fields_[p].resize_reuse(size * width_);
      multi.unpack_state(p, route[p], size, bytes, component_major ? width_ : 1, data(p));
    }
    layout_ = std::move(next);
  }

  void initialize_group(Local_Atom_Range atoms, const Group& group, int label, int method)
  {
    if (atoms.partitions())
      initialize(*atoms.partitions(), label, method);
    else
      initialize(nullptr, group.cpu_size[label]);
  }
  int global_id(int p, int i) const { return layout_ ? layout_->ids[p][i] : i; }
  Local_Atom_Range get_local_atoms(Atom& atom) const { return make_atom_range(multi_, atom); }
  std::vector<GPU_Vector<T>>& fields() { return fields_; }
  GPU_Vector<T>& field(const Local_Atoms& local_atoms) { return fields_[local_atoms.index]; }
  T* data(int p) { return fields_[p].data(); }
  const std::vector<int>& ids(int p) const { return layout_->ids[p]; }

protected:
  MultiGPU* multi_ = nullptr;

private:
  size_t width_ = 1;
  std::shared_ptr<MultiGPU::Atom_Layout> layout_;
  std::vector<GPU_Vector<T>> fields_;
};
