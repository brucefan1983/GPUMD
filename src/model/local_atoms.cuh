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
#include "multigpu/multigpu.cuh"
#include <algorithm>

struct Local_Atoms {
  gpu_detail::Device_Guard guard;
  Atom& atom;
  gpuStream_t stream;
  const int* global_id;
  int index;

  Local_Atoms(MultiGPU* multi, int p, Atom& global, gpuStream_t default_stream = nullptr)
    : guard(multi ? multi->device_id(p) : 0, multi != nullptr),
      atom(multi ? multi->local_atom(p) : global),
      stream(multi ? multi->stream(p) : default_stream),
      global_id(multi ? multi->partition(p).global_id.data() : nullptr),
      index(p),
      groups_(multi ? &multi->local_group(p) : nullptr)
  {
  }

  Local_Atoms(MultiGPU* multi, int p) : Local_Atoms(multi, p, multi->local_atom(p)) {}

  const Group& group(const Group& global, int method = 0) const
  {
    return groups_ ? (*groups_)[method] : global;
  }
  const Group& group(const std::vector<Group>& global, int method) const
  {
    return groups(global)[method];
  }
  std::vector<Group>& groups() const { return *groups_; }
  const std::vector<Group>& groups(const std::vector<Group>& global) const
  {
    return groups_ ? *groups_ : global;
  }
  std::vector<Group>& groups(std::vector<Group>& global) const
  {
    return groups_ ? *groups_ : global;
  }

private:
  std::vector<Group>* groups_;
};

class Local_Atom_Range
{
public:
  Local_Atom_Range(MultiGPU* multi, Atom* global, gpuStream_t stream)
    : multi_(multi), global_(global), stream_(stream)
  {
  }
  MultiGPU* partitions() const { return multi_; }
  Atom& global() const
  {
    if (!global_)
      PRINT_INPUT_ERROR("Global atoms are unavailable for this local range.");
    return *global_;
  }
  int number_of_atoms() const
  {
    return multi_ ? multi_->number_of_atoms() : global_->number_of_atoms;
  }
  int size() const { return multi_ ? multi_->number_of_partitions() : 1; }
  void gather(GPU_Vector<double> Atom::* field, std::vector<double>& values) const
  {
    if (multi_) {
      multi_->gather(field, values);
      return;
    }
    const auto& data = global().*field;
    values.resize(data.size());
    data.copy_to_host(values.data());
  }
  void scatter(GPU_Vector<double> Atom::* field, const std::vector<double>& values) const
  {
    if (multi_) {
      multi_->scatter(field, values);
      return;
    }
    auto& data = global().*field;
    if (data.size() != values.size())
      PRINT_INPUT_ERROR("Atom field size mismatch.");
    data.copy_from_host(values.data());
  }
  void update_unwrapped_position(const Box& box) const
  {
    if (multi_) {
      multi_->update_unwrapped_position(box);
      return;
    }
    global().update_unwrapped_position(box);
  }
  void enable_unwrapped_position() const
  {
    global().enable_unwrapped_position();
    if (multi_)
      multi_->prepare_images();
  }
  const double* read_partials(
    const GPU_Vector<double>* partial,
    double* single,
    size_t width,
    bool include_empty = false) const
  {
    if (multi_)
      return multi_->read_partials(partial, width, include_empty);
    if (include_empty || global_->number_of_atoms) {
      if (stream_)
        CHECK(gpuStreamSynchronize(stream_));
      partial->copy_to_host(single, width);
    } else
      std::fill_n(single, width, 0.0);
    return single;
  }
  void reduce_sum(
    const GPU_Vector<double>* partial,
    double* totals,
    size_t width,
    bool include_empty = false) const
  {
    if (multi_)
      multi_->reduce_sum(partial, totals, width, include_empty);
    else
      read_partials(partial, totals, width, include_empty);
  }
  Local_Atom_Range begin() const { return *this; }
  Local_Atom_Range end() const
  {
    auto last = *this;
    last.index_ = size();
    return last;
  }
  bool operator!=(const Local_Atom_Range& other) const { return index_ != other.index_; }
  void operator++() { ++index_; }
  Local_Atoms operator*() const
  {
    return Local_Atoms(multi_, index_, global_ ? *global_ : multi_->local_atom(index_), stream_);
  }

private:
  MultiGPU* multi_;
  Atom* global_;
  gpuStream_t stream_;
  int index_ = 0;
};

inline Local_Atom_Range make_atom_range(MultiGPU* multi, Atom& global, gpuStream_t stream = nullptr)
{
  return {multi, &global, stream};
}

inline Local_Atom_Range make_atom_range(MultiGPU* multi) { return {multi, nullptr, nullptr}; }
