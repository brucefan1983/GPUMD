#pragma once
#include "multigpu.cuh"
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

  static const int* group_ids(const Group& group, int label)
  {
    return group.cpu_size[label] ? group.contents.data() + group.cpu_size_sum[label] : nullptr;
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
  void reduce_sum(GPU_Vector<double>* partial, double* totals, size_t width) const
  {
    if (multi_)
      multi_->reduce_sum(partial, totals, width);
    else if (global_->number_of_atoms) {
      if (stream_)
        CHECK(gpuStreamSynchronize(stream_));
      partial[0].copy_to_host(totals, width);
    } else
      std::fill_n(totals, width, 0.0);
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

inline Local_Atom_Range local_atoms(MultiGPU* multi, Atom& global, gpuStream_t stream = nullptr)
{
  return {multi, &global, stream};
}

inline Local_Atom_Range local_atoms(MultiGPU* multi) { return {multi, nullptr, nullptr}; }
