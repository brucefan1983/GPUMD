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

#pragma once

#include "force/neighbor.cuh"
#include "integrate/thermo.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_stream.cuh"
#include <algorithm>
#include <memory>
#include <vector>

class Box;
enum class EnsembleType;
class RunInput;

class MultiGPU
{
public:
  static constexpr int max_partitions = 8;

private:
  struct State_Route {
    struct Transfer {
      int start, offset, size;
    };
    bool active = false;
    int kept = 0;
    int count = 0;
    Transfer incoming[max_partitions] = {};
    GPU_Vector<int> pack, unpack;
  };

public:
  struct Partition {
    int device_id = -1;
    GPU_Stream stream;
    GPU_Stream communication;
    GPU_Event ghost_ready;
    GPU_Vector<Neighbor_Error> neighbor_error;
    GPU_Pinned_Vector<Neighbor_Error> host_neighbor_error;

    Atom atom;
    std::vector<Group> group;
    Thermo thermo_calculator;
    std::vector<int> cpu_global_id;
    GPU_Vector<int> global_id;
    int num_centers = 0;
    int num_local = 0;
    GPU_Vector<double> local_position;
    GPU_Vector<double> local_spin;
    GPU_Vector<int> local_type;
    GPU_Vector<int> local_id;
    NeighborManager neighbor_manager;
    GPU_Pinned_Vector<unsigned char> readback;

    template <typename T>
    void begin_readback(GPU_Vector<T>& source)
    {
      constexpr size_t limit = 32 * 1024 * 1024;
      const size_t bytes = source.size() * sizeof(T);
      if (bytes > limit)
        return;
      if (bytes > readback.size())
        readback.resize(std::min(bytes + bytes / 8, limit));
      source.copy_to_host_async(reinterpret_cast<T*>(readback.data()), stream.get());
    }

    template <typename T>
    const T* finish_readback(GPU_Vector<T>& source, std::vector<T>& scratch)
    {
      CHECK(gpuStreamSynchronize(stream.get()));
      if (source.size() * sizeof(T) <= readback.size())
        return reinterpret_cast<const T*>(readback.data());
      scratch.resize(source.size());
      source.copy_to_host(scratch.data());
      return scratch.data();
    }

    Force_Domain force_domain(const Box& box)
    {
      return make_force_domain(
        atom.number_of_atoms,
        num_centers,
        num_local,
        box,
        local_type,
        local_position,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        stream.get());
    }

    void check_neighbor_error(int p) const
    {
      if (host_neighbor_error.size() && host_neighbor_error[0].kind) {
        fprintf(stderr, "Partition %d, local index.\n", p);
        host_neighbor_error[0].check();
      }
    }
  };

  ~MultiGPU();
  static int requested_partitions();
  static int partition_device(int p);
  void configure(int partitions, Atom& atom, std::vector<Group>& group, GPU_Vector<double>& thermo);
  void initialize(const Box& box, double rc, bool check_neighbors);
  static double neighbor_cells(const Box& box, double cutoff);
  void check_box(const Box& box);
  size_t atom_generation() const { return atom_generation_; }
  bool initialized() const { return number_of_bins_ > 0; }
  bool distributed() const { return number_of_partitions_ > 1; }
  MultiGPU* active() { return distributed() ? this : nullptr; }
  Atom& global_atom() const { return *atom_; }
  int number_of_atoms() const { return atom_->number_of_atoms; }
  int device_id(int p) const { return partitions_[p].device_id; }
  gpuStream_t stream(int p) const { return partitions_[p].stream.get(); }
  Atom& local_atom(int p) { return partitions_[p].atom; }

  void receive(int from, int to, const void* src, void* dst, size_t bytes)
  {
    transfer_to_current(from, to, src, dst, bytes, partitions_[to].stream);
  }
  const double*
  read_partials(const GPU_Vector<double>* partial, size_t width, bool include_empty = false);
  void reduce_sum(
    const GPU_Vector<double>* partial, double* totals, size_t width, bool include_empty = false);
  void configure_integration(EnsembleType type, bool spin, bool thermo_after_step);
  void prepare_thermo(bool last_step = false, bool sample = false);
  void synchronize_mixed_streams();
  void finish_integration(const Box& box, bool read_atoms, bool unwrapped);
  bool scale_ghosts_for_sampling(int components, const double* factors) const;
  bool find_thermo(
    int effective_atoms,
    double volume,
    GPU_Vector<double>& thermo,
    const GPU_Vector<double>* virial,
    double* host,
    int count,
    bool feedback_only,
    double* sample);
  template <typename T>
  void migrate_state(std::vector<GPU_Vector<T>>& fields, size_t width, bool component_major)
  {
    const auto* route = migration_;
    const int count = number_of_partitions();
    const size_t bytes = width * sizeof(T);
    const size_t planes = component_major ? width : 1;
    void* target[MultiGPU::max_partitions] = {};
    for (int p = 0; p < count; ++p) {
      if (!route[p].active)
        continue;
      gpu_detail::Device_Guard guard(device_id(p));
      const size_t size = route[p].pack.size() ? route[p].pack.size() : route[p].kept;
      if (size * width != fields[p].size())
        PRINT_INPUT_ERROR("Per-atom state has an unexpected size.");
      pack_state(p, route[p], size, bytes, planes, fields[p].data());
      fields[p].resize_reuse(route[p].count * width);
      target[p] = fields[p].data();
    }
    transfer_state(route, bytes, target, planes);
  }

  void enable_unwrapped_position();
  bool unwrapped_enabled() const { return unwrapped_enabled_; }
  void update_unwrapped_position(const Box& box);
  template <typename T>
  void gather(
    GPU_Vector<T> Atom::* field,
    std::vector<T>& values,
    GPU_Vector<T>* source = nullptr,
    std::vector<T>* scratch = nullptr,
    bool ready = false);
  template <typename T>
  void scatter(
    GPU_Vector<T> Atom::* field, const std::vector<T>& values, GPU_Vector<T>* target = nullptr)
  {
    validate_order();
    if (!target)
      synchronize();
    const size_t total = number_of_atoms();
    const size_t width = values.size() / total;
    std::vector<T> local;
    for (int p = 0; p < number_of_partitions_; ++p) {
      auto& part = partitions_[p];
      const size_t n = part.atom.number_of_atoms;
      if (!n)
        continue;
      auto& data = target ? target[p] : part.atom.*field;
      if (!width || values.size() != width * total || data.size() != width * n)
        PRINT_INPUT_ERROR("Invalid distributed atom field.");
      gpu_detail::Device_Guard guard(part.device_id);
      local.resize(data.size());
      for (size_t i = 0; i < n; ++i) {
        const size_t id = part.cpu_global_id[i];
        for (size_t d = 0; d < width; ++d)
          local[i + d * n] = values[id + d * total];
      }
      data.copy_from_host_async(local.data(), part.stream.get());
      CHECK(gpuStreamSynchronize(part.stream.get()));
    }
  }
  bool update_partitions(Box& box);
  double structure_cutoff = 0;
  double cutoff() const { return rc_; }
  void exchange_inner(float* const* field);
  void wait_for_ghost_reads();
  void order_partition_streams() { order_partition_streams(nullptr); }
  void synchronize();

  int number_of_partitions() const { return number_of_partitions_; }
  int partition_direction() const { return partition_direction_; }
  Partition& partition(int p) { return partitions_[p]; }

  struct Atom_Samples {
    std::vector<std::vector<int>> ids;
    std::vector<State_Route> routes;
    int width = 0;
    size_t generation = 0;
  };
  struct Sample_Block {
    int partition;
    size_t offset, size;
    double* fields[6];
  };
  void sample_atoms(Atom_Samples& samples, GPU_Vector<double> Atom::* field, int direction);
  void store_sample(const Atom_Samples& samples, const Sample_Block& block, int step);

  struct MigratingAtom {
    double position[3];
    double velocity[3];
    double mass;
    int image[3];
    int type;
    int id;
    float charge;
  };

  struct Ghost_Block {
    int from, start, offset, size, inner;
    bool staged, first;
  };

  struct Exchange {
    std::vector<Ghost_Block> ghosts;
    bool stage[2] = {};
    GPU_Exclusive_Scan scan;
    GPU_Vector<double> reference;
    GPU_Vector<int> changed;
    GPU_Vector<int> count;
    GPU_Vector<int> bucket;
    GPU_Vector<int> index;
    GPU_Vector<int> offset;
    GPU_Vector<int> order;
    GPU_Vector<MigratingAtom> send;
    GPU_Vector<MigratingAtom> receive;
    GPU_Pinned_Vector<double> staged;
    GPU_Event host_ready;
    GPU_Vector<double> send_values;
    GPU_Vector<double> receive_values;
    GPU_Vector<int2> send_metadata;
    GPU_Vector<int2> receive_metadata;
    GPU_Vector<float> send_field;
    int starts[max_partitions + 1] = {};
    int size(int k) const { return starts[k + 1] - starts[k]; }
    std::vector<int> moved;
  };

private:
  void order_partition_streams(const State_Route* routes);
  void build_routes(State_Route* routes, const std::vector<std::vector<int>>& target);
  void pack_state(
    int p, const State_Route& route, size_t n, size_t bytes, size_t planes, const void* field);
  void transfer_state(
    const State_Route* route, size_t bytes, void* const* target = nullptr, size_t planes = 1);
  void validate_order();
  bool same_periodicity(const Box& box) const;
  bool scales_after_thermo_ = false;
  bool partition_streams_ = false;
  bool sample_on_host_ = false;
  bool publish_thermo_ = true;
  bool sample_thermo_ = false;
  size_t validated_generation_ = size_t(-1);
  size_t atom_generation_ = 0;
  State_Route migration_[max_partitions];
  GPU_Vector<unsigned char> state_send_[max_partitions], state_receive_[max_partitions];
  Atom* atom_ = nullptr;
  std::vector<Group>* group_ = nullptr;
  bool unwrapped_enabled_ = false;
  int number_of_partitions_ = 1;
  int partition_direction_ = -1;
  int number_of_bins_ = 0;
  double rc_ = 0.0;
  Box box_at_build_{};
  bool partitions_valid_ = false;
  GPU_Pinned_Vector<int> changed_;
  GPU_Pinned_Vector<int> host_counts_;
  GPU_Pinned_Vector<int> neighbor_status_;
  GPU_Vector<double> local_thermo_[max_partitions];
  GPU_Pinned_Vector<double> partial_sums_;
  Partition partitions_[max_partitions];
  GPU_Event transfer_ready_[max_partitions];
  Exchange exchanges_[max_partitions];
  bool peer_access_[max_partitions][max_partitions] = {};
  struct Staging_Buffer {
    GPU_Pinned_Vector<unsigned char> host;
    GPU_Event copied[max_partitions];
    int receiver = -1;
  };
  Staging_Buffer staging_[2];
  int next_staging_ = 0;

  void prepare_ghosts(size_t width);
  void stage_ghosts(size_t width);
  void transfer_to_current(
    int from, int to, const void* src, void* dst, size_t bytes, const GPU_Stream& stream);
  bool any_partition_changed();
  bool needs_rebuild(const Box& box);
  void migrate(Box& box);
  void classify(const Box& box, bool ghosts);
  void build_neighbors(Box& box);
  void update_metadata();

  void partition_atoms(const Box& box, const Atom& atom);
};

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
      groups_(multi ? &multi->partition(p).group : nullptr)
  {
  }

  const Group& group(const Group& global, int method = 0) const
  {
    return groups_ ? (*groups_)[method] : global;
  }
  const Group& group(const std::vector<Group>& global, int method) const
  {
    return groups(global)[method];
  }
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
  Local_Atom_Range(MultiGPU* multi, Atom& global, gpuStream_t stream)
    : multi_(multi), global_(global), stream_(stream)
  {
  }
  MultiGPU* partitions() const { return multi_; }
  Atom& global() const { return global_; }
  int number_of_atoms() const { return global_.number_of_atoms; }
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
    if (multi_)
      multi_->enable_unwrapped_position();
    else
      global().enable_unwrapped_position();
  }
  const double* read_partials(
    const GPU_Vector<double>* partial,
    double* single,
    size_t width,
    bool include_empty = false) const
  {
    if (multi_)
      return multi_->read_partials(partial, width, include_empty);
    if (include_empty || number_of_atoms()) {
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
  Local_Atoms operator*() const { return Local_Atoms(multi_, index_, global_, stream_); }

private:
  MultiGPU* multi_;
  Atom& global_;
  gpuStream_t stream_;
  int index_ = 0;
};

inline Local_Atom_Range make_atom_range(Atom& atom, gpuStream_t stream = nullptr)
{
  return {atom.partitions, atom, stream};
}

inline Local_Atom_Range make_atom_range(MultiGPU* multi)
{
  return {multi, multi->global_atom(), nullptr};
}
