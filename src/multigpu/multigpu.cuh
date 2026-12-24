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
struct Auxiliary_Force;
class RunInput;

class MultiGPU
{
public:
  struct Partition {
    int device_id = -1;
    GPU_Stream stream;
    GPU_Stream communication;
    GPU_Event ghost_ready;
    Atom atom;
    std::vector<Group> group;
    GPU_Vector<double> thermo;
    Thermo thermo_calculator;
    std::vector<int> cpu_global_id;
    GPU_Vector<int> global_id;
    int num_centers = 0;
    int num_local = 0;
    GPU_Vector<double> local_position;
    GPU_Vector<double> local_spin;
    GPU_Vector<int> local_type;
    GPU_Vector<int> local_id;
    std::vector<Group> local_group;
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

    void update_labels(const std::vector<Group>& global);
  };

  ~MultiGPU();
  static int requested_partitions();
  int select_partitions(int partitions, const RunInput& input, const Box& box, Atom& atom);
  void parse_direction(std::vector<std::string>& tokens);
  void configure(int partitions, Atom& atom, std::vector<Group>& group, GPU_Vector<double>& thermo);
  void initialize(const Box& box, double rc);
  void set_direction(const std::string& direction);
  bool check_box(const Box& box, bool trial = false);
  size_t atom_generation() const { return atom_generation_; }
  bool initialized() const { return number_of_bins_ > 0; }
  bool distributed() const { return number_of_partitions_ > 1; }
  int number_of_atoms() const { return atom_->number_of_atoms; }
  int device_id(int p) const { return partitions_[p].device_id; }
  gpuStream_t stream(int p) const { return partitions_[p].stream.get(); }
  Atom& local_atom(int p) { return distributed() ? partitions_[p].atom : *atom_; }
  std::vector<Group>& local_group(int p) { return distributed() ? partitions_[p].group : *group_; }
  GPU_Vector<double>& local_thermo(int p)
  {
    return distributed() ? partitions_[p].thermo : *thermo_;
  }
  void transfer(int from, int to, const void* src, void* dst, size_t bytes);
  void receive(int from, int to, const void* src, void* dst, size_t bytes)
  {
    transfer_to_current(from, to, src, dst, bytes, partitions_[to].stream);
  }
  const double*
  read_partials(const GPU_Vector<double>* partial, size_t width, bool include_empty = false);
  void reduce_sum(
    const GPU_Vector<double>* partial, double* totals, size_t width, bool include_empty = false);
  void find_thermo(
    int effective_atoms,
    double volume,
    GPU_Vector<double>& thermo,
    const GPU_Vector<double>* virial = nullptr,
    const GPU_Vector<double>* potential = nullptr,
    double* host = nullptr,
    int count = 8,
    bool publish = true,
    double* sample = nullptr);
  void prepare_images();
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
    if (!distributed()) {
      auto& data = target ? target[0] : (*atom_).*field;
      data.copy_from_host(values.data(), values.size());
      return;
    }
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
      if (
        !width || values.size() != width * total || data.size() != width * n ||
        part.cpu_global_id.size() != n)
        PRINT_INPUT_ERROR("Invalid distributed atom field.");
      gpu_detail::Device_Guard guard(part.device_id);
      local.resize(data.size());
      for (size_t i = 0; i < n; ++i) {
        const size_t id = part.cpu_global_id[i];
        if (id >= total)
          PRINT_INPUT_ERROR("Invalid global atom index.");
        for (size_t d = 0; d < width; ++d)
          local[i + d * n] = values[id + d * total];
      }
      data.copy_from_host_async(local.data(), part.stream.get());
      CHECK(gpuStreamSynchronize(part.stream.get()));
    }
  }
  bool update_partitions(Box& box, double cutoff, bool need_ids, bool all_local_rows);
  void begin_sampling()
  {
    sampling_ = true;
    positions_match_ = false;
  }
  void end_sampling() { sampling_ = false; }
  bool can_reuse_neighbors(const Box& box, double cutoff);
  Auxiliary_Force& prepare_auxiliary(Box& box, double cutoff);
  void exchange_inner(float* const* field);
  const std::vector<Group>& groups() const { return *group_; }
  void wait_for_ghost_reads();
  void order_partition_streams();
  void synchronize();

  int number_of_partitions() const { return number_of_partitions_; }
  int partition_direction() const { return partition_direction_; }
  Partition& partition(int p) { return partitions_[p]; }

  static constexpr int max_partitions = 8;
  struct State_Route {
    bool active = false;
    int starts[max_partitions + 1] = {};
    GPU_Vector<int> pack, unpack;
  };
  struct Atom_Layout {
    size_t generation;
    int label, method;
    std::vector<std::vector<int>> ids;
  };

  struct Atom_Samples {
    struct Block {
      int partition;
      size_t offset, size;
      double* fields[12];
    };

    Block& add(int partition, int begin, int end, const int* selected);
    std::vector<Block> blocks;
    std::vector<std::vector<int>> ids;
    std::vector<State_Route> routes;
    size_t generation = 0;
  };
  void sample_atoms(
    Atom_Samples& samples,
    GPU_Vector<double> Atom::* field,
    int step,
    int virial_count = 0,
    int direction = 0);

  struct MigratingAtom {
    double position[3];
    double velocity[3];
    double mass;
    int image[3];
    int type;
    int id;
    float charge;
  };

  struct Exchange {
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
    GPU_Vector<int> send_metadata;
    GPU_Vector<int> receive_metadata;
    GPU_Vector<float> send_field;
    int starts[max_partitions + 1] = {};
    int size(int k) const { return starts[k + 1] - starts[k]; }
    std::vector<int> moved;
  };

  const Exchange& exchange(int p) const { return exchanges_[p]; }

private:
  template <typename T, bool component_major>
  friend class Atom_State;
  std::shared_ptr<Atom_Layout> atom_layout(int label, int method);
  const State_Route* state_routes(const Atom_Layout& old, const Atom_Layout& next);
  void build_routes(
    State_Route* routes, const std::vector<std::vector<int>>& target, const Atom_Layout* source);
  void pack_state(
    int p, const State_Route& route, size_t n, size_t bytes, size_t planes, const void* field);
  void transfer_state(
    const State_Route* route, const std::vector<std::vector<int>>& target, size_t bytes);
  void
  unpack_state(int p, const State_Route& route, size_t n, size_t bytes, size_t planes, void* field);
  void validate_order();
  size_t validated_generation_ = size_t(-1);
  size_t atom_generation_ = 0;
  std::vector<std::shared_ptr<Atom_Layout>> layouts_;
  State_Route migration_[max_partitions];
  State_Route remap_[max_partitions];
  GPU_Vector<unsigned char> state_send_[max_partitions], state_receive_[max_partitions];
  size_t remap_generation_ = 0;
  int remap_label_ = -1, remap_method_ = -1;
  bool remap_valid_ = false;
  Atom* atom_ = nullptr;
  std::vector<Group>* group_ = nullptr;
  GPU_Vector<double>* thermo_ = nullptr;
  bool unwrapped_enabled_ = false;
  int number_of_partitions_ = 1;
  int partition_direction_ = -1;
  int number_of_bins_ = 0;
  double rc_ = 0.0;
  Box box_at_build_{};
  bool sampling_ = false;
  bool positions_match_ = false;
  double cutoff_at_build_ = 0.0;
  bool partitions_valid_ = false;
  GPU_Pinned_Vector<int> changed_;
  GPU_Pinned_Vector<int> host_counts_;
  GPU_Pinned_Vector<int> neighbor_status_;
  GPU_Pinned_Vector<double> host_thermo_, partial_sums_;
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

  std::unique_ptr<Auxiliary_Force> auxiliary_;
  std::unique_ptr<Partition[]> auxiliary_partitions_;
  bool needs_staging(int from, int to) const;
  void stage_ghosts(size_t width);
  void transfer_to_current(
    int from, int to, const void* src, void* dst, size_t bytes, const GPU_Stream& stream);
  bool any_partition_changed();
  bool needs_rebuild(const Box& box, double cutoff);
  void migrate(Box& box);
  void classify(const Box& box, bool ghosts);
  void build_neighbors(Box& box, double cutoff, bool all_local_rows);
  void update_metadata(const bool* changed);

  void partition_atoms(const Box& box, const Atom& atom);
};

struct Auxiliary_Force {
  double cutoff = 0.0;
  MultiGPU::Partition* geometry = nullptr;
  std::vector<GPU_Vector<double>> potential, force, virial;
  std::vector<GPU_Vector<int>> changed;
};

struct Force_Batch {
  MultiGPU& devices;
  Box& box;
  float temperature;
  bool publish;
  Auxiliary_Force* output = nullptr;
  bool rebuilt = false;
  bool use_neighbors = true;

  MultiGPU::Partition& geometry(int p) const
  {
    return output ? output->geometry[p] : devices.partition(p);
  }

  Force_Domain domain(int p) const
  {
    auto& part = geometry(p);
    if (!output)
      return part.force_domain(box);
    return make_force_domain(
      part.atom.number_of_atoms,
      part.num_centers,
      part.num_local,
      box,
      part.local_type,
      part.local_position,
      output->potential[p],
      output->force[p],
      output->virial[p],
      devices.stream(p));
  }

  Candidate_List candidates(int p) const
  {
    auto& part = geometry(p);
    return candidate_list(part.neighbor_manager, part.num_centers);
  }
};
