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
#include "neighbors.cuh"
#include "utilities/gpu_scan.cuh"

struct AtomArrays {
  const GPU_Vector<int>& type;
  const GPU_Vector<double>& position;
  GPU_Vector<double>& potential;
  GPU_Vector<double>& force;
  GPU_Vector<double>& virial;

  size_t position_stride() const { return type.size(); }
  size_t result_stride() const { return potential.size(); }
};

struct PartitionRequirements {
  double cutoff;
  int depth;

  double neighbor_radius() const { return cutoff + NEIGHBOR_SKIN; }
  bool set_grid(Box& box, SlabGrid& grid) const;
  SlabGrid make_grid(Box& box, int count, int& direction) const;
  static PartitionRequirements
  large_box(const Box& box, double cutoff, int depth, const char* model);
  static PartitionRequirements direct() { return {0.0, 0}; }
};

struct PartitionData {
  PartitionLayout layout{};
  gpuStream_t stream = 0;
  gpuStream_t transfer = 0;
  gpuEvent_t ready = nullptr, done = nullptr;
  GPU_Vector<int> types;
  GPU_Vector<double> buffer;
  GPU_Vector<float> scalar;
  int device = 0;
  int* required = nullptr;

  void wait_local() const;
  void send(void* dst, const void* src, size_t bytes) const;
  void receive(void* dst, const void* src, size_t bytes) const;

  GPU_Exclusive_Scan scan;
  PartitionCellList cells;
  PartitionNeighbors neighbors;
  GPU_Vector<int> type;
  GPU_Vector<double> position;
  GPU_Vector<double> potential;
  GPU_Vector<double> force;
  GPU_Vector<double> virial;
};

struct LocalPartition {
  AtomArrays atoms;
  const PartitionLayout& layout;
  const PartitionNeighbors& neighbors;
  gpuStream_t stream;
  bool single_partition;
  bool direct;
  size_t generation = 0;
};

class PartitionMap
{
public:
  void reserve(size_t num_atoms);
  void build(
    const SlabGrid& grid,
    int inner,
    int halo,
    const Box& box,
    int num_atoms,
    const GPU_Vector<double>& position,
    PartitionData* data);
  const GPU_Vector<int>& order() const { return cells_.contents; }
  int first_image() const { return first_image_; }
  int last_image() const { return last_image_; }

private:
  PartitionCellList cells_;
  GPU_Vector<PartitionLayout> layouts_;
  GPU_Vector<int> status_;
  int first_image_ = 0, last_image_ = 0;
};

enum class GatherMode { Assign, Add };

class PartitionTransfer
{
public:
  class Batch
  {
  public:
    Batch(int count, PartitionData* data, bool include_empty = false)
      : count_(count), data_(data), include_empty_(include_empty)
    {
    }

    int first() const;
    int next(int p) const;
    PartitionData& data(int p) const { return data_[p]; }

  private:
    int count_;
    PartitionData* data_;
    bool include_empty_;
    int active(int start) const;
  };

  void distribute(
    int num_atoms,
    int num_partitions,
    const GPU_Vector<int>& order,
    const AtomArrays& global,
    PartitionData* data);
  void collect(
    int num_atoms,
    int num_partitions,
    const GPU_Vector<int>& order,
    PartitionData* data,
    const AtomArrays& global);
  void gather_owned(
    int num_atoms,
    const int* order,
    PartitionData& data,
    const GPU_Vector<float>& local,
    GPU_Vector<float>& global,
    GatherMode mode,
    int components = 1);
  void scatter_centers(
    int num_atoms,
    const int* order,
    PartitionData& data,
    const GPU_Vector<float>& global,
    GPU_Vector<float>& local);
};

class Partition
{
public:
  static constexpr int max_partitions = 16;

  ~Partition();

  static size_t grow_capacity(size_t current, size_t required, size_t limit);
  int num_partitions() const { return grid_.num_partitions(); }
  int num_owned(int p) const { return data_[p].layout.num_owned(); }
  bool is_emulated() const { return emulate_; }
  void set_device(int p) const;
  void initialize(int num_atoms);
  void initialize(int count, bool emulate, int num_atoms);
  void print_info(const char* model) const;

  class Field
  {
  public:
    void bind(int p, GPU_Vector<float>& field) { fields_[p] = &field; }
    GPU_Vector<float>& operator()(int p) const { return *fields_[p]; }

  private:
    GPU_Vector<float>* fields_[max_partitions]{};
  };

  class Step
  {
  public:
    Step(
      Partition& partition,
      int num_atoms,
      Box& box,
      const AtomArrays& global,
      int& direction,
      const PartitionRequirements& requirements);
    Step(const Step&) = delete;
    Step& operator=(const Step&) = delete;

    void wait() const { partition_.wait(); }
    size_t generation() const { return partition_.generation_; }
    int depth() const { return partition_.depth_; }
    void fractional_bounds(int p, int axis, double& lower, double& upper) const;
    const PartitionLayout& layout(int p) const { return partition_.data_[p].layout; }
    LocalPartition local(int p)
    {
      if (num_partitions() > 1 || p != 0)
        partition_.set_device(p);
      if (layout(p).num_owned() == 0)
        PRINT_INPUT_ERROR("Cannot access local atoms of an empty partition.");
      return partition_.local_view(p, global_);
    }

    int num_atoms() const { return num_atoms_; }
    const int* order() const { return order_; }
    int num_partitions() const { return partition_.num_partitions(); }
    bool is_emulated() const { return partition_.is_emulated(); }
    int device(int p) const { return is_emulated() ? 0 : p; }
    gpuStream_t stream(int p) const { return partition_.data_[p].stream; }

    int first_local() const { return next_local(-1); }
    int next_local(int p) const
    {
      while (++p < num_partitions())
        if (partition_.num_owned(p))
          return p;
      if (num_partitions() > 1)
        partition_.set_device(0);
      return -1;
    }

    void collect()
    {
      if (num_partitions() > 1)
        partition_.collect(num_atoms_, global_);
    }

    PartitionTransfer::Batch transfer(bool include_empty = false) const
    {
      return {num_partitions(), partition_.data_, include_empty};
    }

    template <typename Compute>
    void for_each_local(Compute&& compute)
    {
      for (int p = first_local(); p >= 0; p = next_local(p))
        compute(p, local(p));
    }

    template <typename Source>
    void gather_owned(
      Source&& field,
      GPU_Vector<float>& global,
      GatherMode mode = GatherMode::Assign,
      int components = 1)
    {
      auto batch = transfer();
      for (int p = batch.first(); p >= 0; p = batch.next(p))
        partition_.transfer_.gather_owned(
          num_atoms_, order_, batch.data(p), field(p), global, mode, components);
    }

    template <typename Target>
    void scatter_centers(const GPU_Vector<float>& global, Target&& field)
    {
      auto batch = transfer();
      for (int p = batch.first(); p >= 0; p = batch.next(p))
        partition_.transfer_.scatter_centers(num_atoms_, order_, batch.data(p), global, field(p));
    }

  private:
    Partition& partition_;
    int num_atoms_;
    AtomArrays global_;
    const int* order_;
    double margin_ = 0.0;
  };

  template <typename Compute>
  void evaluate(
    int num_atoms,
    Box& box,
    const AtomArrays& global,
    int& direction,
    const PartitionRequirements& requirements,
    Compute&& compute)
  {
    Step step(*this, num_atoms, box, global, direction, requirements);
    step.for_each_local(compute);
    step.collect();
  }

  template <typename Compute>
  void evaluate_staged(
    int num_atoms,
    Box& box,
    const AtomArrays& global,
    int& direction,
    const PartitionRequirements& requirements,
    Compute&& compute)
  {
    Step step(*this, num_atoms, box, global, direction, requirements);
    compute(step);
    set_device(0);
    step.collect();
  }

  template <typename Compute>
  void evaluate_fields(
    int num_atoms,
    Box& box,
    const AtomArrays& global,
    int& direction,
    const PartitionRequirements& requirements,
    Compute&& compute)
  {
    Step step(*this, num_atoms, box, global, direction, requirements);
    compute(step);
    set_device(0);
  }

private:
  SlabGrid grid_{-1, 0};
  bool emulate_ = false;
  PartitionData data_[max_partitions];
  PartitionMap map_;
  PartitionTransfer transfer_;

  Box box_at_build_{};
  GPU_Vector<double> reference_;
  GPU_Vector<int> changed_;
  int depth_ = 0;
  double radius_at_build_ = 0.0;
  size_t generation_ = 0;

  bool needs_rebuild(
    const Box& box,
    const GPU_Vector<double>& position,
    int direction,
    const PartitionRequirements& requirements);
  void save_reference(
    const Box& box, const GPU_Vector<double>& position, const PartitionRequirements& requirements);
  void prepare(
    int num_atoms,
    Box& box,
    const AtomArrays& global,
    int& direction,
    const PartitionRequirements& requirements);
  LocalPartition local_view(int p, const AtomArrays& global);
  void wait() const;
  void prepare_local(const Box& box, bool rebuild);
  void collect(int num_atoms, const AtomArrays& global);
  void reserve(int num_atoms);
};
