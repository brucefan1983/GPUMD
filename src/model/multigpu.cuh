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
#include "model/local_atoms.cuh"

struct MultiGPU::Partition {
  struct Index_Range {
    int begin;
    int count;
  };

  static __host__ __device__ Index_Range split_range(int size, int p, int partitions)
  {
    const int begin = static_cast<size_t>(size) * p / partitions;
    const int end = static_cast<size_t>(size) * (p + 1) / partitions;
    return {begin, end - begin};
  }

  struct Exchange {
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

    void select_atoms(int n, int k, int start, gpuStream_t stream);
    void prepare_indices(int n, int buckets, bool keep_local, gpuStream_t stream);
    void assemble(Partition& part, bool rebuild, int first, int end, gpuStream_t stream);
  };

  int device_id = -1;
  GPU_Stream stream;
  GPU_Stream communication;
  GPU_Event ghost_ready;
  GPU_Event send_ready;
  GPU_Event receive_done;
  GPU_Event transfer_ready;
  GPU_Vector<unsigned char> state_send;
  GPU_Vector<unsigned char> state_receive;
  Exchange exchange;
  GPU_Vector<Neighbor_Error> neighbor_error;
  GPU_Pinned_Vector<Neighbor_Error> host_neighbor_error;
  GPU_Pinned_Vector<Neighbor_Error> mapped_neighbor_error;
  Neighbor_Error* mapped_error = nullptr;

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

  static unsigned char* state_buffer(GPU_Vector<unsigned char>& buffer, size_t bytes)
  {
    if (buffer.size() != bytes)
      MultiGPU::resize_field(buffer, bytes);
    return buffer.data();
  }

  void create_streams();
  void initialize_atoms(
    const Atom& global, const std::vector<Group>& groups, GPU_Vector<double>& thermo);
  void resize_owned(int n);
  void update_groups(const std::vector<Group>& groups);

  template <typename T>
  void select_field(
    const std::vector<T>& source, std::vector<T>& local, size_t width = 1, size_t stride = 0) const;
  template <typename T>
  void begin_readback(GPU_Vector<T>& source);

  template <typename T>
  const T* finish_readback(GPU_Vector<T>& source, std::vector<T>& scratch);

  Candidate_List candidates() const { return candidate_list(neighbor_manager, num_centers); }
  Force_Domain force_domain(const Box& box, Neighbor_Error* pending = nullptr);
  void read_neighbor_error()
  {
    if (neighbor_error.size())
      neighbor_error.copy_to_host_async(host_neighbor_error.data(), stream.get());
  }

  void check_neighbor_error(int p) const;
  void synchronize_stream(int p) const;
};

struct Reciprocal_Atoms {
  float* charge[MultiGPU::max_partitions];
  const float* C6[MultiGPU::max_partitions];
  float* D_real[MultiGPU::max_partitions];
  float* D_C6[MultiGPU::max_partitions];
};

class Partitioned_PPPM
{
public:
  Partitioned_PPPM();
  ~Partitioned_PPPM();
  void compute(
    MultiGPU& devices,
    const Box& box,
    const Reciprocal_Atoms& atoms,
    float alpha,
    bool need_peratom_virial,
    double mesh_spacing,
    bool has_charge,
    bool has_vdw);

private:
  struct Mesh;
  std::unique_ptr<Mesh> mesh_;
};
