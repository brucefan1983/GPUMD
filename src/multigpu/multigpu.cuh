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

#ifdef USE_MULTIGPU

#include "force/neighbor.cuh"
#include "integrate/thermo.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_stream.cuh"
#include <vector>

class Box;

class MultiGPU
{
public:
  struct Partition {
    int device_id = -1;
    GPU_Stream stream;
    Atom atom;
    std::vector<Group> group;
    GPU_Vector<double> thermo;
    Thermo thermo_calculator;
    std::vector<int> cpu_global_id;
    GPU_Vector<int> global_id;
    int num_centers = 0;
    int num_local = 0;
    GPU_Vector<double> local_position;
    GPU_Vector<int> local_type;
    NeighborManager neighbor_manager;
  };

  ~MultiGPU();
  void initialize(
    const Box& box,
    const Atom& atom,
    const std::vector<Group>& group,
    int number_of_partitions,
    int partition_direction,
    double rc);
  void migrate(Box& box);
  void update_ghosts(Box& box);
  void synchronize();

  int number_of_partitions() const { return number_of_partitions_; }
  int partition_direction() const { return partition_direction_; }
  Partition& partition(int p) { return partitions_[p]; }

  static constexpr int max_partitions = 8;
  struct MigratingAtom {
    double position[3];
    double velocity[3];
    double mass;
    int image[3];
    int type;
    int id;
    float charge;
  };

  struct Ghost {
    double position[3];
    int type;
  };

  struct Exchange {
    GPU_Exclusive_Scan scan;
    GPU_Vector<int> count;
    GPU_Vector<int> bucket;
    GPU_Vector<int> index;
    GPU_Vector<int> offset;
    GPU_Vector<int> order;
    GPU_Vector<MigratingAtom> send;
    GPU_Vector<MigratingAtom> receive;
    GPU_Vector<Ghost> send_ghost;
    GPU_Vector<Ghost> receive_ghost;
    int starts[max_partitions + 1] = {};
    int size(int k) const { return starts[k + 1] - starts[k]; }
    std::vector<int> moved;
  };

private:
  int number_of_partitions_ = 0;
  int partition_direction_ = -1;
  int number_of_bins_ = 1;
  double rc_ = 0.0;
  Partition partitions_[max_partitions];
  Exchange exchanges_[max_partitions];
  bool peer_access_[max_partitions][max_partitions] = {};
  GPU_Pinned_Vector<unsigned char> staging_;

  void transfer(int from, int to, const void* src, void* dst, size_t bytes);
  void classify(const Box& box, bool ghosts);
  void update_metadata(const bool* changed);

  void partition_atoms(const Box& box, const Atom& atom);
};

#endif
