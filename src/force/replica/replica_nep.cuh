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
#include "batch_box.cuh"
#include "force/nep/nep_model.cuh"
#include "replica_neighbor.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#include <map>
#include <memory>
#include <mutex>

class NEP_Replica
{
public:
  NEP_Replica(const char* file_potential, int atom_capacity, bool verbose);
  void prepare_stream(gpuStream_t stream, int capacity = 0);
  void compute(const Force_Domain& domain, int atoms_per_replica = 0);
  void invalidate_neighbor_list(gpuStream_t stream);
  bool uses_small_box(const Box& box) const;

private:
  struct Workspace {
    NEP_Workspace data;
    Replica_Neighbor neighbor;
    int number_of_calls = 0;
    GPU_Pinned_Vector<int> cpu_NN_radial;
    GPU_Pinned_Vector<int> cpu_NN_angular;
    std::mutex mutex; // one submission at a time per stream
  };

  NEP_Model model_;
  int atom_capacity_ = 0;
  int device_id_ = -1;
  std::map<gpuStream_t, std::unique_ptr<Workspace>> workspaces_;
  std::mutex workspaces_mutex_;

  Workspace& get_workspace(gpuStream_t stream, int capacity = 0);
  void report_neighbors(
    Workspace& workspace,
    GPU_Vector<int>& NN_radial,
    GPU_Vector<int>& NN_angular,
    const int number_of_atoms,
    const int number_of_replicas,
    gpuStream_t stream);
};
