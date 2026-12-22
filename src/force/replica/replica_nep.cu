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
Energy NEP for replica dynamics, see replica_nep.cuh.

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "replica_nep.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <fstream>

NEP_Replica::NEP_Replica(const char* file_potential, const int atom_capacity, const bool verbose)
  : model_(NEP_Model::read(file_potential), verbose), atom_capacity_(atom_capacity)
{
  if (model_.paramb.model_type != 0)
    PRINT_INPUT_ERROR("Replica dynamics supports energy NEP and qNEP models only.");
  auto& paramb = model_.paramb;
  paramb.MN_radial = static_cast<int>(std::ceil(1.25 * paramb.MN_radial));
  paramb.MN_angular = static_cast<int>(std::ceil(1.25 * paramb.MN_angular));
  if (verbose) {
    printf("    enlarged MN_radial = %d.\n", paramb.MN_radial);
    printf("    enlarged MN_angular = %d.\n", paramb.MN_angular);
  }
  CHECK(gpuGetDevice(&device_id_));
}

NEP_Replica::Workspace& NEP_Replica::get_workspace(const gpuStream_t stream, int capacity)
{
  if (stream == nullptr)
    PRINT_INPUT_ERROR("Replica NEP evaluation requires an explicit GPU stream.\n");
  int current_device = -1;
  CHECK(gpuGetDevice(&current_device));
  if (current_device != device_id_)
    PRINT_INPUT_ERROR("A replica NEP is used on another GPU than the one it was built on.\n");

  std::lock_guard<std::mutex> lock(workspaces_mutex_);
  auto iterator = workspaces_.find(stream);
  if (iterator != workspaces_.end()) {
    if (capacity && iterator->second->neighbor.NN.size() != static_cast<size_t>(capacity))
      PRINT_INPUT_ERROR("Replica stream capacity cannot change.");
    return *iterator->second;
  }

  if (!capacity)
    capacity = atom_capacity_;
  std::unique_ptr<Workspace> workspace(new Workspace);
  workspace->data.reserve(model_, capacity);
  workspace->neighbor.initialize(model_.paramb.rc_radial_max, capacity, model_.paramb.MN_radial);
  workspace->cpu_NN_radial.resize(capacity);
  workspace->cpu_NN_angular.resize(capacity);
  return *workspaces_.emplace(stream, std::move(workspace)).first->second;
}

void NEP_Replica::prepare_stream(gpuStream_t stream, int capacity)
{
  get_workspace(stream, capacity);
}

void NEP_Replica::invalidate_neighbor_list(const gpuStream_t stream)
{
  Workspace& workspace = get_workspace(stream);
  std::lock_guard<std::mutex> lock(workspace.mutex);
  workspace.neighbor.invalidate();
}

bool NEP_Replica::uses_small_box(const Box& box) const
{
  return box.is_small_box(model_.paramb.rc_radial_max + NEIGHBOR_SKIN);
}

// Appends the largest neighbor counts to neighbor.out every 1000 calls of a workspace.
void NEP_Replica::report_neighbors(
  Workspace& workspace,
  GPU_Vector<int>& NN_radial,
  GPU_Vector<int>& NN_angular,
  const int number_of_atoms,
  const int number_of_replicas,
  const gpuStream_t stream)
{
  const int call_index = workspace.number_of_calls++;
  if (call_index % 1000 != 0)
    return;
  NN_radial.copy_to_host_async(workspace.cpu_NN_radial.data(), number_of_atoms, stream);
  NN_angular.copy_to_host_async(workspace.cpu_NN_angular.data(), number_of_atoms, stream);
  CHECK(gpuStreamSynchronize(stream));
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  std::ofstream output("neighbor.out", std::ios_base::app);
  output << "Neighbor info at step " << call_index;
  if (number_of_replicas > 1)
    output << " (batch of " << number_of_replicas << " replicas)";
  const auto* radial = workspace.cpu_NN_radial.data();
  const auto* angular = workspace.cpu_NN_angular.data();
  output << ": radial(max=" << model_.paramb.MN_radial
         << ",actual=" << *std::max_element(radial, radial + number_of_atoms)
         << "), angular(max=" << model_.paramb.MN_angular
         << ",actual=" << *std::max_element(angular, angular + number_of_atoms) << ")."
         << std::endl;
}

void NEP_Replica::compute(const Force_Domain& domain, int atoms_per_replica)
{
  const int n = domain.num_owned;
  const auto stream = domain.stream;
  Workspace& workspace = get_workspace(stream);
  std::lock_guard<std::mutex> lock(workspace.mutex);
  auto& neighbor = workspace.neighbor;
  auto& data = workspace.data;
  if (
    n <= 0 || static_cast<size_t>(n) > neighbor.NN.size() ||
    (atoms_per_replica ? atoms_per_replica != atom_capacity_ || n % atoms_per_replica != 0
                       : n != atom_capacity_))
    PRINT_INPUT_ERROR("The replica NEP workspace does not match the atom count.");

  const double rc = model_.paramb.rc_radial_max;
  NEP_Expanded_Box ebox;
  if (get_nep_expanded_box(n, rc, domain.box, ebox)) {
    if (atoms_per_replica)
      PRINT_INPUT_ERROR("Batched NEP evaluation does not support small boxes.");
    neighbor.invalidate();
    model_.compute_small_box(domain, ebox, data, 0.0f, REPLICA_SMALL_BOX_NEIGHBORS);
    report_neighbors(workspace, data.small_box.NN_radial, data.small_box.NN_angular, n, 1, stream);
    return;
  }

  if (atoms_per_replica) {
    const Batch_Box batch{domain.box, atoms_per_replica};
    neighbor.update(rc, batch, n, domain.position, stream);
  } else {
    neighbor.update(rc, domain.box, n, domain.position, stream);
  }
  model_.compute_large_box(domain, neighbor.candidates(n), data, 0.0f);
  report_neighbors(
    workspace,
    data.NN_radial,
    data.NN_angular,
    n,
    atoms_per_replica ? n / atoms_per_replica : 1,
    stream);
}
