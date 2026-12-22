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
Charge NEP for replica dynamics, see replica_nep_charge.cuh.

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "replica_force.cuh"
#include "replica_nep_charge.cuh"
#include "utilities/error.cuh"

NEP_Charge_Replica::NEP_Charge_Replica(
  const char* filename, int n, const RunInput& input, bool verbose)
  : model_(filename, input, verbose, 1.25), num_atoms_(n), verbose_(verbose)
{
}

void NEP_Charge_Replica::prepare_stream(gpuStream_t stream)
{
  if (!stream)
    PRINT_INPUT_ERROR("Replica qNEP evaluation requires an explicit GPU stream.");
  if (workspaces_.find(stream) != workspaces_.end())
    return;
  auto workspace = std::make_unique<Workspace>();
  model_.initialize(workspace->work, num_atoms_, stream, verbose_ && workspaces_.empty());
  workspace->neighbor.initialize_batch(model_.cutoff(), num_atoms_, model_.max_neighbors());
  workspaces_.emplace(stream, std::move(workspace));
}

void NEP_Charge_Replica::compute(const Force_Domain& domain) const
{
  const auto it = workspaces_.find(domain.stream);
  if (it == workspaces_.end())
    PRINT_INPUT_ERROR("The qNEP stream has not been prepared.");
  const int n = domain.num_owned;
  if (n != num_atoms_)
    PRINT_INPUT_ERROR("The replica qNEP workspace atom count cannot change.");
  auto& workspace = *it->second;
  auto& neighbor = workspace.neighbor;
  NEP_Expanded_Box ebox;
  if (get_nep_expanded_box(n, model_.cutoff(), domain.box, ebox)) {
    neighbor.invalidate();
    model_.compute_small_box(domain, ebox, workspace.work, REPLICA_SMALL_BOX_NEIGHBORS);
  } else {
    const auto candidates = neighbor.update_batch(domain, model_.cutoff());
    model_.compute_large_box(domain, candidates, workspace.work);
  }
}
