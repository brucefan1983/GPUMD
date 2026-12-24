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
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"

struct Neighbor_Error;

struct Force_Domain {
  int num_owned;
  int num_centers;
  int num_local;
  size_t position_stride;
  const Box& box;
  const int* type;
  const double* position;
  double* potential;
  double* force;
  double* virial;
  gpuStream_t stream;
  Neighbor_Error* pending_error = nullptr;
};

struct Candidate_List {
  int num_rows;
  size_t stride;
  const int* NN;
  const int* NL;
  size_t max_neighbors;
};

struct Neighbor_Request {
  double cutoff = 0.0;
  Candidate_List list{};
  double coverage = 0.0;
};

inline bool valid_force_domain(const Force_Domain& domain, const Candidate_List& candidates)
{
  return domain.num_owned >= 0 && domain.num_owned <= domain.num_centers &&
         domain.num_centers <= domain.num_local &&
         static_cast<size_t>(domain.num_local) <= domain.position_stride &&
         candidates.num_rows >= domain.num_centers && candidates.num_rows <= domain.num_local &&
         candidates.stride >= static_cast<size_t>(candidates.num_rows) && domain.type &&
         domain.position && domain.potential && domain.force && domain.virial && candidates.NN &&
         candidates.NL && candidates.max_neighbors > 0;
}

inline Force_Domain make_force_domain(
  int num_owned,
  int num_centers,
  int num_local,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  gpuStream_t stream,
  Neighbor_Error* pending_error = nullptr)
{
  return {
    num_owned,
    num_centers,
    num_local,
    position.size() / 3,
    box,
    type.data(),
    position.data(),
    potential.data(),
    force.data(),
    virial.data(),
    stream,
    pending_error};
}
