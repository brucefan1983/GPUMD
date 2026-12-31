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
#include "force/neighbor.cuh"
#include "force/potential.cuh"

template <typename T>
struct Typed_Angular_Workspace {
  GPU_Vector<int> NN, NL;
  GPU_Vector<T> f12x, f12y, f12z;
  GPU_Vector<double> b, bp;

  void
  prepare(const Force_Domain& domain, const Candidate_List& candidates, double rc, bool bond_order)
  {
    const size_t centers = domain.num_centers;
    if (NN.size() != centers) {
      NN.resize_reuse(centers);
    }
    const size_t slots =
      local_neighbor_slots(domain.num_centers, candidates, MAX_THREE_BODY_NEIGHBORS);
    if (NL.size() != slots) {
      NL.resize_reuse(slots);
      if (bond_order) {
        b.resize_reuse(slots);
        bp.resize_reuse(slots);
      }
      f12x.resize_reuse(slots);
      f12y.resize_reuse(slots);
      f12z.resize_reuse(slots);
    }
    find_local_neighbor(domain, candidates, rc, NN, NL, MAX_THREE_BODY_NEIGHBORS);
  }

  void sum_forces(const Force_Domain& domain) const
  {
    Potential::find_properties_many_body(
      domain, NN.data(), NL.data(), f12x.data(), f12y.data(), f12z.data());
  }
};

using Angular_Workspace = Typed_Angular_Workspace<double>;
