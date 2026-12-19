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
#include "force/many_body.cuh"

struct Tersoff_Data : ManyBodyData {
  GPU_Vector<double> b, bp;

  void find_neighbors(const LocalPartition& local, const Box& box, double rc)
  {
    const size_t slots = local.neighbors.NL.size();
    if (b.size() < slots) {
      b.resize(slots);
      bp.resize(slots);
    }
    ManyBodyData::find_neighbors(local, box, rc);
  }
};
