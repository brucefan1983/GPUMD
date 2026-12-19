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
#include "cell_list.cuh"

struct PartitionNeighbors {
  GPU_Vector<int> NN, NL;

  size_t stride() const { return NN.size(); }
  void build_single(
    int num_atoms,
    double radius,
    Box& box,
    const GPU_Vector<double>& position,
    GPU_Exclusive_Scan& scan,
    PartitionCellList& cells);
  void build(
    gpuStream_t stream,
    const SlabGrid& grid,
    const PartitionLayout& layout,
    const PartitionCellList& cells,
    const Box& box,
    const GPU_Vector<double>& position,
    float cutoff_squared,
    int* required);
  void finish(
    gpuStream_t stream,
    const SlabGrid& grid,
    const PartitionLayout& layout,
    const PartitionCellList& cells,
    const Box& box,
    const GPU_Vector<double>& position,
    float cutoff_squared,
    int required);

private:
  GPU_Vector<int> required_;
};
