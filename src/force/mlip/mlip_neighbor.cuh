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

namespace mlip
{
struct List {
  const int* NN;
  const int* NL; // NL[k*N + i] is the k-th neighbor of i
};

template <class T>
struct Graph {
  const int* edge_index; // [2,E]: source (neighbor), destination (center)
  const T* edge_vector;  // [E,3]: minimum-image displacement source - destination
  int num_edges;
  const int* offsets; // [N+1]: destination CSR, offsets[N] == E
};

class NeighborLists
{
public:
  List
  get(int N, double rc, Box& box, const GPU_Vector<double>& pos, bool filter, int capacity = 0);
  void invalidate() { neighbor_.invalidate(); }
  template <class T>
  Graph<T> graph(int N, const Box& box, const GPU_Vector<double>& pos, List list);

private:
  Neighbor neighbor_;
  int capacity_ = -1;
  GPU_Vector<int> required_, counts_, indices_, offsets_, edges_;
  GPU_Vector<float> vec32_;
  GPU_Vector<double> vec64_;
  GPU_Vector<float>& vectors(float*) { return vec32_; }
  GPU_Vector<double>& vectors(double*) { return vec64_; }
  GPU_Exclusive_Scan scan_;
};
} // namespace mlip
