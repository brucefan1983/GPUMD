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

#include "mlip_neighbor.cuh"
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

namespace mlip
{
static __global__ void compact_duplicate_neighbors(const int N, const int nloc, int* NN, int* NL)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < nloc) {
    const int count = NN[n1];
    int count_unique = 0;
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[static_cast<size_t>(c) * N + n1];
      bool duplicate = false;
      for (int u = 0; u < count_unique; ++u) {
        if (NL[static_cast<size_t>(u) * N + n1] == n2) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) {
        NL[static_cast<size_t>(count_unique++) * N + n1] = n2;
      }
    }
    NN[n1] = count_unique;
  }
}

List NeighborLists::get(
  int n, double rc, Box& box, const GPU_Vector<double>& pos, bool filter, int capacity)
{
  if (box.is_small_box(rc + NEIGHBOR_SKIN)) {
    PRINT_INPUT_ERROR("MLIP minimum-image neighbor lists require a larger periodic box.");
  }
  const size_t N = n;
  if (capacity != capacity_ || neighbor_.NN.size() != N) {
    if (capacity < 0 || capacity > get_neighbor_sort_limit()) {
      PRINT_INPUT_ERROR("Invalid MLIP neighbor capacity.");
    }
    neighbor_.initialize(rc, n, 0);
    if (capacity) {
      // A fixed-size external ABI (NNAP) needs the same bound on the entire
      // candidate list as on its displacement buffers, including the skin.
      neighbor_.NL.resize(N * capacity);
    } else {
      required_.resize(1);
    }
    capacity_ = capacity;
  }
  neighbor_.find_neighbor_global(n, rc, box, pos, capacity ? nullptr : required_.data());
  if (!filter)
    return {neighbor_.NN.data(), neighbor_.NL.data()};
  if (counts_.size() != neighbor_.NN.size()) {
    counts_.resize(neighbor_.NN.size());
  }
  if (indices_.size() != neighbor_.NL.size()) {
    indices_.resize(neighbor_.NL.size());
  }
  neighbor_.find_local_neighbor_from_global(n, rc, box, pos, counts_, indices_);
  // Preserve the original DP guard for small wrapped cell grids.
  int bins[3];
  box.get_num_bins(get_buffered_cell_size(rc + NEIGHBOR_SKIN), bins);
  if ((box.pbc_x && bins[0] < 5) || (box.pbc_y && bins[1] < 5) || (box.pbc_z && bins[2] < 5)) {
    compact_duplicate_neighbors<<<(n - 1) / 128 + 1, 128>>>(n, n, counts_.data(), indices_.data());
    GPU_CHECK_KERNEL
  }
  return {counts_.data(), indices_.data()};
}

// Materialize the compact edge schema from GPUMD's neighbor list (NN, NL).
// For each local atom n1 and each of its NN[n1] neighbors n2 (a local index),
// emit one edge (src = n2, dst = n1) with the minimum-image bond vector
// r(n2) - r(n1).  ``edge_index`` is the flattened [2, nedge] graph:
// [0, nedge) holds the source row, [nedge, 2 * nedge) the destination row.
// Displacement stays in double precision and is converted when it is stored.
template <typename Vec>
static __global__ void fill_edges(
  const int N,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const int* __restrict__ edge_offset,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const Box box,
  const int nedge,
  int* edge_index,
  Vec* edge_vec)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int count = NN[n1];
    const int base = edge_offset[n1];
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[static_cast<size_t>(c) * N + n1];
      double x12 = x[n2] - x1;
      double y12 = y[n2] - y1;
      double z12 = z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      const size_t e = base + c;
      edge_index[e] = n2;
      edge_index[nedge + e] = n1;
      edge_vec[e * 3] = static_cast<Vec>(x12);
      edge_vec[e * 3 + 1] = static_cast<Vec>(y12);
      edge_vec[e * 3 + 2] = static_cast<Vec>(z12);
    }
  }
}

template <class T>
Graph<T> NeighborLists::graph(int N, const Box& box, const GPU_Vector<double>& pos, List list)
{
  const auto total =
    thrust::reduce(thrust::device, list.NN, list.NN + N, 0LL, thrust::plus<long long>());
  if (total > INT_MAX)
    PRINT_INPUT_ERROR("MLIP graph exceeds 32-bit edge offsets.");
  const int E = static_cast<int>(total);
  if (offsets_.size() < size_t(N) + 1)
    offsets_.resize(size_t(N) + 1);
  scan_.run(list.NN, offsets_.data(), N, nullptr);
  offsets_.copy_from_host(&E, 1, N);
  if (!E)
    return {nullptr, nullptr, 0, offsets_.data()};
  auto& vec = vectors(static_cast<T*>(nullptr));
  if (edges_.size() < size_t(E) * 2)
    edges_.resize(size_t(E) * 2);
  if (vec.size() < size_t(E) * 3)
    vec.resize(size_t(E) * 3);
  fill_edges<T><<<(N - 1) / 128 + 1, 128>>>(
    N,
    list.NN,
    list.NL,
    offsets_.data(),
    pos.data(),
    pos.data() + N,
    pos.data() + 2 * N,
    box,
    E,
    edges_.data(),
    vec.data());
  GPU_CHECK_KERNEL
  return {edges_.data(), vec.data(), E, offsets_.data()};
}

template Graph<float> NeighborLists::graph<float>(int, const Box&, const GPU_Vector<double>&, List);
template Graph<double>
NeighborLists::graph<double>(int, const Box&, const GPU_Vector<double>&, List);
} // namespace mlip
