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
  Alexander Stukowski: OVITO crystal recognition, cluster analysis, and reference lattices.
  OpenAI Codex: CUDA neighborhood classification and integration with GPUMD.
------------------------------------------------------------------------------*/

// SPDX-License-Identifier: MIT
// Copyright 2009-2019 Alexander Stukowski and Technische Universitaet Darmstadt.
// GPUMD CUDA structure recognition, adapted from the OVITO 5c2fa55c DXA
// nearest-neighbor and StructureAnalysis algorithms under NOTICES.txt.
#include "analysis.cuh"
#include "device.cuh"
#include "geometry.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cuda_runtime.h>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace dxa_accel
{
constexpr int max_neighbors = 16;
constexpr int max_tree_depth = 17; // NearestNeighborFinder.cpp TREE_DEPTH_LIMIT
struct Vec {
  double x, y, z;
};
struct Node {
  Vec lo, hi;
  double split;
  int dim, child[2], head;
};
struct Atom {
  Vec pos;
  int next;
};
struct Config {
  Vec images[27], normals[3], inverse[3], origin, columns[3], translation;
  int nimages, capacity, lattice, periodic[3];
  bool planar;
  double close_packed_factor;
  unsigned reference_bonds[6][16];
  int reference_cna[6][16];
};
struct Tree {
  std::vector<Node> nodes;
  std::vector<Atom> atoms;
  Config config{};
};
struct Neighbor {
  Vec delta;
  double distance2;
  int id;
};
struct Neighborhood {
  Neighbor items[max_neighbors];
  int count;
};
struct Result {
  double cutoff;
  int type, count, ids[max_neighbors], invalid_dimension;
};
} // namespace dxa_accel

// Derived from OVITO's NearestNeighborFinder, BoundedPriorityQueue, CNA and DXA.

#if defined(__CUDACC__)
#define DXA_HD __host__ __device__ inline
#else
#define DXA_HD inline
#endif

namespace dxa_accel
{
DXA_HD Vec sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
DXA_HD Vec add(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
DXA_HD double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
DXA_HD double component(Vec a, int d) { return d == 0 ? a.x : (d == 1 ? a.y : a.z); }
DXA_HD double minimum_distance2(const Config& cfg, const Node& node, Vec q)
{
  Vec a = sub(node.lo, q), b = sub(q, node.hi);
  double dist = 0;
  for (int d = 0; d < 3; ++d) {
    double x = dot(cfg.normals[d], a), y = dot(cfg.normals[d], b);
    if (x > dist)
      dist = x;
    if (y > dist)
      dist = y;
  }
  return dist * dist;
}

// Match OVITO's max-heap insertion, including its choice in distance ties.
DXA_HD void insert(Neighborhood& heap, int capacity, Neighbor n)
{
  if (heap.count == capacity) {
    if (n.distance2 >= heap.items[0].distance2)
      return;
    int hole = 0, child = 1;
    while (child < heap.count) {
      if (child + 1 < heap.count && heap.items[child].distance2 < heap.items[child + 1].distance2)
        ++child;
      if (heap.items[child].distance2 < n.distance2)
        break;
      heap.items[hole] = heap.items[child];
      hole = child;
      child = 2 * hole + 1;
    }
    heap.items[hole] = n;
  } else {
    int hole = heap.count++;
    while (hole > 0) {
      int parent = (hole - 1) / 2;
      if (n.distance2 < heap.items[parent].distance2)
        break;
      heap.items[hole] = heap.items[parent];
      hole = parent;
    }
    heap.items[hole] = n;
  }
}

DXA_HD void
query(const Config& cfg, const Node* nodes, const Atom* atoms, int atom, Neighborhood& heap)
{
  heap.count = 0;
  for (int im = 0; im < cfg.nimages; ++im) {
    Vec q = sub(atoms[atom].pos, cfg.images[im]);
    if (
      heap.count == cfg.capacity && heap.items[0].distance2 <= minimum_distance2(cfg, nodes[0], q))
      continue;
    Vec qr = {
      dot(cfg.inverse[0], q) + cfg.origin.x,
      dot(cfg.inverse[1], q) + cfg.origin.y,
      dot(cfg.inverse[2], q) + cfg.origin.z};
    int stack[max_tree_depth + 1], pending = 0, cur = 0;
    for (;;) {
      while (nodes[cur].dim >= 0) {
        const Node& node = nodes[cur];
        int near = component(qr, node.dim) < node.split ? 0 : 1;
        stack[pending++] = node.child[1 - near];
        cur = node.child[near];
      }
      for (int j = nodes[cur].head; j >= 0; j = atoms[j].next) {
        Vec delta = sub(atoms[j].pos, q);
        double d2 = dot(delta, delta);
        if (d2 != 0)
          insert(heap, cfg.capacity, {delta, d2, j});
      }
      do {
        if (pending == 0) {
          cur = -1;
          break;
        }
        cur = stack[--pending];
      } while (heap.count == cfg.capacity &&
               heap.items[0].distance2 <= minimum_distance2(cfg, nodes[cur], q));
      if (cur < 0)
        break;
    }
  }
  // All supported query sizes are <=16, matching the stable insertion-sort
  // base case of the reference implementation's std::sort.
  for (int i = 1; i < heap.count; ++i) {
    Neighbor item = heap.items[i];
    int j = i;
    while (j > 0 && item.distance2 < heap.items[j - 1].distance2) {
      heap.items[j] = heap.items[j - 1];
      --j;
    }
    heap.items[j] = item;
  }
}

DXA_HD int bits(unsigned x)
{
#ifdef __CUDA_ARCH__
  return __popc(x);
#else
  int n = 0;
  while (x) {
    x &= x - 1;
    ++n;
  }
  return n;
#endif
}
DXA_HD void bond(unsigned* adj, int i, int j)
{
  adj[i] |= 1u << j;
  adj[j] |= 1u << i;
}
// The historical CNA "chain length" counts edges in the largest connected
// bond component. Sum the degrees of its vertices and divide by two.
DXA_HD void bond_signature(const unsigned* adj, int n, unsigned common, int& edges, int& chain)
{
  edges = 0;
  chain = 0;
  unsigned remaining = common;
  while (remaining) {
    unsigned frontier = remaining & (0u - remaining), seen = 0;
    int degree = 0;
    while (frontier) {
      seen |= frontier;
      unsigned next = 0;
      for (int i = 0; i < n; ++i)
        if (frontier & (1u << i)) {
          unsigned nbr = adj[i] & common;
          next |= nbr;
          degree += bits(nbr);
        }
      frontier = next & ~seen;
    }
    int local = degree / 2;
    edges += local;
    if (local > chain)
      chain = local;
    remaining &= ~seen;
  }
}

// Depth-first in increasing candidate order is the first lexicographic valid
// template permutation, the same one accepted by StructureAnalysis.
DXA_HD bool
match(const Config& cfg, int type, int n, const int* signatures, const unsigned* adj, int* map)
{
  int depth = 0, candidate = 0;
  unsigned used = 0;
  while (depth >= 0) {
    bool found = false;
    for (; candidate < n; ++candidate) {
      if ((used & (1u << candidate)) || cfg.reference_cna[type][depth] != signatures[candidate])
        continue;
      int k = 0;
      while (k < depth &&
             ((adj[candidate] >> map[k]) & 1u) == ((cfg.reference_bonds[type][depth] >> k) & 1u))
        ++k;
      if (k == depth) {
        found = true;
        break;
      }
    }
    if (found) {
      map[depth] = candidate;
      used |= 1u << candidate;
      if (++depth == n)
        return true;
      candidate = 0;
    } else {
      if (--depth < 0)
        break;
      used &= ~(1u << map[depth]);
      candidate = map[depth] + 1;
    }
  }
  return false;
}

// Execute all neighbor searches, CNA and template matching for one atom.
DXA_HD void
classify_atom(const Config& cfg, const Node* nodes, const Atom* atoms, int atom, Result& out)
{
  out.type = 0;
  out.count = 0;
  out.cutoff = 0;
  out.invalid_dimension = -1;
  bool diamond = cfg.lattice == 4 || cfg.lattice == 5;
  int n = diamond ? 16 : (cfg.lattice == 3 ? 14 : 12);
  Neighborhood primary;
  query(cfg, nodes, atoms, atom, primary);
  if (primary.count < n)
    return;
  unsigned adj[16] = {};
  Vec vectors[16];
  int ids[16], signatures[16], mapping[16];
  double scale = 0, cutoff = 0;
  if (diamond) {
    int next = 4;
    for (int i = 0; i < 4; ++i) {
      vectors[i] = primary.items[i].delta;
      ids[i] = primary.items[i].id;
      Neighborhood second;
      query(cfg, nodes, atoms, ids[i], second);
      if (second.count < 4)
        return;
      for (int j = 0; j < 4; ++j) {
        Vec v = add(vectors[i], second.items[j].delta);
        if (
          second.items[j].id == atom && fabs(v.x) <= 1e-12 && fabs(v.y) <= 1e-12 &&
          fabs(v.z) <= 1e-12)
          continue;
        if (next == 16)
          return;
        vectors[next] = v;
        ids[next] = second.items[j].id;
        bond(adj, i, next++);
      }
      if (next != i * 3 + 7)
        return;
    }
    for (int i = 4; i < 16; ++i)
      scale += sqrt(dot(vectors[i], vectors[i]));
    cutoff = scale / 12 * 1.2071068;
  } else {
    int scale_count = (cfg.lattice == 3) ? 8 : 12;
    for (int i = 0; i < scale_count; ++i)
      scale += sqrt(primary.items[i].distance2);
    scale /= scale_count;
    cutoff = cfg.lattice == 3 ? scale / (sqrt(3.0) / 2.0) * 0.5 * (1.0 + sqrt(2.0))
                              : scale * cfg.close_packed_factor * 0.5;
    if (primary.count > n && primary.items[n].distance2 <= cutoff * cutoff)
      return;
    for (int i = 0; i < n; ++i) {
      vectors[i] = primary.items[i].delta;
      ids[i] = primary.items[i].id;
    }
  }
  double cutoff2 = cutoff * cutoff;
  for (int i = diamond ? 4 : 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      Vec diff = sub(vectors[i], vectors[j]);
      if (dot(diff, diff) <= cutoff2)
        bond(adj, i, j);
    }
  int counts[3] = {}, type = 0;
  for (int i = 0; i < n; ++i) {
    int c = bits(adj[i]), e = 0, chain = 0, s = -1;
    if (diamond && i < 4) {
      if (c != 3)
        return;
      signatures[i] = 0;
      continue;
    }
    if (diamond && c != 5)
      return;
    if (!diamond && c != 4 && !(cfg.lattice == 3 && c == 6))
      return;
    bond_signature(adj, n, adj[i], e, chain);
    if (diamond && e == 4) {
      if (chain == 3)
        s = 1;
      else if (chain == 4)
        s = 2;
    } else if (cfg.lattice == 3) {
      if (c == 4 && e == 4 && chain == 4)
        s = 1;
      if (c == 6 && e == 6 && chain == 6)
        s = 0;
    } else if (!diamond && e == 2) {
      if (chain == 1)
        s = 0;
      else if (chain == 2)
        s = 1;
    }
    if (s < 0)
      return;
    signatures[i] = s;
    ++counts[s];
  }
  if (diamond) {
    if (counts[1] == 12 && (cfg.planar || cfg.lattice == 4))
      type = 4;
    else if (counts[1] == 6 && counts[2] == 6 && (cfg.planar || cfg.lattice == 5))
      type = 5;
  } else if (cfg.lattice == 3) {
    if (counts[0] == 8 && counts[1] == 6)
      type = 3;
  } else {
    if (counts[0] == 12 && (cfg.planar || cfg.lattice == 1))
      type = 1;
    else if (counts[0] == 6 && counts[1] == 6 && (cfg.planar || cfg.lattice == 2))
      type = 2;
  }
  if (!type || !match(cfg, type, n, signatures, adj, mapping))
    return;
  for (int i = 0; i < n; ++i) {
    int j = mapping[i];
    for (int dim = 0; dim < 3; ++dim)
      if (cfg.periodic[dim] && fabs(dot(cfg.inverse[dim], vectors[j])) >= 0.5 + 1e-12) {
        out.invalid_dimension = dim;
        return;
      }
    out.ids[i] = ids[j];
  }
  out.cutoff = cutoff;
  out.count = n;
  out.type = type;
}
} // namespace dxa_accel
#undef DXA_HD

// Ordered construction of the DXA neighbor tree. Children created by splitting
// start with a zero insertion counter, including when they inherit atoms. This
// detail of OVITO's NearestNeighborFinder controls the order of distance ties.

namespace dxa_accel
{
#ifdef __CUDACC__
#define TREE_FN __device__
#else
#define TREE_FN
#endif
TREE_FN inline double& axis(Vec& v, int d) { return d == 0 ? v.x : (d == 1 ? v.y : v.z); }
TREE_FN inline Vec reduced(const Config& c, Vec p)
{
  return {
    dot(c.inverse[0], p) + c.origin.x,
    dot(c.inverse[1], p) + c.origin.y,
    dot(c.inverse[2], p) + c.origin.z};
}
TREE_FN inline Vec absolute(const Config& c, Vec p)
{
  Vec r = c.translation;
  for (int d = 0; d < 3; ++d)
    axis(r, d) = component(c.columns[0], d) * p.x + component(c.columns[1], d) * p.y +
                 component(c.columns[2], d) * p.z + component(c.translation, d);
  return r;
}
TREE_FN inline void splitNode(const Config& c, Node* nodes, Atom* atoms, int id, int dim, int& used)
{
  Node& n = nodes[id];
  double middle = (component(n.lo, dim) + component(n.hi, dim)) * 0.5;
  n.dim = dim;
  n.split = middle;
  n.child[0] = used++;
  n.child[1] = used++;
  for (int i = 0; i < 2; ++i) {
    auto& ch = nodes[n.child[i]];
    ch = {n.lo, n.hi, 0, -1, {0, 0}, -1};
    axis(i == 0 ? ch.hi : ch.lo, dim) = middle;
  }
  int a = n.head;
  n.head = -1;
  while (a != -1) {
    int next = atoms[a].next;
    int side = dot(c.inverse[dim], atoms[a].pos) + component(c.origin, dim) < middle ? 0 : 1;
    auto& ch = nodes[n.child[side]];
    atoms[a].next = ch.head;
    ch.head = a;
    a = next;
  }
}
TREE_FN inline int buildTree(const Config& c, Node* nodes, int* counters, Atom* atoms, int n)
{
  Vec lo{0, 0, 0}, hi{1, 1, 1};
  if (!c.periodic[0] || !c.periodic[1] || !c.periodic[2])
    for (int i = 0; i < n; ++i) {
      auto r = reduced(c, atoms[i].pos);
      for (int d = 0; d < 3; ++d)
        if (!c.periodic[d]) {
          double x = component(r, d);
          if (x < component(lo, d))
            axis(lo, d) = x;
          else if (x > component(hi, d))
            axis(hi, d) = x;
        }
    }
  nodes[0] = {lo, hi, 0, -1, {0, 0}, -1};
  int used = 1;
  for (int i = 0; i < 7; ++i)
    splitNode(c, nodes, atoms, i, i == 0 ? 0 : (i < 3 ? 1 : 2), used);
  for (int i = 0; i < used; ++i)
    counters[i] = 0;
  for (int i = 0; i < n; ++i) {
    Vec p = atoms[i].pos, r = reduced(c, p);
    for (int d = 0; d < 3; ++d)
      if (c.periodic[d]) {
        double s = floor(component(r, d));
        if (s) {
          axis(r, d) -= s;
          p.x -= s * c.columns[d].x;
          p.y -= s * c.columns[d].y;
          p.z -= s * c.columns[d].z;
        }
      }
    atoms[i].pos = p;
    int id = 0, depth = 0;
    while (nodes[id].dim >= 0) {
      auto& t = nodes[id];
      id = t.child[component(r, t.dim) < t.split ? 0 : 1];
      ++depth;
    }
    auto& t = nodes[id];
    atoms[i].next = t.head;
    t.head = i;
    if (++counters[id] > 8 && depth < max_tree_depth) {
      double maxWidth = 0;
      int dim = 0;
      for (int j = 0; j < 3; ++j) {
        double w = component(t.hi, j) - component(t.lo, j);
        double width = dot(c.columns[j], c.columns[j]) * w * w;
        if (width > maxWidth) {
          maxWidth = width;
          dim = j;
        }
      }
      counters[used] = counters[used + 1] = 0;
      splitNode(c, nodes, atoms, id, dim, used);
    }
  }
  for (int i = 0; i < used; ++i) {
    nodes[i].lo = absolute(c, nodes[i].lo);
    nodes[i].hi = absolute(c, nodes[i].hi);
  }
  return used;
}
inline size_t treeCapacity(size_t n) { return 15 + 2 * (n / 9); }
} // namespace dxa_accel

// CUDA dispatch for exact OVITO local structure recognition.

namespace dxa_accel
{
namespace
{
void check(cudaError_t code, const char* operation)
{
  if (code != cudaSuccess)
    PRINT_INPUT_ERROR(
      (std::string("DXA CUDA ") + operation + ": " + cudaGetErrorString(code)).c_str());
}

__global__ void build_neighbor_tree(Config cfg, Node* nodes, int* counts, Atom* atoms, int n)
{
  buildTree(cfg, nodes, counts, atoms, n);
}
__global__ void structure_kernel(
  Config cfg,
  const Node* nodes,
  const Atom* atoms,
  int offset,
  int count,
  Result* result,
  unsigned long long* maximum)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    classify_atom(cfg, nodes, atoms, offset + i, result[i]);
    // Nonnegative binary64 values have the same ordering as their bit strings.
    if (result[i].cutoff > 0)
      atomicMax(maximum, static_cast<unsigned long long>(__double_as_longlong(result[i].cutoff)));
  }
}
} // namespace
double classify(const Tree& tree, std::vector<Result>& results)
{
  int device;
  check(cudaGetDevice(&device), "device query");
  const size_t n = tree.atoms.size(), chunk = std::min(n, size_t(65536));
  compact_dxa::DeviceArray<Node> nodes(treeCapacity(n));
  compact_dxa::DeviceArray<int> counters(treeCapacity(n));
  compact_dxa::DeviceArray<Atom> atoms(n);
  compact_dxa::DeviceArray<Result> output(chunk);
  compact_dxa::DeviceArray<unsigned long long> maximum(1);
  check(cudaMemset(maximum.data(), 0, sizeof(double)), "clear maximum neighbor radius");

  check(
    cudaMemcpy(atoms.data(), tree.atoms.data(), n * sizeof(Atom), cudaMemcpyHostToDevice),
    "positions upload");
  build_neighbor_tree<<<1, 1>>>(tree.config, nodes.data(), counters.data(), atoms.data(), int(n));
  check(cudaGetLastError(), "neighbor tree construction");
  results.resize(n);
  for (size_t offset = 0; offset < n; offset += chunk) {
    const int count = int(std::min(chunk, n - offset));
    structure_kernel<<<(count + 63) / 64, 64>>>(
      tree.config, nodes.data(), atoms.data(), int(offset), count, output.data(), maximum.data());
    check(cudaGetLastError(), "structure search/classification launch");
    check(
      cudaMemcpy(
        results.data() + offset, output.data(), count * sizeof(Result), cudaMemcpyDeviceToHost),
      "structure classification result");
  }
  double cutoff;
  check(
    cudaMemcpy(&cutoff, maximum.data(), sizeof(double), cudaMemcpyDeviceToHost),
    "maximum neighbor radius");
  return cutoff;
}
} // namespace dxa_accel

// Port of StructureAnalysis::buildClusters and ::connectClusters from OVITO 5c2.

#ifdef __CUDACC__
#define CL_FN __host__ __device__ inline
#else
#define CL_FN inline
#endif
namespace native_clusters
{
CL_FN double determinant(const Mat& a)
{
  const auto& m = a.v;
  return (m[0][0] * m[1][1] - m[1][0] * m[0][1]) * m[2][2] -
         (m[0][0] * m[2][1] - m[2][0] * m[0][1]) * m[1][2] +
         (m[1][0] * m[2][1] - m[2][0] * m[1][1]) * m[0][2];
}
CL_FN bool inverse(const Mat& a, Mat& b, double epsilon = 1e-12)
{
  const double d = determinant(a);
  if (fabs(d) <= epsilon)
    return false;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      int r = (j + 1) % 3, rr = (j + 2) % 3, c = (i + 1) % 3, cc = (i + 2) % 3;
      b.v[i][j] = (a.v[r][c] * a.v[rr][cc] - a.v[r][cc] * a.v[rr][c]) / d;
    }
  return true;
}
CL_FN Mat multiply(const Mat& a, const Mat& b)
{
  Mat out;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      out.v[r][c] = a.v[r][0] * b.v[0][c] + a.v[r][1] * b.v[1][c] + a.v[r][2] * b.v[2][c];
  return out;
}
CL_FN bool equal(const Mat& a, const Mat& b, double tol)
{
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (fabs(a.v[i][j] - b.v[i][j]) > tol)
        return false;
  return true;
}
CL_FN bool orthogonal(const Mat& a)
{
  for (int i = 0; i < 3; ++i)
    for (int j = i; j < 3; ++j) {
      double d = a.v[0][i] * a.v[0][j] + a.v[1][i] * a.v[1][j] + a.v[2][i] * a.v[2][j];
      if (fabs(d - (i == j ? 1. : 0.)) > 1e-12)
        return false;
    }
  return true;
}
CL_FN Vec displacement(const Cell& cell, Vec a, Vec b)
{
  Vec v{{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2]}}, result = v;
  for (int k = 0; k < 3; ++k)
    if (cell.pbc[k]) {
      const double* row = cell.inv.v[k];
      double shift = floor(row[0] * v.v[0] + row[1] * v.v[1] + row[2] * v.v[2] + 0.5);
      if (shift != 0.)
        for (int i = 0; i < 3; ++i)
          result.v[i] -= shift * cell.h.v[i][k];
    }
  return result;
}
CL_FN bool overlap(
  const Input& f, const Work& w, int atom, int ni, int neighbor, bool connect, Mat& transition)
{
  const Lattice& l = f.lattices[f.types[atom]];
  const Lattice& other = f.lattices[f.types[neighbor]];
  const int* perm = f.sym[l.sym_start + w.perms[atom]].perm;
  const int* second_perm = f.sym[other.sym_start + w.perms[neighbor]].perm;
  const int* row = w.neighbors + size_t(atom) * f.width;
  const int* row2 = w.neighbors + size_t(neighbor) * f.width;
  Mat a, b, inv;
  Vec center = f.vectors[l.vector_start + perm[ni]];
  for (int k = 0; k < 3; ++k) {
    int common_atom = atom;
    Vec v{};
    if (k < 2) {
      int slot = l.common[ni][k];
      common_atom = row[slot];
      v = f.vectors[l.vector_start + perm[slot]];
    }
    int j = 0;
    while (j < f.width && row2[j] != -1 && row2[j] != common_atom)
      ++j;
    if (j == f.width || row2[j] != common_atom)
      return false;
    Vec v2 = f.vectors[other.vector_start + (connect ? second_perm[j] : j)];
    for (int d = 0; d < 3; ++d) {
      a.v[d][k] = v.v[d] - center.v[d];
      b.v[d][k] = v2.v[d];
    }
  }
  if (!inverse(connect ? a : b, inv))
    return false;
  transition = multiply(connect ? b : a, inv);
  return true;
}

// Process seeds and the BFS in the original order. This preserves which valid
// orientation a shared neighbor receives and the addition order of V and W.
CL_FN Sizes calculate(const Input& f, const Work& w)
{
  Sizes sizes{1, 0, 0};
  for (int i = 0; i < f.n; ++i) {
    w.labels[i] = 0;
    w.perms[i] = 0;
  }
  for (int seed = 0; seed < f.n; ++seed) {
    int type = f.types[seed];
    if (!type || w.labels[seed])
      continue;
    if (sizes.clusters == w.cluster_capacity) {
      sizes.status = 1;
      return sizes;
    }
    int id = sizes.clusters++;
    Cluster& group = w.clusters[id];
    group.type = type;
    group.count = 1;
    group.symmetry = 0;
    group.head = -1;
    const Lattice& l = f.lattices[type];
    Mat v{}, world{};
    int head = 0, tail = 1;
    w.queue[0] = seed;
    w.labels[seed] = id;
    while (head < tail) {
      int atom = w.queue[head++];
      const int* perm = f.sym[l.sym_start + w.perms[atom]].perm;
      for (int j = 0; j < l.count; ++j) {
        int neighbor = w.neighbors[size_t(atom) * f.width + j];
        if (neighbor < 0 || neighbor >= f.n) {
          sizes.status = 4;
          return sizes;
        }
        Vec ideal = f.vectors[l.vector_start + perm[j]];
        Vec spatial = displacement(f.cell, f.xyz[neighbor], f.xyz[atom]);
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            v.v[r][c] += ideal.v[c] * ideal.v[r];
            world.v[r][c] += ideal.v[c] * spatial.v[r];
          }
        if (w.labels[neighbor] || f.types[neighbor] != type)
          continue;
        Mat tm;
        if (!overlap(f, w, atom, j, neighbor, false, tm))
          continue;
        for (int k = 0; k < l.nsym; ++k)
          if (equal(f.sym[l.sym_start + k].transform, tm, 1e-4)) {
            w.labels[neighbor] = id;
            w.perms[neighbor] = k;
            w.queue[tail++] = neighbor;
            ++group.count;
            break;
          }
      }
    }
    Mat inv;
    if (!inverse(v, inv, 0.)) {
      sizes.status = 3;
      return sizes;
    }
    Mat initial = multiply(world, inv);
    group.orientation = initial;
    if (type == f.crystal && f.npreferred) {
      double best = DBL_MAX;
      for (int k = 0; k < l.nsym; ++k) {
        if (!inverse(f.sym[l.sym_start + k].transform, inv, 0.)) {
          sizes.status = 3;
          return sizes;
        }
        Mat orient = multiply(initial, inv);
        double scale = pow(fabs(determinant(orient)), 1.0 / 3.0);
        for (int t = 0; t < f.npreferred; ++t) {
          double deviation = 0;
          for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
              deviation += fabs(orient.v[r][c] / scale - f.preferred[t].v[r][c]);
          if (deviation < best) {
            best = deviation;
            group.symmetry = k;
            group.orientation = orient;
          }
        }
      }
    }
  }
  for (int atom = 0; atom < f.n; ++atom)
    if (w.labels[atom]) {
      const Cluster& g = w.clusters[w.labels[atom]];
      if (g.symmetry) {
        const Lattice& l = f.lattices[g.type];
        w.perms[atom] = f.inverse_products[l.product_start + w.perms[atom] * l.nsym + g.symmetry];
      }
    }
  for (int atom = 0; atom < f.n; ++atom) {
    int id = w.labels[atom];
    if (!id)
      continue;
    Cluster& group = w.clusters[id];
    const int* row = w.neighbors + size_t(atom) * f.width;
    for (int j = 0; j < f.lattices[group.type].count; ++j) {
      int n = row[j], other = w.labels[n];
      if (other == id)
        continue;
      if (!other) {
        int* row2 = w.neighbors + size_t(n) * f.width;
        for (int k = 0; k < f.width; ++k)
          if (row2[k] == -1) {
            row2[k] = atom;
            break;
          }
        continue;
      }
      int ref = group.head;
      while (ref >= 0) {
        Transition& t = w.transitions[ref / 2];
        if (t.ends[1 - ref % 2] == other) {
          ++t.area;
          break;
        }
        ref = t.next[ref % 2];
      }
      if (ref >= 0)
        continue;
      Mat tm;
      if (!overlap(f, w, atom, j, n, true, tm) || !orthogonal(tm))
        continue;
      if (sizes.transitions == w.transition_capacity) {
        sizes.status = 2;
        return sizes;
      }
      int i = sizes.transitions++;
      Transition& t = w.transitions[i];
      t.ends[0] = id;
      t.ends[1] = other;
      t.area = 1;
      t.matrix = tm;
      if (!inverse(tm, t.reverse, 0.0)) {
        sizes.status = 3;
        return sizes;
      }
      t.next[0] = group.head;
      t.next[1] = w.clusters[other].head;
      group.head = 2 * i;
      w.clusters[other].head = 2 * i + 1;
    }
  }
  return sizes;
}
} // namespace native_clusters

namespace native_clusters
{
namespace
{
void check(cudaError_t e, const char* op)
{
  if (e != cudaSuccess)
    PRINT_INPUT_ERROR(
      (std::string("DXA CUDA clusters ") + op + ": " + cudaGetErrorString(e)).c_str());
}

__global__ void buildConnectClusters(Input f, Work w, Sizes* sizes) { *sizes = calculate(f, w); }
} // namespace
Result classify(const Frame& f)
{
  const int n = int(f.xyz.size());
  compact_dxa::DeviceArray<Vec> xyz(f.xyz), vectors(f.vectors);
  compact_dxa::DeviceArray<int> types(f.types), products(f.inverse_products), labels(n), perms(n),
    queue(n);
  compact_dxa::DeviceArray<Mat> preferred(f.preferred);
  compact_dxa::DeviceArray<Lattice> lattices(f.lattices);
  compact_dxa::DeviceArray<Symmetry> sym(f.sym);
  Input in{
    n,
    f.width,
    f.crystal,
    int(f.preferred.size()),
    f.cell,
    xyz.data(),
    vectors.data(),
    types.data(),
    products.data(),
    lattices.data(),
    sym.data(),
    preferred.data()};
  compact_dxa::DeviceArray<Sizes> sizes(1);
  int cc = std::max(4, n / 128 + 4), tc = cc;
  for (;;) {
    compact_dxa::DeviceArray<int> neighbors(f.neighbors);
    compact_dxa::DeviceArray<Cluster> clusters(cc);
    compact_dxa::DeviceArray<Transition> trans(tc);
    Work w{
      neighbors.data(),
      labels.data(),
      perms.data(),
      queue.data(),
      clusters.data(),
      trans.data(),
      cc,
      tc};
    buildConnectClusters<<<1, 1>>>(in, w, sizes.data());
    check(cudaGetLastError(), "BFS launch");
    Sizes s;
    check(cudaMemcpy(&s, sizes.data(), sizeof(s), cudaMemcpyDeviceToHost), "BFS result");
    if (s.status == 1 && cc <= std::numeric_limits<int>::max() / 2) {
      cc *= 2;
      continue;
    }
    if (s.status == 2 && tc <= std::numeric_limits<int>::max() / 4) {
      tc *= 2;
      continue;
    }
    if (s.status)
      PRINT_INPUT_ERROR(
        ("DXA native cluster graph is invalid: " + std::to_string(s.status)).c_str());
    Result r;
    r.neighbors = neighbors.download(f.neighbors.size());
    r.labels = labels.download(n);
    r.perms = perms.download(n);
    r.clusters = clusters.download(s.clusters);
    r.transitions = trans.download(s.transitions);
    return r;
  }
}
} // namespace native_clusters

// Alexander Stukowski: original OVITO crystal environments and symmetry ordering.
// Reference values from StructureAnalysis::initializeListOfStructures(), commit 5c2fa55c.

namespace
{
static constexpr native_clusters::Lattice lattices[] = {
  {0, 0, 0, 0, 0, {}},
  {12,
   0,
   0,
   48,
   0,
   {{1, 2},
    {0, 2},
    {0, 1},
    {4, 5},
    {3, 5},
    {3, 4},
    {1, 8},
    {2, 8},
    {1, 6},
    {2, 7},
    {0, 6},
    {0, 9}}},
  {12,
   12,
   48,
   24,
   2304,
   {{4, 7},
    {2, 5},
    {1, 4},
    {2, 4},
    {0, 3},
    {1, 2},
    {3, 5},
    {0, 3},
    {0, 4},
    {0, 8},
    {6, 7},
    {1, 5}}},
  {14,
   30,
   72,
   48,
   2880,
   {{1, 2},
    {0, 3},
    {0, 5},
    {1, 4},
    {0, 3},
    {1, 2},
    {3, 5},
    {2, 4},
    {0, 2},
    {1, 3},
    {0, 1},
    {3, 4},
    {0, 1},
    {2, 5}}},
  {16,
   44,
   120,
   48,
   5184,
   {{5, 8},
    {9, 11},
    {4, 6},
    {7, 14},
    {2, 6},
    {0, 8},
    {2, 4},
    {3, 6},
    {0, 5},
    {1, 4},
    {0, 4},
    {1, 5},
    {2, 4},
    {1, 9},
    {3, 5},
    {3, 7}}},
  {16,
   64,
   168,
   24,
   7488,
   {{5, 6},
    {4, 9},
    {7, 8},
    {13, 14},
    {1, 8},
    {0, 6},
    {0, 5},
    {2, 6},
    {2, 4},
    {1, 4},
    {0, 5},
    {2, 7},
    {1, 4},
    {3, 4},
    {3, 7},
    {3, 5}}}};

static constexpr unsigned reference_bonds[6][16] = {
  {},
  {3078, 325, 643, 432, 2600, 1112, 1314, 780, 202, 2196, 2145, 1553},
  {912, 2340, 58, 212, 269, 2118, 1192, 1097, 531, 3329, 2752, 1570},
  {5398, 5673, 9633, 6738, 6537, 9798, 10920, 10580, 149, 106, 39, 216, 27, 228},
  {1312,
   10752,
   4176,
   49280,
   5700,
   19713,
   4500,
   49480,
   1249,
   11282,
   817,
   25122,
   41044,
   39426,
   34984,
   28808},
  {1120,
   4624,
   2432,
   57344,
   13058,
   34369,
   33953,
   18756,
   18580,
   12338,
   6241,
   5508,
   3602,
   49688,
   41352,
   24680}};

static constexpr int reference_cna[6][16] = {
  {},
  {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
  {1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0},
  {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1},
  {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
  {0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1}};

static constexpr native_clusters::Vec ideal_vectors[] = {
  {{0.5, 0.5, 0}},
  {{0, 0.5, 0.5}},
  {{0.5, 0, 0.5}},
  {{-0.5, -0.5, 0}},
  {{0, -0.5, -0.5}},
  {{-0.5, 0, -0.5}},
  {{-0.5, 0.5, 0}},
  {{0, -0.5, 0.5}},
  {{-0.5, 0, 0.5}},
  {{0.5, -0.5, 0}},
  {{0, 0.5, -0.5}},
  {{0.5, 0, -0.5}},
  {{0.35355339059327379, -0.61237243569579447, 0}},
  {{-0.70710678118654757, 0, 0}},
  {{-0.35355339059327379, 0.20412414523193148, -0.57735026918962573}},
  {{0.35355339059327379, 0.20412414523193148, -0.57735026918962573}},
  {{0, -0.40824829046386296, -0.57735026918962573}},
  {{-0.35355339059327379, 0.61237243569579447, 0}},
  {{0.35355339059327379, 0.61237243569579447, 0}},
  {{0.70710678118654757, 0, 0}},
  {{-0.35355339059327379, -0.61237243569579447, 0}},
  {{0, -0.40824829046386296, 0.57735026918962573}},
  {{0.35355339059327379, 0.20412414523193148, 0.57735026918962573}},
  {{-0.35355339059327379, 0.20412414523193148, 0.57735026918962573}},
  {{0, 0.40824829046386296, 0.57735026918962573}},
  {{-0.35355339059327379, -0.20412414523193148, -0.57735026918962573}},
  {{0.35355339059327379, -0.20412414523193148, 0.57735026918962573}},
  {{0, 0.40824829046386296, -0.57735026918962573}},
  {{0.35355339059327379, -0.20412414523193148, -0.57735026918962573}},
  {{-0.35355339059327379, -0.20412414523193148, 0.57735026918962573}},
  {{0.5, 0.5, 0.5}},
  {{-0.5, 0.5, 0.5}},
  {{0.5, 0.5, -0.5}},
  {{-0.5, -0.5, 0.5}},
  {{0.5, -0.5, 0.5}},
  {{-0.5, 0.5, -0.5}},
  {{-0.5, -0.5, -0.5}},
  {{0.5, -0.5, -0.5}},
  {{1, 0, 0}},
  {{-1, 0, 0}},
  {{0, 1, 0}},
  {{0, -1, 0}},
  {{0, 0, 1}},
  {{0, 0, -1}},
  {{0.25, 0.25, 0.25}},
  {{0.25, -0.25, -0.25}},
  {{-0.25, -0.25, 0.25}},
  {{-0.25, 0.25, -0.25}},
  {{0, -0.5, 0.5}},
  {{0.5, 0.5, 0}},
  {{-0.5, 0, 0.5}},
  {{-0.5, 0.5, 0}},
  {{0, 0.5, 0.5}},
  {{0.5, -0.5, 0}},
  {{0.5, 0, 0.5}},
  {{0.5, 0, -0.5}},
  {{-0.5, -0.5, 0}},
  {{0, -0.5, -0.5}},
  {{0, 0.5, -0.5}},
  {{-0.5, 0, -0.5}},
  {{0.25, -0.25, 0.25}},
  {{0.25, 0.25, -0.25}},
  {{-0.25, 0.25, 0.25}},
  {{-0.25, -0.25, -0.25}},
  {{-0.35355339059327379, 0.20412414523193148, -0.14433756729740643}},
  {{0, -0.40824829046386296, -0.14433756729740643}},
  {{0.35355339059327379, 0.20412414523193148, -0.14433756729740643}},
  {{0, 0, 0.4330127018922193}},
  {{0.35355339059327379, -0.61237243569579447, 0}},
  {{-0.70710678118654757, 0, 0}},
  {{-0.35355339059327379, 0.61237243569579447, 0}},
  {{0.35355339059327379, 0.61237243569579447, 0}},
  {{0.70710678118654757, 0, 0}},
  {{-0.35355339059327379, -0.61237243569579447, 0}},
  {{-0.35355339059327379, 0.20412414523193148, -0.57735026918962573}},
  {{0.35355339059327379, 0.20412414523193148, -0.57735026918962573}},
  {{0, -0.40824829046386296, -0.57735026918962573}},
  {{0, -0.40824829046386296, 0.57735026918962573}},
  {{0.35355339059327379, 0.20412414523193148, 0.57735026918962573}},
  {{-0.35355339059327379, 0.20412414523193148, 0.57735026918962573}},
  {{-0.35355339059327379, 0.20412414523193148, 0.14433756729740643}},
  {{0, -0.40824829046386296, 0.14433756729740643}},
  {{0.35355339059327379, 0.20412414523193148, 0.14433756729740643}},
  {{0, 0, -0.4330127018922193}},
  {{-0.35355339059327379, -0.20412414523193148, -0.14433756729740643}},
  {{0, 0.40824829046386296, -0.14433756729740643}},
  {{0.35355339059327379, -0.20412414523193148, -0.14433756729740643}},
  {{-0.35355339059327379, -0.20412414523193148, 0.14433756729740643}},
  {{0, 0.40824829046386296, 0.14433756729740643}},
  {{0.35355339059327379, -0.20412414523193148, 0.14433756729740643}},
  {{0, 0.40824829046386296, 0.57735026918962573}},
  {{-0.35355339059327379, -0.20412414523193148, -0.57735026918962573}},
  {{0.35355339059327379, -0.20412414523193148, 0.57735026918962573}},
  {{0, 0.40824829046386296, -0.57735026918962573}},
  {{0.35355339059327379, -0.20412414523193148, -0.57735026918962573}},
  {{-0.35355339059327379, -0.20412414523193148, 0.57735026918962573}}};

static constexpr native_clusters::Symmetry symmetry[] = {
  {{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}},
  {{{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}}, {0, 2, 1, 3, 5, 4, 9, 8, 7, 6, 11, 10}},
  {{{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}, {0, 10, 11, 3, 7, 8, 6, 4, 5, 9, 1, 2}},
  {{{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}}, {0, 11, 10, 3, 8, 7, 9, 5, 4, 6, 2, 1}},
  {{{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}}, {1, 0, 2, 4, 3, 5, 10, 9, 11, 7, 6, 8}},
  {{{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}}, {1, 2, 0, 4, 5, 3, 7, 11, 9, 10, 8, 6}},
  {{{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}}}, {1, 6, 8, 4, 9, 11, 10, 3, 5, 7, 0, 2}},
  {{{{0, 0, -1}, {1, 0, 0}, {0, 1, 0}}}, {1, 8, 6, 4, 11, 9, 7, 5, 3, 10, 2, 0}},
  {{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}}, {2, 0, 1, 5, 3, 4, 11, 6, 10, 8, 9, 7}},
  {{{{1, 0, 0}, {0, 0, 1}, {0, 1, 0}}}, {2, 1, 0, 5, 4, 3, 8, 10, 6, 11, 7, 9}},
  {{{{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}}, {2, 7, 9, 5, 10, 6, 8, 4, 3, 11, 1, 0}},
  {{{{0, 1, 0}, {0, 0, -1}, {1, 0, 0}}}, {2, 9, 7, 5, 6, 10, 11, 3, 4, 8, 0, 1}},
  {{{{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}}, {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8}},
  {{{{0, -1, 0}, {-1, 0, 0}, {0, 0, -1}}}, {3, 5, 4, 0, 2, 1, 6, 11, 10, 9, 8, 7}},
  {{{{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}}, {3, 7, 8, 0, 10, 11, 9, 1, 2, 6, 4, 5}},
  {{{{0, -1, 0}, {-1, 0, 0}, {0, 0, 1}}}, {3, 8, 7, 0, 11, 10, 6, 2, 1, 9, 5, 4}},
  {{{{0, 0, -1}, {0, -1, 0}, {-1, 0, 0}}}, {4, 3, 5, 1, 0, 2, 7, 6, 8, 10, 9, 11}},
  {{{{0, 0, -1}, {-1, 0, 0}, {0, -1, 0}}}, {4, 5, 3, 1, 2, 0, 10, 8, 6, 7, 11, 9}},
  {{{{0, 0, 1}, {0, -1, 0}, {-1, 0, 0}}}, {4, 9, 11, 1, 6, 8, 7, 0, 2, 10, 3, 5}},
  {{{{0, 0, 1}, {-1, 0, 0}, {0, -1, 0}}}, {4, 11, 9, 1, 8, 6, 10, 2, 0, 7, 5, 3}},
  {{{{0, -1, 0}, {0, 0, -1}, {-1, 0, 0}}}, {5, 3, 4, 2, 0, 1, 8, 9, 7, 11, 6, 10}},
  {{{{-1, 0, 0}, {0, 0, -1}, {0, -1, 0}}}, {5, 4, 3, 2, 1, 0, 11, 7, 9, 8, 10, 6}},
  {{{{0, -1, 0}, {0, 0, 1}, {-1, 0, 0}}}, {5, 6, 10, 2, 9, 7, 8, 0, 1, 11, 3, 4}},
  {{{{-1, 0, 0}, {0, 0, 1}, {0, -1, 0}}}, {5, 10, 6, 2, 7, 9, 11, 1, 0, 8, 4, 3}},
  {{{{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}, {6, 1, 8, 9, 4, 11, 0, 7, 2, 3, 10, 5}},
  {{{{0, -1, 0}, {1, 0, 0}, {0, 0, -1}}}, {6, 5, 10, 9, 2, 7, 3, 11, 4, 0, 8, 1}},
  {{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}}, {6, 8, 1, 9, 11, 4, 3, 2, 7, 0, 5, 10}},
  {{{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}, {6, 10, 5, 9, 7, 2, 0, 4, 11, 3, 1, 8}},
  {{{{0, 0, 1}, {-1, 0, 0}, {0, 1, 0}}}, {7, 2, 9, 10, 5, 6, 1, 11, 0, 4, 8, 3}},
  {{{{0, 0, -1}, {0, -1, 0}, {1, 0, 0}}}, {7, 3, 8, 10, 0, 11, 4, 6, 5, 1, 9, 2}},
  {{{{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}}, {7, 8, 3, 10, 11, 0, 1, 5, 6, 4, 2, 9}},
  {{{{0, 0, 1}, {0, -1, 0}, {1, 0, 0}}}, {7, 9, 2, 10, 6, 5, 4, 0, 11, 1, 3, 8}},
  {{{{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}}}, {8, 1, 6, 11, 4, 9, 2, 10, 0, 5, 7, 3}},
  {{{{0, -1, 0}, {0, 0, -1}, {1, 0, 0}}}, {8, 3, 7, 11, 0, 10, 5, 9, 4, 2, 6, 1}},
  {{{{0, -1, 0}, {0, 0, 1}, {1, 0, 0}}}, {8, 6, 1, 11, 9, 4, 5, 0, 10, 2, 3, 7}},
  {{{{-1, 0, 0}, {0, 0, -1}, {0, 1, 0}}}, {8, 7, 3, 11, 10, 0, 2, 4, 9, 5, 1, 6}},
  {{{{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}}}, {9, 2, 7, 6, 5, 10, 0, 8, 1, 3, 11, 4}},
  {{{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}}}, {9, 4, 11, 6, 1, 8, 3, 10, 5, 0, 7, 2}},
  {{{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}}, {9, 7, 2, 6, 10, 5, 3, 1, 8, 0, 4, 11}},
  {{{{0, 1, 0}, {-1, 0, 0}, {0, 0, -1}}}, {9, 11, 4, 6, 8, 1, 0, 5, 10, 3, 2, 7}},
  {{{{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}}}, {10, 0, 11, 7, 3, 8, 1, 9, 2, 4, 6, 5}},
  {{{{0, 0, -1}, {1, 0, 0}, {0, -1, 0}}}, {10, 5, 6, 7, 2, 9, 4, 8, 3, 1, 11, 0}},
  {{{{0, 0, -1}, {0, 1, 0}, {-1, 0, 0}}}, {10, 6, 5, 7, 9, 2, 1, 3, 8, 4, 0, 11}},
  {{{{0, 0, 1}, {1, 0, 0}, {0, -1, 0}}}, {10, 11, 0, 7, 8, 3, 4, 2, 9, 1, 5, 6}},
  {{{{0, 1, 0}, {0, 0, 1}, {-1, 0, 0}}}, {11, 0, 10, 8, 3, 7, 2, 6, 1, 5, 9, 4}},
  {{{{1, 0, 0}, {0, 0, -1}, {0, -1, 0}}}, {11, 4, 9, 8, 1, 6, 5, 7, 3, 2, 10, 0}},
  {{{{0, 1, 0}, {0, 0, -1}, {-1, 0, 0}}}, {11, 9, 4, 8, 6, 1, 2, 3, 7, 5, 0, 10}},
  {{{{1, 0, 0}, {0, 0, 1}, {0, -1, 0}}}, {11, 10, 0, 8, 7, 3, 5, 1, 6, 2, 4, 9}},
  {{{{1.0000000000000002, 0, 0}, {0, 1, 5.5511151231257827e-17}, {0, 0, 1}}},
   {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}},
  {{{{1.0000000000000002, 0, 0}, {0, 1, 5.5511151231257827e-17}, {-0.0, -0.0, -1}}},
   {0, 1, 11, 10, 9, 5, 6, 7, 8, 4, 3, 2}},
  {{{{-0.50000000000000011, -0.86602540378443882, 0},
     {-0.8660254037844386, 0.5, 1.1102230246251565e-16},
     {-0.0, -0.0, -1}}},
   {0, 6, 12, 17, 14, 5, 1, 8, 7, 16, 13, 15}},
  {{{{-0.50000000000000011, -0.86602540378443882, 0},
     {-0.8660254037844386, 0.5, 1.1102230246251565e-16},
     {0, 0, 1}}},
   {0, 6, 15, 13, 16, 5, 1, 8, 7, 14, 17, 12}},
  {{{{-0.50000000000000011, 0.86602540378443882, 0},
     {0.8660254037844386, 0.5, -5.5511151231257827e-17},
     {-0.0, -0.0, -1}}},
   {1, 0, 14, 12, 17, 7, 6, 5, 8, 13, 15, 16}},
  {{{{-0.50000000000000011, 0.86602540378443882, 0},
     {0.8660254037844386, 0.5, -5.5511151231257827e-17},
     {0, 0, 1}}},
   {1, 0, 16, 15, 13, 7, 6, 5, 8, 17, 12, 14}},
  {{{{-0.50000000000000011, 0.86602540378443882, 0},
     {-0.8660254037844386, -0.5, 5.5511151231257827e-17},
     {0, 0, 1}}},
   {1, 6, 3, 4, 2, 7, 0, 8, 5, 11, 9, 10}},
  {{{{-0.50000000000000011, 0.86602540378443882, 0},
     {-0.8660254037844386, -0.5, 5.5511151231257827e-17},
     {-0.0, -0.0, -1}}},
   {1, 6, 10, 9, 11, 7, 0, 8, 5, 2, 4, 3}},
  {{{{-1.0000000000000002, 0, 0}, {0, -1, -5.5511151231257827e-17}, {-0.0, -0.0, -1}}},
   {5, 7, 14, 17, 12, 0, 8, 1, 6, 15, 13, 16}},
  {{{{-1.0000000000000002, 0, 0}, {0, -1, -5.5511151231257827e-17}, {0, 0, 1}}},
   {5, 7, 16, 13, 15, 0, 8, 1, 6, 12, 17, 14}},
  {{{{0.50000000000000011, 0.86602540378443882, 0},
     {0.8660254037844386, -0.5, -1.1102230246251565e-16},
     {0, 0, 1}}},
   {5, 8, 4, 3, 2, 0, 7, 6, 1, 11, 10, 9}},
  {{{{0.50000000000000011, 0.86602540378443882, 0},
     {0.8660254037844386, -0.5, -1.1102230246251565e-16},
     {-0.0, -0.0, -1}}},
   {5, 8, 9, 10, 11, 0, 7, 6, 1, 2, 3, 4}},
  {{{{-0.50000000000000011, -0.86602540378443882, 0},
     {0.8660254037844386, -0.5, -1.1102230246251565e-16},
     {0, 0, 1}}},
   {6, 0, 4, 2, 3, 8, 1, 5, 7, 10, 11, 9}},
  {{{{-0.50000000000000011, -0.86602540378443882, 0},
     {0.8660254037844386, -0.5, -1.1102230246251565e-16},
     {-0.0, -0.0, -1}}},
   {6, 0, 9, 11, 10, 8, 1, 5, 7, 3, 2, 4}},
  {{{{1.0000000000000002, 0, 0}, {0, -1, -5.5511151231257827e-17}, {0, 0, 1}}},
   {6, 1, 13, 16, 15, 8, 0, 7, 5, 12, 14, 17}},
  {{{{1.0000000000000002, 0, 0}, {0, -1, -5.5511151231257827e-17}, {-0.0, -0.0, -1}}},
   {6, 1, 17, 14, 12, 8, 0, 7, 5, 15, 16, 13}},
  {{{{0.50000000000000011, -0.86602540378443882, 0},
     {-0.8660254037844386, -0.5, 5.5511151231257827e-17},
     {0, 0, 1}}},
   {7, 5, 2, 4, 3, 1, 8, 0, 6, 10, 9, 11}},
  {{{{0.50000000000000011, -0.86602540378443882, 0},
     {-0.8660254037844386, -0.5, 5.5511151231257827e-17},
     {-0.0, -0.0, -1}}},
   {7, 5, 11, 9, 10, 1, 8, 0, 6, 3, 4, 2}},
  {{{{0.50000000000000011, -0.86602540378443882, 0},
     {0.8660254037844386, 0.5, -5.5511151231257827e-17},
     {0, 0, 1}}},
   {7, 8, 13, 15, 16, 1, 5, 6, 0, 14, 12, 17}},
  {{{{0.50000000000000011, -0.86602540378443882, 0},
     {0.8660254037844386, 0.5, -5.5511151231257827e-17},
     {-0.0, -0.0, -1}}},
   {7, 8, 17, 12, 14, 1, 5, 6, 0, 16, 15, 13}},
  {{{{0.50000000000000011, 0.86602540378443882, 0},
     {-0.8660254037844386, 0.5, 1.1102230246251565e-16},
     {-0.0, -0.0, -1}}},
   {8, 5, 12, 14, 17, 6, 7, 0, 1, 13, 16, 15}},
  {{{{0.50000000000000011, 0.86602540378443882, 0},
     {-0.8660254037844386, 0.5, 1.1102230246251565e-16},
     {0, 0, 1}}},
   {8, 5, 15, 16, 13, 6, 7, 0, 1, 17, 14, 12}},
  {{{{-1.0000000000000002, 0, 0}, {0, 1, 5.5511151231257827e-17}, {0, 0, 1}}},
   {8, 7, 3, 2, 4, 6, 5, 1, 0, 9, 11, 10}},
  {{{{-1.0000000000000002, 0, 0}, {0, 1, 5.5511151231257827e-17}, {-0.0, -0.0, -1}}},
   {8, 7, 10, 11, 9, 6, 5, 1, 0, 4, 2, 3}},
  {{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}},
  {{{{1, 0, 0}, {0, 0, 1}, {0, 1, 0}}}, {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11}},
  {{{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}}, {0, 2, 1, 7, 4, 5, 6, 3, 12, 13, 10, 11, 8, 9}},
  {{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}}, {0, 2, 4, 5, 1, 7, 6, 3, 12, 13, 8, 9, 10, 11}},
  {{{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}}, {0, 4, 1, 7, 2, 3, 6, 5, 10, 11, 12, 13, 8, 9}},
  {{{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}}, {0, 4, 2, 3, 1, 7, 6, 5, 10, 11, 8, 9, 12, 13}},
  {{{{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}}}, {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 12, 13, 10, 11}},
  {{{{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}, {1, 0, 5, 4, 3, 2, 7, 6, 9, 8, 10, 11, 12, 13}},
  {{{{0, 0, -1}, {1, 0, 0}, {0, 1, 0}}}, {1, 3, 0, 6, 5, 4, 7, 2, 10, 11, 12, 13, 9, 8}},
  {{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}}, {1, 3, 5, 4, 0, 6, 7, 2, 10, 11, 9, 8, 12, 13}},
  {{{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}}}, {1, 5, 0, 6, 3, 2, 7, 4, 12, 13, 10, 11, 9, 8}},
  {{{{0, -1, 0}, {0, 0, 1}, {1, 0, 0}}}, {1, 5, 3, 2, 0, 6, 7, 4, 12, 13, 9, 8, 10, 11}},
  {{{{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}}}, {2, 0, 5, 4, 7, 1, 3, 6, 13, 12, 10, 11, 8, 9}},
  {{{{0, 1, 0}, {0, 0, 1}, {-1, 0, 0}}}, {2, 0, 7, 1, 5, 4, 3, 6, 13, 12, 8, 9, 10, 11}},
  {{{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}, {2, 5, 0, 6, 7, 1, 3, 4, 8, 9, 10, 11, 13, 12}},
  {{{{1, 0, 0}, {0, 0, 1}, {0, -1, 0}}}, {2, 5, 7, 1, 0, 6, 3, 4, 8, 9, 13, 12, 10, 11}},
  {{{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}}, {2, 7, 0, 6, 5, 4, 3, 1, 10, 11, 8, 9, 13, 12}},
  {{{{0, 0, 1}, {1, 0, 0}, {0, -1, 0}}}, {2, 7, 5, 4, 0, 6, 3, 1, 10, 11, 13, 12, 8, 9}},
  {{{{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}}, {3, 1, 4, 5, 6, 0, 2, 7, 11, 10, 12, 13, 9, 8}},
  {{{{0, -1, 0}, {-1, 0, 0}, {0, 0, 1}}}, {3, 1, 6, 0, 4, 5, 2, 7, 11, 10, 9, 8, 12, 13}},
  {{{{-1, 0, 0}, {0, 0, -1}, {0, 1, 0}}}, {3, 4, 1, 7, 6, 0, 2, 5, 9, 8, 12, 13, 11, 10}},
  {{{{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}}, {3, 4, 6, 0, 1, 7, 2, 5, 9, 8, 11, 10, 12, 13}},
  {{{{0, -1, 0}, {0, 0, -1}, {1, 0, 0}}}, {3, 6, 1, 7, 4, 5, 2, 0, 12, 13, 9, 8, 11, 10}},
  {{{{0, 0, -1}, {0, -1, 0}, {1, 0, 0}}}, {3, 6, 4, 5, 1, 7, 2, 0, 12, 13, 11, 10, 9, 8}},
  {{{{0, 0, 1}, {-1, 0, 0}, {0, 1, 0}}}, {4, 0, 3, 2, 7, 1, 5, 6, 11, 10, 12, 13, 8, 9}},
  {{{{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}}}, {4, 0, 7, 1, 3, 2, 5, 6, 11, 10, 8, 9, 12, 13}},
  {{{{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}}, {4, 3, 0, 6, 7, 1, 5, 2, 8, 9, 12, 13, 11, 10}},
  {{{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}}, {4, 3, 7, 1, 0, 6, 5, 2, 8, 9, 11, 10, 12, 13}},
  {{{{0, 1, 0}, {0, 0, -1}, {1, 0, 0}}}, {4, 7, 0, 6, 3, 2, 5, 1, 12, 13, 8, 9, 11, 10}},
  {{{{0, 0, 1}, {0, -1, 0}, {1, 0, 0}}}, {4, 7, 3, 2, 0, 6, 5, 1, 12, 13, 11, 10, 8, 9}},
  {{{{0, 0, -1}, {0, 1, 0}, {-1, 0, 0}}}, {5, 1, 2, 3, 6, 0, 4, 7, 13, 12, 10, 11, 9, 8}},
  {{{{0, -1, 0}, {0, 0, 1}, {-1, 0, 0}}}, {5, 1, 6, 0, 2, 3, 4, 7, 13, 12, 9, 8, 10, 11}},
  {{{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}, {5, 2, 1, 7, 6, 0, 4, 3, 9, 8, 10, 11, 13, 12}},
  {{{{-1, 0, 0}, {0, 0, 1}, {0, -1, 0}}}, {5, 2, 6, 0, 1, 7, 4, 3, 9, 8, 13, 12, 10, 11}},
  {{{{0, -1, 0}, {1, 0, 0}, {0, 0, -1}}}, {5, 6, 1, 7, 2, 3, 4, 0, 10, 11, 9, 8, 13, 12}},
  {{{{0, 0, -1}, {1, 0, 0}, {0, -1, 0}}}, {5, 6, 2, 3, 1, 7, 4, 0, 10, 11, 13, 12, 9, 8}},
  {{{{0, -1, 0}, {0, 0, -1}, {-1, 0, 0}}}, {6, 3, 5, 4, 7, 1, 0, 2, 13, 12, 9, 8, 11, 10}},
  {{{{0, 0, -1}, {0, -1, 0}, {-1, 0, 0}}}, {6, 3, 7, 1, 5, 4, 0, 2, 13, 12, 11, 10, 9, 8}},
  {{{{0, -1, 0}, {-1, 0, 0}, {0, 0, -1}}}, {6, 5, 3, 2, 7, 1, 0, 4, 11, 10, 9, 8, 13, 12}},
  {{{{0, 0, -1}, {-1, 0, 0}, {0, -1, 0}}}, {6, 5, 7, 1, 3, 2, 0, 4, 11, 10, 13, 12, 9, 8}},
  {{{{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}}, {6, 7, 3, 2, 5, 4, 0, 1, 9, 8, 11, 10, 13, 12}},
  {{{{-1, 0, 0}, {0, 0, -1}, {0, -1, 0}}}, {6, 7, 5, 4, 3, 2, 0, 1, 9, 8, 13, 12, 11, 10}},
  {{{{0, 1, 0}, {-1, 0, 0}, {0, 0, -1}}}, {7, 2, 4, 5, 6, 0, 1, 3, 11, 10, 8, 9, 13, 12}},
  {{{{0, 0, 1}, {-1, 0, 0}, {0, -1, 0}}}, {7, 2, 6, 0, 4, 5, 1, 3, 11, 10, 13, 12, 8, 9}},
  {{{{0, 1, 0}, {0, 0, -1}, {-1, 0, 0}}}, {7, 4, 2, 3, 6, 0, 1, 5, 13, 12, 8, 9, 11, 10}},
  {{{{0, 0, 1}, {0, -1, 0}, {-1, 0, 0}}}, {7, 4, 6, 0, 2, 3, 1, 5, 13, 12, 11, 10, 8, 9}},
  {{{{1, 0, 0}, {0, 0, -1}, {0, -1, 0}}}, {7, 6, 2, 3, 4, 5, 1, 0, 8, 9, 13, 12, 11, 10}},
  {{{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}}}, {7, 6, 4, 5, 2, 3, 1, 0, 8, 9, 11, 10, 13, 12}},
  {{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
  {{{{1, 0, 0}, {0, 0, 1}, {0, 1, 0}}}, {0, 1, 3, 2, 14, 10, 7, 6, 8, 11, 5, 9, 15, 13, 4, 12}},
  {{{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}}, {0, 2, 1, 3, 9, 8, 11, 14, 5, 4, 10, 6, 13, 12, 7, 15}},
  {{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}}, {0, 2, 3, 1, 7, 10, 14, 11, 5, 6, 8, 4, 15, 12, 9, 13}},
  {{{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}}, {0, 3, 1, 2, 11, 8, 9, 4, 10, 14, 5, 7, 13, 15, 6, 12}},
  {{{{0, 1, 0}, {1, 0, 0}, {0, 0, 1}}}, {0, 3, 2, 1, 6, 5, 4, 9, 10, 7, 8, 14, 12, 15, 11, 13}},
  {{{{1, 0, 0}, {0, 0, -1}, {0, -1, 0}}}, {1, 0, 2, 3, 4, 11, 12, 15, 13, 10, 9, 5, 6, 8, 14, 7}},
  {{{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}}}, {1, 0, 3, 2, 14, 9, 15, 12, 13, 5, 11, 10, 7, 8, 4, 6}},
  {{{{0, 0, 1}, {-1, 0, 0}, {0, -1, 0}}}, {1, 2, 0, 3, 10, 13, 5, 14, 11, 4, 9, 12, 8, 6, 15, 7}},
  {{{{0, 1, 0}, {-1, 0, 0}, {0, 0, -1}}}, {1, 2, 3, 0, 15, 9, 14, 5, 11, 12, 13, 4, 7, 6, 10, 8}},
  {{{{0, 0, 1}, {0, -1, 0}, {-1, 0, 0}}}, {1, 3, 0, 2, 5, 13, 10, 4, 9, 14, 11, 15, 8, 7, 12, 6}},
  {{{{0, 1, 0}, {0, 0, -1}, {-1, 0, 0}}}, {1, 3, 2, 0, 12, 11, 4, 10, 9, 15, 13, 14, 6, 7, 5, 8}},
  {{{{0, -1, 0}, {0, 0, -1}, {1, 0, 0}}}, {2, 0, 1, 3, 9, 6, 13, 15, 12, 10, 4, 8, 11, 5, 7, 14}},
  {{{{0, 0, -1}, {0, -1, 0}, {1, 0, 0}}}, {2, 0, 3, 1, 7, 4, 15, 13, 12, 8, 6, 10, 14, 5, 9, 11}},
  {{{{0, -1, 0}, {-1, 0, 0}, {0, 0, 1}}}, {2, 1, 0, 3, 10, 12, 8, 7, 6, 9, 4, 13, 5, 11, 15, 14}},
  {{{{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}}, {2, 1, 3, 0, 15, 4, 7, 8, 6, 13, 12, 9, 14, 11, 10, 5}},
  {{{{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}}, {2, 3, 0, 1, 8, 12, 10, 9, 4, 7, 6, 15, 5, 14, 13, 11}},
  {{{{-1, 0, 0}, {0, 0, -1}, {0, 1, 0}}}, {2, 3, 1, 0, 13, 6, 9, 10, 4, 15, 12, 7, 11, 14, 8, 5}},
  {{{{0, -1, 0}, {1, 0, 0}, {0, 0, -1}}}, {3, 0, 1, 2, 11, 7, 13, 12, 15, 5, 14, 8, 9, 10, 6, 4}},
  {{{{0, 0, -1}, {1, 0, 0}, {0, -1, 0}}}, {3, 0, 2, 1, 6, 14, 12, 13, 15, 8, 7, 5, 4, 10, 11, 9}},
  {{{{0, -1, 0}, {0, 0, 1}, {-1, 0, 0}}}, {3, 1, 0, 2, 5, 15, 8, 6, 7, 11, 14, 13, 10, 9, 12, 4}},
  {{{{0, 0, -1}, {0, 1, 0}, {-1, 0, 0}}}, {3, 1, 2, 0, 12, 14, 6, 8, 7, 13, 15, 11, 4, 9, 5, 10}},
  {{{{-1, 0, 0}, {0, 0, 1}, {0, -1, 0}}}, {3, 2, 0, 1, 8, 15, 5, 11, 14, 6, 7, 12, 10, 4, 13, 9}},
  {{{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}, {3, 2, 1, 0, 13, 7, 11, 5, 14, 12, 15, 6, 9, 4, 8, 10}},
  {{{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}},
   {16, 17, 18, 19, 8, 9, 6, 12, 4, 5, 10, 11, 7, 14, 13, 15}},
  {{{{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}},
   {16, 17, 19, 18, 13, 10, 12, 6, 4, 11, 9, 5, 15, 14, 8, 7}},
  {{{{0, 0, 1}, {0, -1, 0}, {1, 0, 0}}},
   {16, 18, 17, 19, 5, 4, 11, 13, 9, 8, 10, 6, 14, 7, 12, 15}},
  {{{{0, 1, 0}, {0, 0, -1}, {1, 0, 0}}},
   {16, 18, 19, 17, 12, 10, 13, 11, 9, 6, 4, 8, 15, 7, 5, 14}},
  {{{{0, 0, 1}, {-1, 0, 0}, {0, 1, 0}}},
   {16, 19, 17, 18, 11, 4, 5, 8, 10, 13, 9, 12, 14, 15, 6, 7}},
  {{{{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}}},
   {16, 19, 18, 17, 6, 9, 8, 5, 10, 12, 4, 13, 7, 15, 11, 14}},
  {{{{1, 0, 0}, {0, 0, 1}, {0, -1, 0}}},
   {17, 16, 18, 19, 8, 11, 7, 15, 14, 10, 5, 9, 6, 4, 13, 12}},
  {{{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}}},
   {17, 16, 19, 18, 13, 5, 15, 7, 14, 9, 11, 10, 12, 4, 8, 6}},
  {{{{0, 0, 1}, {1, 0, 0}, {0, -1, 0}}},
   {17, 18, 16, 19, 10, 14, 9, 13, 11, 8, 5, 7, 4, 6, 15, 12}},
  {{{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}},
   {17, 18, 19, 16, 15, 5, 13, 9, 11, 7, 14, 8, 12, 6, 10, 4}},
  {{{{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}}},
   {17, 19, 16, 18, 9, 14, 10, 8, 5, 13, 11, 15, 4, 12, 7, 6}},
  {{{{0, 1, 0}, {0, 0, 1}, {-1, 0, 0}}},
   {17, 19, 18, 16, 7, 11, 8, 10, 5, 15, 14, 13, 6, 12, 9, 4}},
  {{{{0, -1, 0}, {0, 0, 1}, {1, 0, 0}}},
   {18, 16, 17, 19, 5, 6, 14, 15, 7, 10, 8, 4, 11, 9, 12, 13}},
  {{{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}}},
   {18, 16, 19, 17, 12, 8, 15, 14, 7, 4, 6, 10, 13, 9, 5, 11}},
  {{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}},
   {18, 17, 16, 19, 10, 7, 4, 12, 6, 5, 8, 14, 9, 11, 15, 13}},
  {{{{0, 0, -1}, {1, 0, 0}, {0, 1, 0}}},
   {18, 17, 19, 16, 15, 8, 12, 4, 6, 14, 7, 5, 13, 11, 10, 9}},
  {{{{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}}},
   {18, 19, 16, 17, 4, 7, 10, 5, 8, 12, 6, 15, 9, 13, 14, 11}},
  {{{{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}}},
   {18, 19, 17, 16, 14, 6, 5, 10, 8, 15, 7, 12, 11, 13, 4, 9}},
  {{{{0, -1, 0}, {-1, 0, 0}, {0, 0, -1}}},
   {19, 16, 17, 18, 11, 12, 14, 7, 15, 9, 13, 4, 5, 10, 6, 8}},
  {{{{0, 0, -1}, {-1, 0, 0}, {0, -1, 0}}},
   {19, 16, 18, 17, 6, 13, 7, 14, 15, 4, 12, 9, 8, 10, 11, 5}},
  {{{{0, -1, 0}, {0, 0, -1}, {-1, 0, 0}}},
   {19, 17, 16, 18, 9, 15, 4, 6, 12, 11, 13, 14, 10, 5, 7, 8}},
  {{{{0, 0, -1}, {0, -1, 0}, {-1, 0, 0}}},
   {19, 17, 18, 16, 7, 13, 6, 4, 12, 14, 15, 11, 8, 5, 9, 10}},
  {{{{-1, 0, 0}, {0, 0, -1}, {0, -1, 0}}},
   {19, 18, 16, 17, 4, 15, 9, 11, 13, 6, 12, 7, 10, 8, 14, 5}},
  {{{{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}},
   {19, 18, 17, 16, 14, 12, 11, 9, 13, 7, 15, 6, 5, 8, 4, 10}},
  {{{{1, 0, 0}, {0, 0.99999999999999989, 0}, {0, 0, 1}}},
   {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
  {{{{0.5, -0.86602540378443882, 0}, {-0.86602540378443837, -0.5, 0}, {0, 0, 1}}},
   {0, 2, 1, 3, 8, 6, 5, 9, 4, 7, 10, 12, 11, 14, 13, 15}},
  {{{{0.5, 0.86602540378443882, 0}, {0.86602540378443837, -0.5, 0}, {0, 0, 1}}},
   {1, 0, 2, 3, 6, 9, 4, 8, 7, 5, 12, 11, 10, 15, 14, 13}},
  {{{{-0.5, -0.86602540378443882, 0}, {0.86602540378443837, -0.5, 0}, {0, 0, 1}}},
   {1, 2, 0, 3, 7, 4, 9, 5, 6, 8, 12, 10, 11, 14, 15, 13}},
  {{{{-0.5, 0.86602540378443882, 0}, {-0.86602540378443837, -0.5, 0}, {0, 0, 1}}},
   {2, 0, 1, 3, 5, 7, 8, 4, 9, 6, 11, 12, 10, 15, 13, 14}},
  {{{{-1, 0, 0}, {0, 0.99999999999999989, 0}, {0, 0, 1}}},
   {2, 1, 0, 3, 9, 8, 7, 6, 5, 4, 11, 10, 12, 13, 15, 14}},
  {{{{1, 0, 0}, {0, 0.99999999999999989, 0}, {0, 0, -1}}},
   {16, 17, 18, 19, 4, 5, 6, 7, 8, 9, 15, 14, 13, 12, 11, 10}},
  {{{{0.5, -0.86602540378443882, 0}, {-0.86602540378443837, -0.5, 0}, {0, 0, -1}}},
   {16, 18, 17, 19, 8, 6, 5, 9, 4, 7, 15, 13, 14, 11, 12, 10}},
  {{{{0.5, 0.86602540378443882, 0}, {0.86602540378443837, -0.5, 0}, {0, 0, -1}}},
   {17, 16, 18, 19, 6, 9, 4, 8, 7, 5, 13, 14, 15, 10, 11, 12}},
  {{{{-0.5, -0.86602540378443882, 0}, {0.86602540378443837, -0.5, 0}, {0, 0, -1}}},
   {17, 18, 16, 19, 7, 4, 9, 5, 6, 8, 13, 15, 14, 11, 10, 12}},
  {{{{-0.5, 0.86602540378443882, 0}, {-0.86602540378443837, -0.5, 0}, {0, 0, -1}}},
   {18, 16, 17, 19, 5, 7, 8, 4, 9, 6, 14, 13, 15, 10, 12, 11}},
  {{{{-1, 0, 0}, {0, 0.99999999999999989, 0}, {0, 0, -1}}},
   {18, 17, 16, 19, 9, 8, 7, 6, 5, 4, 14, 15, 13, 12, 10, 11}},
  {{{{1, 0, 0}, {0, -0.99999999999999989, 0}, {0, 0, 1}}},
   {20, 21, 22, 3, 7, 5, 9, 4, 8, 6, 27, 30, 29, 26, 28, 31}},
  {{{{0.5, -0.86602540378443882, 0}, {0.86602540378443837, 0.5, 0}, {0, 0, 1}}},
   {20, 22, 21, 3, 8, 9, 5, 6, 7, 4, 27, 29, 30, 28, 26, 31}},
  {{{{0.5, 0.86602540378443882, 0}, {-0.86602540378443837, 0.5, 0}, {0, 0, 1}}},
   {21, 20, 22, 3, 9, 6, 7, 8, 4, 5, 29, 30, 27, 31, 28, 26}},
  {{{{-0.5, -0.86602540378443882, 0}, {-0.86602540378443837, 0.5, 0}, {0, 0, 1}}},
   {21, 22, 20, 3, 4, 7, 6, 5, 9, 8, 29, 27, 30, 28, 31, 26}},
  {{{{-0.5, 0.86602540378443882, 0}, {0.86602540378443837, 0.5, 0}, {0, 0, 1}}},
   {22, 20, 21, 3, 5, 4, 8, 7, 6, 9, 30, 29, 27, 31, 26, 28}},
  {{{{-1, 0, 0}, {0, -0.99999999999999989, 0}, {0, 0, 1}}},
   {22, 21, 20, 3, 6, 8, 4, 9, 5, 7, 30, 27, 29, 26, 31, 28}},
  {{{{1, 0, 0}, {0, -0.99999999999999989, 0}, {0, 0, -1}}},
   {23, 24, 25, 19, 7, 5, 9, 4, 8, 6, 31, 28, 26, 29, 30, 27}},
  {{{{0.5, -0.86602540378443882, 0}, {0.86602540378443837, 0.5, 0}, {0, 0, -1}}},
   {23, 25, 24, 19, 8, 9, 5, 6, 7, 4, 31, 26, 28, 30, 29, 27}},
  {{{{0.5, 0.86602540378443882, 0}, {-0.86602540378443837, 0.5, 0}, {0, 0, -1}}},
   {24, 23, 25, 19, 9, 6, 7, 8, 4, 5, 26, 28, 31, 27, 30, 29}},
  {{{{-0.5, -0.86602540378443882, 0}, {-0.86602540378443837, 0.5, 0}, {0, 0, -1}}},
   {24, 25, 23, 19, 4, 7, 6, 5, 9, 8, 26, 31, 28, 30, 27, 29}},
  {{{{-0.5, 0.86602540378443882, 0}, {0.86602540378443837, 0.5, 0}, {0, 0, -1}}},
   {25, 23, 24, 19, 5, 4, 8, 7, 6, 9, 28, 26, 31, 27, 29, 30}},
  {{{{-1, 0, 0}, {0, -0.99999999999999989, 0}, {0, 0, -1}}},
   {25, 24, 23, 19, 6, 8, 4, 9, 5, 7, 28, 31, 26, 29, 27, 30}}};

static constexpr unsigned char inverse_products[] = {
  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
  1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
  26, 27, 24, 25, 31, 30, 29, 28, 34, 35, 32, 33, 38, 39, 36, 37, 43, 42, 41, 40, 47, 46, 45, 44,
  2,  3,  0,  1,  6,  7,  4,  5,  11, 10, 9,  8,  14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20, 21,
  27, 26, 25, 24, 30, 31, 28, 29, 35, 34, 33, 32, 39, 38, 37, 36, 42, 43, 40, 41, 46, 47, 44, 45,
  3,  2,  1,  0,  7,  6,  5,  4,  10, 11, 8,  9,  15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20,
  25, 24, 27, 26, 29, 28, 31, 30, 33, 32, 35, 34, 37, 36, 39, 38, 41, 40, 43, 42, 45, 44, 47, 46,
  4,  8,  40, 44, 0,  9,  24, 32, 1,  5,  28, 36, 16, 20, 29, 33, 12, 21, 37, 45, 13, 17, 25, 41,
  6,  22, 34, 42, 10, 14, 35, 38, 7,  15, 26, 30, 11, 18, 31, 46, 2,  23, 27, 47, 3,  19, 39, 43,
  5,  9,  43, 47, 1,  8,  26, 34, 0,  4,  31, 38, 17, 21, 30, 35, 13, 20, 39, 46, 12, 16, 27, 42,
  7,  23, 32, 41, 11, 15, 33, 36, 6,  14, 24, 29, 10, 19, 28, 45, 3,  22, 25, 44, 2,  18, 37, 40,
  6,  11, 42, 46, 2,  10, 27, 35, 3,  7,  30, 39, 18, 22, 31, 34, 14, 23, 38, 47, 15, 19, 26, 43,
  4,  20, 33, 40, 9,  12, 32, 37, 5,  13, 25, 28, 8,  16, 29, 44, 0,  21, 24, 45, 1,  17, 36, 41,
  7,  10, 41, 45, 3,  11, 25, 33, 2,  6,  29, 37, 19, 23, 28, 32, 15, 22, 36, 44, 14, 18, 24, 40,
  5,  21, 35, 43, 8,  13, 34, 39, 4,  12, 27, 31, 9,  17, 30, 47, 1,  20, 26, 46, 0,  16, 38, 42,
  8,  4,  44, 40, 9,  0,  32, 24, 5,  1,  36, 28, 20, 16, 33, 29, 21, 12, 45, 37, 17, 13, 41, 25,
  34, 42, 6,  22, 38, 35, 14, 10, 26, 30, 7,  15, 31, 46, 11, 18, 47, 27, 23, 2,  43, 39, 19, 3,
  9,  5,  47, 43, 8,  1,  34, 26, 4,  0,  38, 31, 21, 17, 35, 30, 20, 13, 46, 39, 16, 12, 42, 27,
  32, 41, 7,  23, 36, 33, 15, 11, 24, 29, 6,  14, 28, 45, 10, 19, 44, 25, 22, 3,  40, 37, 18, 2,
  10, 7,  45, 41, 11, 3,  33, 25, 6,  2,  37, 29, 23, 19, 32, 28, 22, 15, 44, 36, 18, 14, 40, 24,
  35, 43, 5,  21, 39, 34, 13, 8,  27, 31, 4,  12, 30, 47, 9,  17, 46, 26, 20, 1,  42, 38, 16, 0,
  11, 6,  46, 42, 10, 2,  35, 27, 7,  3,  39, 30, 22, 18, 34, 31, 23, 14, 47, 38, 19, 15, 43, 26,
  33, 40, 4,  20, 37, 32, 12, 9,  25, 28, 5,  13, 29, 44, 8,  16, 45, 24, 21, 0,  41, 36, 17, 1,
  12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 22, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  11, 10,
  37, 36, 39, 38, 41, 40, 43, 42, 45, 44, 46, 47, 25, 24, 27, 26, 29, 28, 31, 30, 33, 32, 34, 35,
  13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 22, 23, 1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  10, 11,
  39, 38, 37, 36, 42, 43, 40, 41, 46, 47, 45, 44, 27, 26, 25, 24, 30, 31, 28, 29, 35, 34, 32, 33,
  14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 21, 20, 2,  3,  0,  1,  6,  7,  4,  5,  11, 10, 8,  9,
  38, 39, 36, 37, 43, 42, 41, 40, 47, 46, 44, 45, 26, 27, 24, 25, 31, 30, 29, 28, 34, 35, 33, 32,
  15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 20, 21, 3,  2,  1,  0,  7,  6,  5,  4,  10, 11, 9,  8,
  36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 46, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 34,
  16, 20, 29, 33, 12, 21, 37, 45, 13, 17, 41, 25, 4,  8,  40, 44, 0,  9,  24, 32, 1,  5,  36, 28,
  18, 11, 46, 31, 23, 2,  47, 27, 19, 3,  39, 43, 22, 6,  42, 34, 14, 10, 38, 35, 15, 7,  26, 30,
  17, 21, 30, 35, 13, 20, 39, 46, 12, 16, 42, 27, 5,  9,  43, 47, 1,  8,  26, 34, 0,  4,  38, 31,
  19, 10, 45, 28, 22, 3,  44, 25, 18, 2,  37, 40, 23, 7,  41, 32, 15, 11, 36, 33, 14, 6,  24, 29,
  18, 22, 31, 34, 14, 23, 38, 47, 15, 19, 43, 26, 6,  11, 42, 46, 2,  10, 27, 35, 3,  7,  39, 30,
  16, 8,  44, 29, 21, 0,  45, 24, 17, 1,  36, 41, 20, 4,  40, 33, 12, 9,  37, 32, 13, 5,  25, 28,
  19, 23, 28, 32, 15, 22, 36, 44, 14, 18, 40, 24, 7,  10, 41, 45, 3,  11, 25, 33, 2,  6,  37, 29,
  17, 9,  47, 30, 20, 1,  46, 26, 16, 0,  38, 42, 21, 5,  43, 35, 13, 8,  39, 34, 12, 4,  27, 31,
  20, 16, 33, 29, 21, 12, 45, 37, 17, 13, 25, 41, 8,  4,  44, 40, 9,  0,  32, 24, 5,  1,  28, 36,
  46, 31, 18, 11, 27, 47, 2,  23, 39, 43, 19, 3,  42, 34, 22, 6,  35, 38, 10, 14, 30, 26, 7,  15,
  21, 17, 35, 30, 20, 13, 46, 39, 16, 12, 27, 42, 9,  5,  47, 43, 8,  1,  34, 26, 4,  0,  31, 38,
  45, 28, 19, 10, 25, 44, 3,  22, 37, 40, 18, 2,  41, 32, 23, 7,  33, 36, 11, 15, 29, 24, 6,  14,
  22, 18, 34, 31, 23, 14, 47, 38, 19, 15, 26, 43, 11, 6,  46, 42, 10, 2,  35, 27, 7,  3,  30, 39,
  44, 29, 16, 8,  24, 45, 0,  21, 36, 41, 17, 1,  40, 33, 20, 4,  32, 37, 9,  12, 28, 25, 5,  13,
  23, 19, 32, 28, 22, 15, 44, 36, 18, 14, 24, 40, 10, 7,  45, 41, 11, 3,  33, 25, 6,  2,  29, 37,
  47, 30, 17, 9,  26, 46, 1,  20, 38, 42, 16, 0,  43, 35, 21, 5,  34, 39, 8,  13, 31, 27, 4,  12,
  24, 36, 27, 39, 40, 28, 42, 30, 44, 32, 35, 46, 37, 25, 38, 26, 29, 41, 31, 43, 33, 45, 34, 47,
  0,  13, 15, 2,  5,  16, 7,  18, 9,  20, 22, 10, 1,  12, 14, 3,  4,  17, 6,  19, 8,  21, 11, 23,
  25, 37, 26, 38, 41, 29, 43, 31, 45, 33, 34, 47, 36, 24, 39, 27, 28, 40, 30, 42, 32, 44, 35, 46,
  3,  14, 12, 1,  6,  19, 4,  17, 11, 23, 21, 8,  2,  15, 13, 0,  7,  18, 5,  16, 10, 22, 9,  20,
  26, 38, 25, 37, 43, 31, 41, 29, 47, 34, 33, 45, 39, 27, 36, 24, 30, 42, 28, 40, 35, 46, 32, 44,
  1,  12, 14, 3,  4,  17, 6,  19, 8,  21, 23, 11, 0,  13, 15, 2,  5,  16, 7,  18, 9,  20, 10, 22,
  27, 39, 24, 36, 42, 30, 40, 28, 46, 35, 32, 44, 38, 26, 37, 25, 31, 43, 29, 41, 34, 47, 33, 45,
  2,  15, 13, 0,  7,  18, 5,  16, 10, 22, 20, 9,  3,  14, 12, 1,  6,  19, 4,  17, 11, 23, 8,  21,
  28, 32, 19, 23, 36, 44, 15, 22, 24, 40, 18, 14, 41, 45, 7,  10, 25, 33, 3,  11, 37, 29, 2,  6,
  30, 47, 9,  17, 46, 26, 20, 1,  42, 38, 0,  16, 35, 43, 5,  21, 39, 34, 13, 8,  27, 31, 12, 4,
  29, 33, 16, 20, 37, 45, 12, 21, 25, 41, 17, 13, 40, 44, 4,  8,  24, 32, 0,  9,  36, 28, 1,  5,
  31, 46, 11, 18, 47, 27, 23, 2,  43, 39, 3,  19, 34, 42, 6,  22, 38, 35, 14, 10, 26, 30, 15, 7,
  30, 35, 17, 21, 39, 46, 13, 20, 27, 42, 16, 12, 43, 47, 5,  9,  26, 34, 1,  8,  38, 31, 0,  4,
  28, 45, 10, 19, 44, 25, 22, 3,  40, 37, 2,  18, 32, 41, 7,  23, 36, 33, 15, 11, 24, 29, 14, 6,
  31, 34, 18, 22, 38, 47, 14, 23, 26, 43, 19, 15, 42, 46, 6,  11, 27, 35, 2,  10, 39, 30, 3,  7,
  29, 44, 8,  16, 45, 24, 21, 0,  41, 36, 1,  17, 33, 40, 4,  20, 37, 32, 12, 9,  25, 28, 13, 5,
  32, 28, 23, 19, 44, 36, 22, 15, 40, 24, 14, 18, 45, 41, 10, 7,  33, 25, 11, 3,  29, 37, 6,  2,
  9,  17, 30, 47, 1,  20, 26, 46, 0,  16, 42, 38, 5,  21, 35, 43, 8,  13, 34, 39, 4,  12, 31, 27,
  33, 29, 20, 16, 45, 37, 21, 12, 41, 25, 13, 17, 44, 40, 8,  4,  32, 24, 9,  0,  28, 36, 5,  1,
  11, 18, 31, 46, 2,  23, 27, 47, 3,  19, 43, 39, 6,  22, 34, 42, 10, 14, 35, 38, 7,  15, 30, 26,
  34, 31, 22, 18, 47, 38, 23, 14, 43, 26, 15, 19, 46, 42, 11, 6,  35, 27, 10, 2,  30, 39, 7,  3,
  8,  16, 29, 44, 0,  21, 24, 45, 1,  17, 41, 36, 4,  20, 33, 40, 9,  12, 32, 37, 5,  13, 28, 25,
  35, 30, 21, 17, 46, 39, 20, 13, 42, 27, 12, 16, 47, 43, 9,  5,  34, 26, 8,  1,  31, 38, 4,  0,
  10, 19, 28, 45, 3,  22, 25, 44, 2,  18, 40, 37, 7,  23, 32, 41, 11, 15, 33, 36, 6,  14, 29, 24,
  36, 24, 39, 27, 28, 40, 30, 42, 32, 44, 46, 35, 25, 37, 26, 38, 41, 29, 43, 31, 45, 33, 47, 34,
  15, 2,  0,  13, 18, 7,  16, 5,  22, 10, 9,  20, 14, 3,  1,  12, 19, 6,  17, 4,  23, 11, 21, 8,
  37, 25, 38, 26, 29, 41, 31, 43, 33, 45, 47, 34, 24, 36, 27, 39, 40, 28, 42, 30, 44, 32, 46, 35,
  12, 1,  3,  14, 17, 4,  19, 6,  21, 8,  11, 23, 13, 0,  2,  15, 16, 5,  18, 7,  20, 9,  22, 10,
  38, 26, 37, 25, 31, 43, 29, 41, 34, 47, 45, 33, 27, 39, 24, 36, 42, 30, 40, 28, 46, 35, 44, 32,
  14, 3,  1,  12, 19, 6,  17, 4,  23, 11, 8,  21, 15, 2,  0,  13, 18, 7,  16, 5,  22, 10, 20, 9,
  39, 27, 36, 24, 30, 42, 28, 40, 35, 46, 44, 32, 26, 38, 25, 37, 43, 31, 41, 29, 47, 34, 45, 33,
  13, 0,  2,  15, 16, 5,  18, 7,  20, 9,  10, 22, 12, 1,  3,  14, 17, 4,  19, 6,  21, 8,  23, 11,
  40, 44, 4,  8,  24, 32, 0,  9,  36, 28, 5,  1,  29, 33, 16, 20, 37, 45, 12, 21, 25, 41, 13, 17,
  42, 34, 22, 6,  35, 38, 10, 14, 30, 26, 15, 7,  46, 31, 18, 11, 27, 47, 2,  23, 39, 43, 3,  19,
  41, 45, 7,  10, 25, 33, 3,  11, 37, 29, 6,  2,  28, 32, 19, 23, 36, 44, 15, 22, 24, 40, 14, 18,
  43, 35, 21, 5,  34, 39, 8,  13, 31, 27, 12, 4,  47, 30, 17, 9,  26, 46, 1,  20, 38, 42, 0,  16,
  42, 46, 6,  11, 27, 35, 2,  10, 39, 30, 7,  3,  31, 34, 18, 22, 38, 47, 14, 23, 26, 43, 15, 19,
  40, 33, 20, 4,  32, 37, 9,  12, 28, 25, 13, 5,  44, 29, 16, 8,  24, 45, 0,  21, 36, 41, 1,  17,
  43, 47, 5,  9,  26, 34, 1,  8,  38, 31, 4,  0,  30, 35, 17, 21, 39, 46, 13, 20, 27, 42, 12, 16,
  41, 32, 23, 7,  33, 36, 11, 15, 29, 24, 14, 6,  45, 28, 19, 10, 25, 44, 3,  22, 37, 40, 2,  18,
  44, 40, 8,  4,  32, 24, 9,  0,  28, 36, 1,  5,  33, 29, 20, 16, 45, 37, 21, 12, 41, 25, 17, 13,
  22, 6,  42, 34, 14, 10, 38, 35, 15, 7,  30, 26, 18, 11, 46, 31, 23, 2,  47, 27, 19, 3,  43, 39,
  45, 41, 10, 7,  33, 25, 11, 3,  29, 37, 2,  6,  32, 28, 23, 19, 44, 36, 22, 15, 40, 24, 18, 14,
  21, 5,  43, 35, 13, 8,  39, 34, 12, 4,  31, 27, 17, 9,  47, 30, 20, 1,  46, 26, 16, 0,  42, 38,
  46, 42, 11, 6,  35, 27, 10, 2,  30, 39, 3,  7,  34, 31, 22, 18, 47, 38, 23, 14, 43, 26, 19, 15,
  20, 4,  40, 33, 12, 9,  37, 32, 13, 5,  28, 25, 16, 8,  44, 29, 21, 0,  45, 24, 17, 1,  41, 36,
  47, 43, 9,  5,  34, 26, 8,  1,  31, 38, 0,  4,  35, 30, 21, 17, 46, 39, 20, 13, 42, 27, 16, 12,
  23, 7,  41, 32, 15, 11, 36, 33, 14, 6,  29, 24, 19, 10, 45, 28, 22, 3,  44, 25, 18, 2,  40, 37,
  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
  2,  3,  0,  1,  6,  7,  4,  5,  10, 11, 8,  9,  15, 14, 13, 12, 19, 18, 17, 16, 22, 23, 20, 21,
  3,  2,  1,  0,  7,  6,  5,  4,  11, 10, 9,  8,  14, 15, 12, 13, 18, 19, 16, 17, 23, 22, 21, 20,
  4,  5,  12, 13, 0,  1,  15, 14, 16, 17, 20, 21, 2,  3,  7,  6,  8,  9,  23, 22, 10, 11, 19, 18,
  5,  4,  13, 12, 1,  0,  14, 15, 17, 16, 21, 20, 3,  2,  6,  7,  9,  8,  22, 23, 11, 10, 18, 19,
  6,  7,  15, 14, 2,  3,  12, 13, 19, 18, 22, 23, 0,  1,  5,  4,  10, 11, 21, 20, 8,  9,  16, 17,
  7,  6,  14, 15, 3,  2,  13, 12, 18, 19, 23, 22, 1,  0,  4,  5,  11, 10, 20, 21, 9,  8,  17, 16,
  8,  9,  10, 11, 16, 17, 19, 18, 0,  1,  2,  3,  20, 21, 23, 22, 4,  5,  7,  6,  12, 13, 15, 14,
  9,  8,  11, 10, 17, 16, 18, 19, 1,  0,  3,  2,  21, 20, 22, 23, 5,  4,  6,  7,  13, 12, 14, 15,
  10, 11, 8,  9,  19, 18, 16, 17, 2,  3,  0,  1,  22, 23, 21, 20, 6,  7,  5,  4,  15, 14, 12, 13,
  11, 10, 9,  8,  18, 19, 17, 16, 3,  2,  1,  0,  23, 22, 20, 21, 7,  6,  4,  5,  14, 15, 13, 12,
  12, 13, 4,  5,  15, 14, 0,  1,  20, 21, 16, 17, 6,  7,  3,  2,  22, 23, 9,  8,  19, 18, 10, 11,
  13, 12, 5,  4,  14, 15, 1,  0,  21, 20, 17, 16, 7,  6,  2,  3,  23, 22, 8,  9,  18, 19, 11, 10,
  14, 15, 7,  6,  13, 12, 3,  2,  23, 22, 18, 19, 5,  4,  0,  1,  21, 20, 10, 11, 17, 16, 9,  8,
  15, 14, 6,  7,  12, 13, 2,  3,  22, 23, 19, 18, 4,  5,  1,  0,  20, 21, 11, 10, 16, 17, 8,  9,
  16, 17, 20, 21, 8,  9,  22, 23, 4,  5,  12, 13, 10, 11, 18, 19, 0,  1,  14, 15, 2,  3,  6,  7,
  17, 16, 21, 20, 9,  8,  23, 22, 5,  4,  13, 12, 11, 10, 19, 18, 1,  0,  15, 14, 3,  2,  7,  6,
  18, 19, 23, 22, 11, 10, 21, 20, 7,  6,  14, 15, 9,  8,  16, 17, 3,  2,  12, 13, 1,  0,  5,  4,
  19, 18, 22, 23, 10, 11, 20, 21, 6,  7,  15, 14, 8,  9,  17, 16, 2,  3,  13, 12, 0,  1,  4,  5,
  20, 21, 16, 17, 22, 23, 8,  9,  12, 13, 4,  5,  19, 18, 11, 10, 15, 14, 1,  0,  6,  7,  2,  3,
  21, 20, 17, 16, 23, 22, 9,  8,  13, 12, 5,  4,  18, 19, 10, 11, 14, 15, 0,  1,  7,  6,  3,  2,
  22, 23, 19, 18, 20, 21, 10, 11, 15, 14, 6,  7,  16, 17, 9,  8,  12, 13, 3,  2,  4,  5,  0,  1,
  23, 22, 18, 19, 21, 20, 11, 10, 14, 15, 7,  6,  17, 16, 8,  9,  13, 12, 2,  3,  5,  4,  1,  0,
  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
  1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
  25, 24, 27, 26, 29, 28, 31, 30, 33, 32, 35, 34, 37, 36, 39, 38, 41, 40, 43, 42, 45, 44, 47, 46,
  2,  4,  0,  5,  1,  3,  8,  10, 6,  11, 7,  9,  14, 16, 12, 17, 13, 15, 20, 22, 18, 23, 19, 21,
  26, 28, 24, 29, 25, 27, 32, 34, 30, 35, 31, 33, 38, 40, 36, 41, 37, 39, 44, 46, 42, 47, 43, 45,
  3,  5,  1,  4,  0,  2,  9,  11, 7,  10, 6,  8,  15, 17, 13, 16, 12, 14, 21, 23, 19, 22, 18, 20,
  27, 29, 25, 28, 24, 26, 33, 35, 31, 34, 30, 32, 39, 41, 37, 40, 36, 38, 45, 47, 43, 46, 42, 44,
  4,  2,  5,  0,  3,  1,  10, 8,  11, 6,  9,  7,  16, 14, 17, 12, 15, 13, 22, 20, 23, 18, 21, 19,
  28, 26, 29, 24, 27, 25, 34, 32, 35, 30, 33, 31, 40, 38, 41, 36, 39, 37, 46, 44, 47, 42, 45, 43,
  5,  3,  4,  1,  2,  0,  11, 9,  10, 7,  8,  6,  17, 15, 16, 13, 14, 12, 23, 21, 22, 19, 20, 18,
  29, 27, 28, 25, 26, 24, 35, 33, 34, 31, 32, 30, 41, 39, 40, 37, 38, 36, 47, 45, 46, 43, 44, 42,
  6,  7,  13, 12, 25, 24, 0,  1,  19, 18, 31, 30, 3,  2,  33, 32, 43, 42, 9,  8,  27, 26, 37, 36,
  5,  4,  21, 20, 45, 44, 11, 10, 15, 14, 39, 38, 23, 22, 35, 34, 46, 47, 17, 16, 29, 28, 40, 41,
  7,  6,  12, 13, 24, 25, 1,  0,  18, 19, 30, 31, 2,  3,  32, 33, 42, 43, 8,  9,  26, 27, 36, 37,
  4,  5,  20, 21, 44, 45, 10, 11, 14, 15, 38, 39, 22, 23, 34, 35, 47, 46, 16, 17, 28, 29, 41, 40,
  8,  10, 16, 14, 28, 26, 2,  4,  22, 20, 34, 32, 5,  0,  35, 30, 46, 44, 11, 6,  29, 24, 40, 38,
  3,  1,  23, 18, 47, 42, 9,  7,  17, 12, 41, 36, 21, 19, 33, 31, 43, 45, 15, 13, 27, 25, 37, 39,
  9,  11, 17, 15, 29, 27, 3,  5,  23, 21, 35, 33, 4,  1,  34, 31, 47, 45, 10, 7,  28, 25, 41, 39,
  2,  0,  22, 19, 46, 43, 8,  6,  16, 13, 40, 37, 20, 18, 32, 30, 42, 44, 14, 12, 26, 24, 36, 38,
  10, 8,  14, 16, 26, 28, 4,  2,  20, 22, 32, 34, 0,  5,  30, 35, 44, 46, 6,  11, 24, 29, 38, 40,
  1,  3,  18, 23, 42, 47, 7,  9,  12, 17, 36, 41, 19, 21, 31, 33, 45, 43, 13, 15, 25, 27, 39, 37,
  11, 9,  15, 17, 27, 29, 5,  3,  21, 23, 33, 35, 1,  4,  31, 34, 45, 47, 7,  10, 25, 28, 39, 41,
  0,  2,  19, 22, 43, 46, 6,  8,  13, 16, 37, 40, 18, 20, 30, 32, 44, 42, 12, 14, 24, 26, 38, 36,
  12, 24, 7,  25, 6,  13, 18, 30, 1,  31, 0,  19, 32, 42, 2,  43, 3,  33, 26, 36, 8,  37, 9,  27,
  20, 44, 4,  45, 5,  21, 14, 38, 10, 39, 11, 15, 34, 47, 22, 46, 23, 35, 28, 41, 16, 40, 17, 29,
  13, 25, 6,  24, 7,  12, 19, 31, 0,  30, 1,  18, 33, 43, 3,  42, 2,  32, 27, 37, 9,  36, 8,  26,
  21, 45, 5,  44, 4,  20, 15, 39, 11, 38, 10, 14, 35, 46, 23, 47, 22, 34, 29, 40, 17, 41, 16, 28,
  14, 26, 10, 28, 8,  16, 20, 32, 4,  34, 2,  22, 30, 44, 0,  46, 5,  35, 24, 38, 6,  40, 11, 29,
  18, 42, 1,  47, 3,  23, 12, 36, 7,  41, 9,  17, 31, 45, 19, 43, 21, 33, 25, 39, 13, 37, 15, 27,
  15, 27, 11, 29, 9,  17, 21, 33, 5,  35, 3,  23, 31, 45, 1,  47, 4,  34, 25, 39, 7,  41, 10, 28,
  19, 43, 0,  46, 2,  22, 13, 37, 6,  40, 8,  16, 30, 44, 18, 42, 20, 32, 24, 38, 12, 36, 14, 26,
  16, 28, 8,  26, 10, 14, 22, 34, 2,  32, 4,  20, 35, 46, 5,  44, 0,  30, 29, 40, 11, 38, 6,  24,
  23, 47, 3,  42, 1,  18, 17, 41, 9,  36, 7,  12, 33, 43, 21, 45, 19, 31, 27, 37, 15, 39, 13, 25,
  17, 29, 9,  27, 11, 15, 23, 35, 3,  33, 5,  21, 34, 47, 4,  45, 1,  31, 28, 41, 10, 39, 7,  25,
  22, 46, 2,  43, 0,  19, 16, 40, 8,  37, 6,  13, 32, 42, 20, 44, 18, 30, 26, 36, 14, 38, 12, 24,
  18, 30, 42, 32, 44, 20, 12, 24, 36, 26, 38, 14, 25, 7,  39, 10, 41, 28, 31, 1,  45, 4,  47, 34,
  13, 6,  37, 8,  40, 16, 19, 0,  43, 2,  46, 22, 27, 9,  15, 11, 17, 29, 33, 3,  21, 5,  23, 35,
  19, 31, 43, 33, 45, 21, 13, 25, 37, 27, 39, 15, 24, 6,  38, 11, 40, 29, 30, 0,  44, 5,  46, 35,
  12, 7,  36, 9,  41, 17, 18, 1,  42, 3,  47, 23, 26, 8,  14, 10, 16, 28, 32, 2,  20, 4,  22, 34,
  20, 32, 44, 30, 42, 18, 14, 26, 38, 24, 36, 12, 28, 10, 41, 7,  39, 25, 34, 4,  47, 1,  45, 31,
  16, 8,  40, 6,  37, 13, 22, 2,  46, 0,  43, 19, 29, 11, 17, 9,  15, 27, 35, 5,  23, 3,  21, 33,
  21, 33, 45, 31, 43, 19, 15, 27, 39, 25, 37, 13, 29, 11, 40, 6,  38, 24, 35, 5,  46, 0,  44, 30,
  17, 9,  41, 7,  36, 12, 23, 3,  47, 1,  42, 18, 28, 10, 16, 8,  14, 26, 34, 4,  22, 2,  20, 32,
  22, 34, 46, 35, 47, 23, 16, 28, 40, 29, 41, 17, 26, 8,  36, 9,  37, 27, 32, 2,  42, 3,  43, 33,
  14, 10, 38, 11, 39, 15, 20, 4,  44, 5,  45, 21, 24, 6,  12, 7,  13, 25, 30, 0,  18, 1,  19, 31,
  23, 35, 47, 34, 46, 22, 17, 29, 41, 28, 40, 16, 27, 9,  37, 8,  36, 26, 33, 3,  43, 2,  42, 32,
  15, 11, 39, 10, 38, 14, 21, 5,  45, 4,  44, 20, 25, 7,  13, 6,  12, 24, 31, 1,  19, 0,  18, 30,
  24, 12, 25, 7,  13, 6,  30, 18, 31, 1,  19, 0,  42, 32, 43, 2,  33, 3,  36, 26, 37, 8,  27, 9,
  44, 20, 45, 4,  21, 5,  38, 14, 39, 10, 15, 11, 47, 34, 46, 22, 35, 23, 41, 28, 40, 16, 29, 17,
  25, 13, 24, 6,  12, 7,  31, 19, 30, 0,  18, 1,  43, 33, 42, 3,  32, 2,  37, 27, 36, 9,  26, 8,
  45, 21, 44, 5,  20, 4,  39, 15, 38, 11, 14, 10, 46, 35, 47, 23, 34, 22, 40, 29, 41, 17, 28, 16,
  26, 14, 28, 10, 16, 8,  32, 20, 34, 4,  22, 2,  44, 30, 46, 0,  35, 5,  38, 24, 40, 6,  29, 11,
  42, 18, 47, 1,  23, 3,  36, 12, 41, 7,  17, 9,  45, 31, 43, 19, 33, 21, 39, 25, 37, 13, 27, 15,
  27, 15, 29, 11, 17, 9,  33, 21, 35, 5,  23, 3,  45, 31, 47, 1,  34, 4,  39, 25, 41, 7,  28, 10,
  43, 19, 46, 0,  22, 2,  37, 13, 40, 6,  16, 8,  44, 30, 42, 18, 32, 20, 38, 24, 36, 12, 26, 14,
  28, 16, 26, 8,  14, 10, 34, 22, 32, 2,  20, 4,  46, 35, 44, 5,  30, 0,  40, 29, 38, 11, 24, 6,
  47, 23, 42, 3,  18, 1,  41, 17, 36, 9,  12, 7,  43, 33, 45, 21, 31, 19, 37, 27, 39, 15, 25, 13,
  29, 17, 27, 9,  15, 11, 35, 23, 33, 3,  21, 5,  47, 34, 45, 4,  31, 1,  41, 28, 39, 10, 25, 7,
  46, 22, 43, 2,  19, 0,  40, 16, 37, 8,  13, 6,  42, 32, 44, 20, 30, 18, 36, 26, 38, 14, 24, 12,
  30, 18, 32, 42, 20, 44, 24, 12, 26, 36, 14, 38, 7,  25, 10, 39, 28, 41, 1,  31, 4,  45, 34, 47,
  6,  13, 8,  37, 16, 40, 0,  19, 2,  43, 22, 46, 9,  27, 11, 15, 29, 17, 3,  33, 5,  21, 35, 23,
  31, 19, 33, 43, 21, 45, 25, 13, 27, 37, 15, 39, 6,  24, 11, 38, 29, 40, 0,  30, 5,  44, 35, 46,
  7,  12, 9,  36, 17, 41, 1,  18, 3,  42, 23, 47, 8,  26, 10, 14, 28, 16, 2,  32, 4,  20, 34, 22,
  32, 20, 30, 44, 18, 42, 26, 14, 24, 38, 12, 36, 10, 28, 7,  41, 25, 39, 4,  34, 1,  47, 31, 45,
  8,  16, 6,  40, 13, 37, 2,  22, 0,  46, 19, 43, 11, 29, 9,  17, 27, 15, 5,  35, 3,  23, 33, 21,
  33, 21, 31, 45, 19, 43, 27, 15, 25, 39, 13, 37, 11, 29, 6,  40, 24, 38, 5,  35, 0,  46, 30, 44,
  9,  17, 7,  41, 12, 36, 3,  23, 1,  47, 18, 42, 10, 28, 8,  16, 26, 14, 4,  34, 2,  22, 32, 20,
  34, 22, 35, 46, 23, 47, 28, 16, 29, 40, 17, 41, 8,  26, 9,  36, 27, 37, 2,  32, 3,  42, 33, 43,
  10, 14, 11, 38, 15, 39, 4,  20, 5,  44, 21, 45, 6,  24, 7,  12, 25, 13, 0,  30, 1,  18, 31, 19,
  35, 23, 34, 47, 22, 46, 29, 17, 28, 41, 16, 40, 9,  27, 8,  37, 26, 36, 3,  33, 2,  43, 32, 42,
  11, 15, 10, 39, 14, 38, 5,  21, 4,  45, 20, 44, 7,  25, 6,  13, 24, 12, 1,  31, 0,  19, 30, 18,
  36, 38, 41, 39, 40, 37, 42, 44, 47, 45, 46, 43, 20, 18, 22, 19, 23, 21, 14, 12, 16, 13, 17, 15,
  32, 30, 34, 31, 35, 33, 26, 24, 28, 25, 29, 27, 4,  1,  2,  0,  3,  5,  10, 7,  8,  6,  9,  11,
  37, 39, 40, 38, 41, 36, 43, 45, 46, 44, 47, 42, 21, 19, 23, 18, 22, 20, 15, 13, 17, 12, 16, 14,
  33, 31, 35, 30, 34, 32, 27, 25, 29, 24, 28, 26, 5,  0,  3,  1,  2,  4,  11, 6,  9,  7,  8,  10,
  38, 36, 39, 41, 37, 40, 44, 42, 45, 47, 43, 46, 18, 20, 19, 22, 21, 23, 12, 14, 13, 16, 15, 17,
  30, 32, 31, 34, 33, 35, 24, 26, 25, 28, 27, 29, 1,  4,  0,  2,  5,  3,  7,  10, 6,  8,  11, 9,
  39, 37, 38, 40, 36, 41, 45, 43, 44, 46, 42, 47, 19, 21, 18, 23, 20, 22, 13, 15, 12, 17, 14, 16,
  31, 33, 30, 35, 32, 34, 25, 27, 24, 29, 26, 28, 0,  5,  1,  3,  4,  2,  6,  11, 7,  9,  10, 8,
  40, 41, 37, 36, 39, 38, 46, 47, 43, 42, 45, 44, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12,
  35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 3,  2,  5,  4,  0,  1,  9,  8,  11, 10, 6,  7,
  41, 40, 36, 37, 38, 39, 47, 46, 42, 43, 44, 45, 22, 23, 20, 21, 18, 19, 16, 17, 14, 15, 12, 13,
  34, 35, 32, 33, 30, 31, 28, 29, 26, 27, 24, 25, 2,  3,  4,  5,  1,  0,  8,  9,  10, 11, 7,  6,
  42, 44, 18, 20, 30, 32, 36, 38, 12, 14, 24, 26, 39, 41, 25, 28, 7,  10, 45, 47, 31, 34, 1,  4,
  37, 40, 13, 16, 6,  8,  43, 46, 19, 22, 0,  2,  15, 17, 27, 29, 9,  11, 21, 23, 33, 35, 3,  5,
  43, 45, 19, 21, 31, 33, 37, 39, 13, 15, 25, 27, 38, 40, 24, 29, 6,  11, 44, 46, 30, 35, 0,  5,
  36, 41, 12, 17, 7,  9,  42, 47, 18, 23, 1,  3,  14, 16, 26, 28, 8,  10, 20, 22, 32, 34, 2,  4,
  44, 42, 20, 18, 32, 30, 38, 36, 14, 12, 26, 24, 41, 39, 28, 25, 10, 7,  47, 45, 34, 31, 4,  1,
  40, 37, 16, 13, 8,  6,  46, 43, 22, 19, 2,  0,  17, 15, 29, 27, 11, 9,  23, 21, 35, 33, 5,  3,
  45, 43, 21, 19, 33, 31, 39, 37, 15, 13, 27, 25, 40, 38, 29, 24, 11, 6,  46, 44, 35, 30, 5,  0,
  41, 36, 17, 12, 9,  7,  47, 42, 23, 18, 3,  1,  16, 14, 28, 26, 10, 8,  22, 20, 34, 32, 4,  2,
  46, 47, 22, 23, 34, 35, 40, 41, 16, 17, 28, 29, 36, 37, 26, 27, 8,  9,  42, 43, 32, 33, 2,  3,
  38, 39, 14, 15, 10, 11, 44, 45, 20, 21, 4,  5,  12, 13, 24, 25, 6,  7,  18, 19, 30, 31, 0,  1,
  47, 46, 23, 22, 35, 34, 41, 40, 17, 16, 29, 28, 37, 36, 27, 26, 9,  8,  43, 42, 33, 32, 3,  2,
  39, 38, 15, 14, 11, 10, 45, 44, 21, 20, 5,  4,  13, 12, 25, 24, 7,  6,  19, 18, 31, 30, 1,  0,
  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
  1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
  25, 24, 27, 26, 29, 28, 31, 30, 33, 32, 35, 34, 37, 36, 39, 38, 41, 40, 43, 42, 45, 44, 47, 46,
  2,  4,  0,  5,  1,  3,  8,  10, 6,  11, 7,  9,  14, 16, 12, 17, 13, 15, 20, 22, 18, 23, 19, 21,
  26, 28, 24, 29, 25, 27, 32, 34, 30, 35, 31, 33, 38, 40, 36, 41, 37, 39, 44, 46, 42, 47, 43, 45,
  3,  5,  1,  4,  0,  2,  9,  11, 7,  10, 6,  8,  15, 17, 13, 16, 12, 14, 21, 23, 19, 22, 18, 20,
  27, 29, 25, 28, 24, 26, 33, 35, 31, 34, 30, 32, 39, 41, 37, 40, 36, 38, 45, 47, 43, 46, 42, 44,
  4,  2,  5,  0,  3,  1,  10, 8,  11, 6,  9,  7,  16, 14, 17, 12, 15, 13, 22, 20, 23, 18, 21, 19,
  28, 26, 29, 24, 27, 25, 34, 32, 35, 30, 33, 31, 40, 38, 41, 36, 39, 37, 46, 44, 47, 42, 45, 43,
  5,  3,  4,  1,  2,  0,  11, 9,  10, 7,  8,  6,  17, 15, 16, 13, 14, 12, 23, 21, 22, 19, 20, 18,
  29, 27, 28, 25, 26, 24, 35, 33, 34, 31, 32, 30, 41, 39, 40, 37, 38, 36, 47, 45, 46, 43, 44, 42,
  6,  7,  12, 13, 18, 19, 0,  1,  14, 15, 20, 21, 2,  3,  8,  9,  22, 23, 4,  5,  10, 11, 16, 17,
  30, 31, 36, 37, 42, 43, 24, 25, 38, 39, 44, 45, 26, 27, 32, 33, 46, 47, 28, 29, 34, 35, 40, 41,
  7,  6,  13, 12, 19, 18, 1,  0,  15, 14, 21, 20, 3,  2,  9,  8,  23, 22, 5,  4,  11, 10, 17, 16,
  31, 30, 37, 36, 43, 42, 25, 24, 39, 38, 45, 44, 27, 26, 33, 32, 47, 46, 29, 28, 35, 34, 41, 40,
  8,  10, 14, 16, 20, 22, 2,  4,  12, 17, 18, 23, 0,  5,  6,  11, 19, 21, 1,  3,  7,  9,  13, 15,
  32, 34, 38, 40, 44, 46, 26, 28, 36, 41, 42, 47, 24, 29, 30, 35, 43, 45, 25, 27, 31, 33, 37, 39,
  9,  11, 15, 17, 21, 23, 3,  5,  13, 16, 19, 22, 1,  4,  7,  10, 18, 20, 0,  2,  6,  8,  12, 14,
  33, 35, 39, 41, 45, 47, 27, 29, 37, 40, 43, 46, 25, 28, 31, 34, 42, 44, 24, 26, 30, 32, 36, 38,
  10, 8,  16, 14, 22, 20, 4,  2,  17, 12, 23, 18, 5,  0,  11, 6,  21, 19, 3,  1,  9,  7,  15, 13,
  34, 32, 40, 38, 46, 44, 28, 26, 41, 36, 47, 42, 29, 24, 35, 30, 45, 43, 27, 25, 33, 31, 39, 37,
  11, 9,  17, 15, 23, 21, 5,  3,  16, 13, 22, 19, 4,  1,  10, 7,  20, 18, 2,  0,  8,  6,  14, 12,
  35, 33, 41, 39, 47, 45, 29, 27, 40, 37, 46, 43, 28, 25, 34, 31, 44, 42, 26, 24, 32, 30, 38, 36,
  12, 18, 6,  19, 7,  13, 14, 20, 0,  21, 1,  15, 8,  22, 2,  23, 3,  9,  10, 16, 4,  17, 5,  11,
  36, 42, 30, 43, 31, 37, 38, 44, 24, 45, 25, 39, 32, 46, 26, 47, 27, 33, 34, 40, 28, 41, 29, 35,
  13, 19, 7,  18, 6,  12, 15, 21, 1,  20, 0,  14, 9,  23, 3,  22, 2,  8,  11, 17, 5,  16, 4,  10,
  37, 43, 31, 42, 30, 36, 39, 45, 25, 44, 24, 38, 33, 47, 27, 46, 26, 32, 35, 41, 29, 40, 28, 34,
  14, 20, 8,  22, 10, 16, 12, 18, 2,  23, 4,  17, 6,  19, 0,  21, 5,  11, 7,  13, 1,  15, 3,  9,
  38, 44, 32, 46, 34, 40, 36, 42, 26, 47, 28, 41, 30, 43, 24, 45, 29, 35, 31, 37, 25, 39, 27, 33,
  15, 21, 9,  23, 11, 17, 13, 19, 3,  22, 5,  16, 7,  18, 1,  20, 4,  10, 6,  12, 0,  14, 2,  8,
  39, 45, 33, 47, 35, 41, 37, 43, 27, 46, 29, 40, 31, 42, 25, 44, 28, 34, 30, 36, 24, 38, 26, 32,
  16, 22, 10, 20, 8,  14, 17, 23, 4,  18, 2,  12, 11, 21, 5,  19, 0,  6,  9,  15, 3,  13, 1,  7,
  40, 46, 34, 44, 32, 38, 41, 47, 28, 42, 26, 36, 35, 45, 29, 43, 24, 30, 33, 39, 27, 37, 25, 31,
  17, 23, 11, 21, 9,  15, 16, 22, 5,  19, 3,  13, 10, 20, 4,  18, 1,  7,  8,  14, 2,  12, 0,  6,
  41, 47, 35, 45, 33, 39, 40, 46, 29, 43, 27, 37, 34, 44, 28, 42, 25, 31, 32, 38, 26, 36, 24, 30,
  18, 12, 19, 6,  13, 7,  20, 14, 21, 0,  15, 1,  22, 8,  23, 2,  9,  3,  16, 10, 17, 4,  11, 5,
  42, 36, 43, 30, 37, 31, 44, 38, 45, 24, 39, 25, 46, 32, 47, 26, 33, 27, 40, 34, 41, 28, 35, 29,
  19, 13, 18, 7,  12, 6,  21, 15, 20, 1,  14, 0,  23, 9,  22, 3,  8,  2,  17, 11, 16, 5,  10, 4,
  43, 37, 42, 31, 36, 30, 45, 39, 44, 25, 38, 24, 47, 33, 46, 27, 32, 26, 41, 35, 40, 29, 34, 28,
  20, 14, 22, 8,  16, 10, 18, 12, 23, 2,  17, 4,  19, 6,  21, 0,  11, 5,  13, 7,  15, 1,  9,  3,
  44, 38, 46, 32, 40, 34, 42, 36, 47, 26, 41, 28, 43, 30, 45, 24, 35, 29, 37, 31, 39, 25, 33, 27,
  21, 15, 23, 9,  17, 11, 19, 13, 22, 3,  16, 5,  18, 7,  20, 1,  10, 4,  12, 6,  14, 0,  8,  2,
  45, 39, 47, 33, 41, 35, 43, 37, 46, 27, 40, 29, 42, 31, 44, 25, 34, 28, 36, 30, 38, 24, 32, 26,
  22, 16, 20, 10, 14, 8,  23, 17, 18, 4,  12, 2,  21, 11, 19, 5,  6,  0,  15, 9,  13, 3,  7,  1,
  46, 40, 44, 34, 38, 32, 47, 41, 42, 28, 36, 26, 45, 35, 43, 29, 30, 24, 39, 33, 37, 27, 31, 25,
  23, 17, 21, 11, 15, 9,  22, 16, 19, 5,  13, 3,  20, 10, 18, 4,  7,  1,  14, 8,  12, 2,  6,  0,
  47, 41, 45, 35, 39, 33, 46, 40, 43, 29, 37, 27, 44, 34, 42, 28, 31, 25, 38, 32, 36, 26, 30, 24,
  24, 30, 26, 36, 32, 38, 25, 31, 28, 42, 34, 44, 27, 37, 29, 43, 40, 46, 33, 39, 35, 45, 41, 47,
  0,  6,  2,  12, 8,  14, 1,  7,  4,  18, 10, 20, 3,  13, 5,  19, 16, 22, 9,  15, 11, 21, 17, 23,
  25, 31, 27, 37, 33, 39, 24, 30, 29, 43, 35, 45, 26, 36, 28, 42, 41, 47, 32, 38, 34, 44, 40, 46,
  1,  7,  3,  13, 9,  15, 0,  6,  5,  19, 11, 21, 2,  12, 4,  18, 17, 23, 8,  14, 10, 20, 16, 22,
  26, 32, 24, 38, 30, 36, 28, 34, 25, 44, 31, 42, 29, 40, 27, 46, 37, 43, 35, 41, 33, 47, 39, 45,
  2,  8,  0,  14, 6,  12, 4,  10, 1,  20, 7,  18, 5,  16, 3,  22, 13, 19, 11, 17, 9,  23, 15, 21,
  27, 33, 25, 39, 31, 37, 29, 35, 24, 45, 30, 43, 28, 41, 26, 47, 36, 42, 34, 40, 32, 46, 38, 44,
  3,  9,  1,  15, 7,  13, 5,  11, 0,  21, 6,  19, 4,  17, 2,  23, 12, 18, 10, 16, 8,  22, 14, 20,
  28, 34, 29, 40, 35, 41, 26, 32, 27, 46, 33, 47, 24, 38, 25, 44, 39, 45, 30, 36, 31, 42, 37, 43,
  4,  10, 5,  16, 11, 17, 2,  8,  3,  22, 9,  23, 0,  14, 1,  20, 15, 21, 6,  12, 7,  18, 13, 19,
  29, 35, 28, 41, 34, 40, 27, 33, 26, 47, 32, 46, 25, 39, 24, 45, 38, 44, 31, 37, 30, 43, 36, 42,
  5,  11, 4,  17, 10, 16, 3,  9,  2,  23, 8,  22, 1,  15, 0,  21, 14, 20, 7,  13, 6,  19, 12, 18,
  30, 24, 36, 26, 38, 32, 31, 25, 42, 28, 44, 34, 37, 27, 43, 29, 46, 40, 39, 33, 45, 35, 47, 41,
  6,  0,  12, 2,  14, 8,  7,  1,  18, 4,  20, 10, 13, 3,  19, 5,  22, 16, 15, 9,  21, 11, 23, 17,
  31, 25, 37, 27, 39, 33, 30, 24, 43, 29, 45, 35, 36, 26, 42, 28, 47, 41, 38, 32, 44, 34, 46, 40,
  7,  1,  13, 3,  15, 9,  6,  0,  19, 5,  21, 11, 12, 2,  18, 4,  23, 17, 14, 8,  20, 10, 22, 16,
  32, 26, 38, 24, 36, 30, 34, 28, 44, 25, 42, 31, 40, 29, 46, 27, 43, 37, 41, 35, 47, 33, 45, 39,
  8,  2,  14, 0,  12, 6,  10, 4,  20, 1,  18, 7,  16, 5,  22, 3,  19, 13, 17, 11, 23, 9,  21, 15,
  33, 27, 39, 25, 37, 31, 35, 29, 45, 24, 43, 30, 41, 28, 47, 26, 42, 36, 40, 34, 46, 32, 44, 38,
  9,  3,  15, 1,  13, 7,  11, 5,  21, 0,  19, 6,  17, 4,  23, 2,  18, 12, 16, 10, 22, 8,  20, 14,
  34, 28, 40, 29, 41, 35, 32, 26, 46, 27, 47, 33, 38, 24, 44, 25, 45, 39, 36, 30, 42, 31, 43, 37,
  10, 4,  16, 5,  17, 11, 8,  2,  22, 3,  23, 9,  14, 0,  20, 1,  21, 15, 12, 6,  18, 7,  19, 13,
  35, 29, 41, 28, 40, 34, 33, 27, 47, 26, 46, 32, 39, 25, 45, 24, 44, 38, 37, 31, 43, 30, 42, 36,
  11, 5,  17, 4,  16, 10, 9,  3,  23, 2,  22, 8,  15, 1,  21, 0,  20, 14, 13, 7,  19, 6,  18, 12,
  36, 38, 30, 32, 24, 26, 42, 44, 31, 34, 25, 28, 43, 46, 37, 40, 27, 29, 45, 47, 39, 41, 33, 35,
  12, 14, 6,  8,  0,  2,  18, 20, 7,  10, 1,  4,  19, 22, 13, 16, 3,  5,  21, 23, 15, 17, 9,  11,
  37, 39, 31, 33, 25, 27, 43, 45, 30, 35, 24, 29, 42, 47, 36, 41, 26, 28, 44, 46, 38, 40, 32, 34,
  13, 15, 7,  9,  1,  3,  19, 21, 6,  11, 0,  5,  18, 23, 12, 17, 2,  4,  20, 22, 14, 16, 8,  10,
  38, 36, 32, 30, 26, 24, 44, 42, 34, 31, 28, 25, 46, 43, 40, 37, 29, 27, 47, 45, 41, 39, 35, 33,
  14, 12, 8,  6,  2,  0,  20, 18, 10, 7,  4,  1,  22, 19, 16, 13, 5,  3,  23, 21, 17, 15, 11, 9,
  39, 37, 33, 31, 27, 25, 45, 43, 35, 30, 29, 24, 47, 42, 41, 36, 28, 26, 46, 44, 40, 38, 34, 32,
  15, 13, 9,  7,  3,  1,  21, 19, 11, 6,  5,  0,  23, 18, 17, 12, 4,  2,  22, 20, 16, 14, 10, 8,
  40, 41, 34, 35, 28, 29, 46, 47, 32, 33, 26, 27, 44, 45, 38, 39, 24, 25, 42, 43, 36, 37, 30, 31,
  16, 17, 10, 11, 4,  5,  22, 23, 8,  9,  2,  3,  20, 21, 14, 15, 0,  1,  18, 19, 12, 13, 6,  7,
  41, 40, 35, 34, 29, 28, 47, 46, 33, 32, 27, 26, 45, 44, 39, 38, 25, 24, 43, 42, 37, 36, 31, 30,
  17, 16, 11, 10, 5,  4,  23, 22, 9,  8,  3,  2,  21, 20, 15, 14, 1,  0,  19, 18, 13, 12, 7,  6,
  42, 44, 43, 46, 45, 47, 36, 38, 37, 40, 39, 41, 30, 32, 31, 34, 33, 35, 24, 26, 25, 28, 27, 29,
  18, 20, 19, 22, 21, 23, 12, 14, 13, 16, 15, 17, 6,  8,  7,  10, 9,  11, 0,  2,  1,  4,  3,  5,
  43, 45, 42, 47, 44, 46, 37, 39, 36, 41, 38, 40, 31, 33, 30, 35, 32, 34, 25, 27, 24, 29, 26, 28,
  19, 21, 18, 23, 20, 22, 13, 15, 12, 17, 14, 16, 7,  9,  6,  11, 8,  10, 1,  3,  0,  5,  2,  4,
  44, 42, 46, 43, 47, 45, 38, 36, 40, 37, 41, 39, 32, 30, 34, 31, 35, 33, 26, 24, 28, 25, 29, 27,
  20, 18, 22, 19, 23, 21, 14, 12, 16, 13, 17, 15, 8,  6,  10, 7,  11, 9,  2,  0,  4,  1,  5,  3,
  45, 43, 47, 42, 46, 44, 39, 37, 41, 36, 40, 38, 33, 31, 35, 30, 34, 32, 27, 25, 29, 24, 28, 26,
  21, 19, 23, 18, 22, 20, 15, 13, 17, 12, 16, 14, 9,  7,  11, 6,  10, 8,  3,  1,  5,  0,  4,  2,
  46, 47, 44, 45, 42, 43, 40, 41, 38, 39, 36, 37, 34, 35, 32, 33, 30, 31, 28, 29, 26, 27, 24, 25,
  22, 23, 20, 21, 18, 19, 16, 17, 14, 15, 12, 13, 10, 11, 8,  9,  6,  7,  4,  5,  2,  3,  0,  1,
  47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24,
  23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9,  8,  7,  6,  5,  4,  3,  2,  1,  0,
  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  1,  0,  3,  2,  5,  4,  7,  6,  9,  8,  11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
  2,  4,  0,  5,  1,  3,  8,  10, 6,  11, 7,  9,  14, 16, 12, 17, 13, 15, 20, 22, 18, 23, 19, 21,
  3,  5,  1,  4,  0,  2,  9,  11, 7,  10, 6,  8,  15, 17, 13, 16, 12, 14, 21, 23, 19, 22, 18, 20,
  4,  2,  5,  0,  3,  1,  10, 8,  11, 6,  9,  7,  16, 14, 17, 12, 15, 13, 22, 20, 23, 18, 21, 19,
  5,  3,  4,  1,  2,  0,  11, 9,  10, 7,  8,  6,  17, 15, 16, 13, 14, 12, 23, 21, 22, 19, 20, 18,
  6,  7,  8,  9,  10, 11, 0,  1,  2,  3,  4,  5,  18, 19, 20, 21, 22, 23, 12, 13, 14, 15, 16, 17,
  7,  6,  9,  8,  11, 10, 1,  0,  3,  2,  5,  4,  19, 18, 21, 20, 23, 22, 13, 12, 15, 14, 17, 16,
  8,  10, 6,  11, 7,  9,  2,  4,  0,  5,  1,  3,  20, 22, 18, 23, 19, 21, 14, 16, 12, 17, 13, 15,
  9,  11, 7,  10, 6,  8,  3,  5,  1,  4,  0,  2,  21, 23, 19, 22, 18, 20, 15, 17, 13, 16, 12, 14,
  10, 8,  11, 6,  9,  7,  4,  2,  5,  0,  3,  1,  22, 20, 23, 18, 21, 19, 16, 14, 17, 12, 15, 13,
  11, 9,  10, 7,  8,  6,  5,  3,  4,  1,  2,  0,  23, 21, 22, 19, 20, 18, 17, 15, 16, 13, 14, 12,
  12, 14, 13, 16, 15, 17, 18, 20, 19, 22, 21, 23, 0,  2,  1,  4,  3,  5,  6,  8,  7,  10, 9,  11,
  13, 15, 12, 17, 14, 16, 19, 21, 18, 23, 20, 22, 1,  3,  0,  5,  2,  4,  7,  9,  6,  11, 8,  10,
  14, 12, 16, 13, 17, 15, 20, 18, 22, 19, 23, 21, 2,  0,  4,  1,  5,  3,  8,  6,  10, 7,  11, 9,
  15, 13, 17, 12, 16, 14, 21, 19, 23, 18, 22, 20, 3,  1,  5,  0,  4,  2,  9,  7,  11, 6,  10, 8,
  16, 17, 14, 15, 12, 13, 22, 23, 20, 21, 18, 19, 4,  5,  2,  3,  0,  1,  10, 11, 8,  9,  6,  7,
  17, 16, 15, 14, 13, 12, 23, 22, 21, 20, 19, 18, 5,  4,  3,  2,  1,  0,  11, 10, 9,  8,  7,  6,
  18, 20, 19, 22, 21, 23, 12, 14, 13, 16, 15, 17, 6,  8,  7,  10, 9,  11, 0,  2,  1,  4,  3,  5,
  19, 21, 18, 23, 20, 22, 13, 15, 12, 17, 14, 16, 7,  9,  6,  11, 8,  10, 1,  3,  0,  5,  2,  4,
  20, 18, 22, 19, 23, 21, 14, 12, 16, 13, 17, 15, 8,  6,  10, 7,  11, 9,  2,  0,  4,  1,  5,  3,
  21, 19, 23, 18, 22, 20, 15, 13, 17, 12, 16, 14, 9,  7,  11, 6,  10, 8,  3,  1,  5,  0,  4,  2,
  22, 23, 20, 21, 18, 19, 16, 17, 14, 15, 12, 13, 10, 11, 8,  9,  6,  7,  4,  5,  2,  3,  0,  1,
  23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9,  8,  7,  6,  5,  4,  3,  2,  1,  0};

} // namespace
namespace compact_dxa
{
int lattice_neighbor_width(int lattice) { return lattices[lattice].count; }
void crystal_tables(dxa_accel::Config& config, native_clusters::Frame& frame)
{
  for (int t = 0; t < 6; ++t) {
    std::copy_n(reference_bonds[t], 16, config.reference_bonds[t]);
    std::copy_n(reference_cna[t], 16, config.reference_cna[t]);
  }
  frame.lattices.assign(std::begin(lattices), std::end(lattices));
  frame.vectors.assign(std::begin(ideal_vectors), std::end(ideal_vectors));
  frame.sym.assign(std::begin(symmetry), std::end(symmetry));
  frame.inverse_products.assign(std::begin(inverse_products), std::end(inverse_products));
}
} // namespace compact_dxa

// Adapted from OVITO 5c2fa55c, StructureAnalysis, NearestNeighborFinder and
// DelaunayTessellation. GPUMD stores its cell in row-major order.

namespace compact_dxa
{
namespace
{
dxa_geometry::Cell simulation_cell(const double* h, const int* pbc)
{
  dxa_geometry::Cell cell{};
  for (int i = 0; i < 3; ++i) {
    cell.periodic[i] = bool(pbc[i]);
    for (int j = 0; j < 3; ++j)
      cell.h[i][j] = h[3 * i + j];
  }
  cell.normal_epsilon = 1e-12;
  const double determinant =
    dxa_geometry::det(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]);
  if (!std::isfinite(determinant) || std::abs(determinant) <= cell.normal_epsilon)
    PRINT_INPUT_ERROR("Degenerate DXA simulation cell");
  for (int i = 0; i < 3; ++i) {
    int a = (i + 1) % 3, b = (i + 2) % 3;
    for (int j = 0; j < 3; ++j) {
      int c = (j + 1) % 3, d = (j + 2) % 3;
      cell.inverse[i][j] =
        (cell.h[c][a] * cell.h[d][b] - cell.h[c][b] * cell.h[d][a]) / determinant;
    }
  }
  if (!dxa_geometry::prepare_cell(cell))
    PRINT_INPUT_ERROR("Invalid periodic cell for DXA");
  return cell;
}

void neighbor_configuration(const dxa_geometry::Cell& cell, dxa_accel::Config& config)
{
  for (int d = 0; d < 3; ++d) {
    config.periodic[d] = cell.periodic[d];
    config.normals[d] = {cell.normal[d][0], cell.normal[d][1], cell.normal[d][2]};
    config.inverse[d] = {cell.inverse[d][0], cell.inverse[d][1], cell.inverse[d][2]};
    config.columns[d] = {cell.h[0][d], cell.h[1][d], cell.h[2][d]};
  }
  int xlim = cell.periodic[0], ylim = cell.periodic[1], zlim = cell.periodic[2];
  for (int z = -zlim; z <= zlim; ++z)
    for (int y = -ylim; y <= ylim; ++y)
      for (int x = -xlim; x <= xlim; ++x) {
        auto d = dxa_geometry::shift(cell, x, y, z);
        config.images[config.nimages++] = {d.v[0], d.v[1], d.v[2]};
      }
  auto length2 = [](const dxa_accel::Vec& v) { return v.x * v.x + v.y * v.y + v.z * v.z; };
  std::sort(config.images, config.images + config.nimages, [&](const auto& a, const auto& b) {
    return length2(a) < length2(b);
  });
}
} // namespace

Front build_front(
  const double* xyz, int n, const double* h, const int* pbc, int lattice, bool perfect_only)
{
  if (!xyz || !h || !pbc || n <= 0 || lattice < 1 || lattice > 5)
    PRINT_INPUT_ERROR("Invalid DXA frame, cell or crystal type");
  Front out{};
  auto& frame = out.frame;
  auto cell = simulation_cell(h, pbc);
  frame.crystal = lattice;
  frame.width = lattice_neighbor_width(lattice);
  for (int i = 0; i < 3; ++i) {
    frame.cell.pbc[i] = cell.periodic[i];
    for (int j = 0; j < 3; ++j) {
      frame.cell.h.v[i][j] = cell.h[i][j];
      frame.cell.inv.v[i][j] = cell.inverse[i][j];
    }
  }
  if (lattice == 1 || lattice == 3 || lattice == 4) {
    native_clusters::Mat identity{};
    for (int d = 0; d < 3; ++d)
      identity.v[d][d] = 1.;
    frame.preferred.push_back(identity);
  }
  const std::size_t count = static_cast<std::size_t>(n);
  frame.xyz.resize(count);
  frame.types.resize(count);
  frame.neighbors.assign(count * frame.width, -1);
  {
    dxa_accel::Tree tree;
    neighbor_configuration(cell, tree.config);
    tree.config.lattice = lattice;
    tree.config.planar = !perfect_only;
    tree.config.capacity = std::min(frame.width + 1, dxa_accel::max_neighbors);
    tree.config.close_packed_factor = (1.0f + sqrt(2.0f));
    crystal_tables(tree.config, frame);
    tree.atoms.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      double x = xyz[i], y = xyz[count + i], z = xyz[2 * count + i];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
        PRINT_INPUT_ERROR("Nonfinite DXA particle position");
      tree.atoms[i] = {{x, y, z}, -1};
      frame.xyz[i] = {{x, y, z}};
    }
    std::vector<dxa_accel::Result> results;
    out.max_neighbor = dxa_accel::classify(tree, results);
    for (std::size_t i = 0; i < count; ++i) {
      const auto& atom = results[i];
      if (atom.invalid_dimension >= 0)
        PRINT_INPUT_ERROR("Simulation box is too short along a periodic cell vector for DXA");
      frame.types[i] = atom.type;
      std::copy_n(atom.ids, atom.count, frame.neighbors.data() + i * frame.width);
    }
  }
  out.graph = native_clusters::classify(frame);
  cell.ghost = 3.0 * out.max_neighbor;
  static_assert(
    sizeof(native_clusters::Vec) == 3 * sizeof(double), "DXA requires packed XYZ doubles");
  dxa_geometry::make_points(
    cell, frame.xyz[0].v, count, nullptr, out.points, out.particle, out.primary_vertices);
  auto mesh = dxa_geometry::build_topology(
    out.points.data(), out.particle.size(), out.vertices, out.adjacent);
  out.finite_cells = mesh.finite;
  dxa_geometry::measure_cells(
    out.points,
    out.particle,
    out.primary_vertices,
    out.vertices.data(),
    mesh.finite,
    out.local_index,
    out.radius2,
    out.primary_cells);
  return out;
}
} // namespace compact_dxa
