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
  Alexander Stukowski: OVITO elastic mapping and interface-mesh construction.
  OpenAI Codex: CUDA edge mapping and interface-mesh kernels.
------------------------------------------------------------------------------*/

// The edge, path and circuit conventions here follow OVITO 5c2fa55c
// ElasticMapping.cpp, CrystalPathFinder.cpp and ClusterGraph.cpp (MIT/GPL).
#include "device.cuh"
#include "trace_math.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <string>

namespace dxa_mapping
{
using native_trace::mat;
using native_trace::Matrix3;
using native_trace::vec;
using native_trace::Vector3;
using native_trace::wire;
struct View {
  const Point* points;
  const Tet* tets;
  const Atom* atoms;
  const int* first;
  const Link* links;
  int na, nt;
  native_trace::Frame cell;
};
struct Graph {
  int* out;
  int* in;
  int* assigned;
  Edge* edges;
  int* count;
};
TRACE_FN inline Matrix3 inverse(const Matrix3& m)
{
  auto& a = m.a;
  double det = (a[0][0] * a[1][1] - a[1][0] * a[0][1]) * a[2][2] -
               (a[0][0] * a[2][1] - a[2][0] * a[0][1]) * a[1][2] +
               (a[1][0] * a[2][1] - a[2][0] * a[1][1]) * a[0][2];
  Matrix3 r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      int s = (j + 1) % 3, t = (j + 2) % 3, u = (i + 1) % 3, v = (i + 2) % 3;
      r.a[i][j] = (a[s][u] * a[t][v] - a[s][v] * a[t][u]) / det;
    }
  return r;
}
struct Steps {
  int first, second, reversed;
};
TRACE_FN inline Steps transition(View v, int a, int b)
{
  if (a == b)
    return {-1, -1, 0};
  for (int i = v.first[a]; i != -1; i = v.links[i].next)
    if (v.links[i].to == b)
      return {i, -1, 0};
  bool reversed = a > b;
  if (reversed) {
    int t = a;
    a = b;
    b = t;
  }
  for (int i = v.first[a]; i != -1; i = v.links[i].next)
    for (int j = v.first[v.links[i].to]; j != -1; j = v.links[j].next)
      if (v.links[j].to == b)
        return {i, j, int(reversed)};
  return {-2, -1, 0};
}
TRACE_FN inline Matrix3 matrix(View v, Steps s, bool backwards = false)
{
  if (s.first < 0)
    return Matrix3::Identity();
  if (s.second < 0)
    return mat(v.links[backwards ? v.links[s.first].reverse : s.first].transform);
  Matrix3 m = mat(v.links[s.second].transform) * mat(v.links[s.first].transform);
  return (bool(s.reversed) != backwards) ? inverse(m) : m;
}
TRACE_FN inline int edgeId(Graph g, int a, int b)
{
  for (int k = g.out[a]; k != -1; k = g.edges[k].nextOut)
    if (g.edges[k].b == b)
      return k;
  for (int k = g.in[a]; k != -1; k = g.edges[k].nextIn)
    if (g.edges[k].a == b)
      return k;
  return -1;
}
TRACE_FN inline void buildEdges(View v, Graph g, int capacity)
{
  for (int a = 0; a < v.na; ++a) {
    g.out[a] = g.in[a] = -1;
    g.assigned[a] = v.atoms[a].cluster;
  }
  int count = 0;
  Matrix3 inv = mat(v.cell.inv);
  for (int i = 0; i < v.nt; ++i) {
    auto& t = v.tets[i];
    if (!t.primary)
      continue;
    for (int j = 0; j < 4; ++j)
      for (int k = j + 1; k < 4; ++k) {
        auto p = v.points[t.point[j]], q = v.points[t.point[k]];
        int a = p.atom, b = q.atom;
        if (a == b || edgeId(g, a, b) >= 0)
          continue;
        auto d = inv * (vec(p.x) - vec(q.x));
        bool wrapped = false;
        for (int axis = 0; axis < 3; ++axis)
          if (v.cell.periodic[axis] && fabs(d.v[axis]) >= 0.5)
            wrapped = true;
        if (wrapped)
          continue;
        if (count == capacity) {
          *g.count = -1;
          return;
        }
        g.edges[count] = {a, b, g.out[a], g.in[b], {}, {}, -2, -1, 0};
        g.out[a] = count;
        g.in[b] = count;
        ++count;
      }
  }
  *g.count = count;
  bool changed;
  do {
    changed = false;
    for (int a = 0; a < v.na; ++a)
      if (!g.assigned[a]) {
        for (int k = g.out[a]; k != -1; k = g.edges[k].nextOut)
          if ((g.assigned[a] = g.assigned[g.edges[k].b]))
            break;
        if (!g.assigned[a])
          for (int k = g.in[a]; k != -1; k = g.edges[k].nextIn)
            if ((g.assigned[a] = g.assigned[g.edges[k].a]))
              break;
        if (g.assigned[a])
          changed = true;
      }
  } while (changed);
}
TRACE_FN inline int neighbor(const Atom& a, int target)
{
  for (int j = 0; j < a.degree; ++j)
    if (a.neighbors[j] == target)
      return j;
  return -1;
}
struct Path {
  Vector3 d;
  int cluster;
};
struct Node {
  Path path;
  int atom, depth, slot;
};
// At depth <=3 a degree-16 search can enqueue at most 1+16+256+4096 nodes.
struct Scratch {
  Node queue[4369];
  int visited[8192];
};
TRACE_FN inline int slot(Scratch& s, int atom)
{
  unsigned h = (unsigned(atom) * 2654435761u) >> 19;
  while (s.visited[h] != -1 && s.visited[h] != atom)
    h = (h + 1) & 8191u;
  return int(h);
}
TRACE_FN inline Path findPath(View v, int a, int b, Scratch& s)
{
  const Atom& start = v.atoms[a];
  const Atom& end = v.atoms[b];
  if (start.cluster) {
    int j = neighbor(start, b);
    if (j >= 0)
      return {vec(start.ideal[j]), start.cluster};
  } else if (end.cluster) {
    int j = neighbor(end, a);
    if (j >= 0)
      return {-vec(end.ideal[j]), end.cluster};
  }
  Path result{{}, 0};
  int head = 0, tail = 1;
  int first = slot(s, a);
  s.visited[first] = a;
  s.queue[0] = {{{}, 0}, a, 0, first};
  while (head != tail && !result.cluster) {
    const auto curr = s.queue[head++];
    const auto& atom = v.atoms[curr.atom];
    for (int j = 0; j < atom.degree; ++j) {
      int to = atom.neighbors[j];
      if (curr.depth >= 3 && to != b)
        continue;
      int location = slot(s, to);
      if (s.visited[location] != -1)
        continue;
      Path step{vec(atom.ideal[j]), atom.cluster};
      if (!atom.cluster) {
        const auto& other = v.atoms[to];
        if (!other.cluster)
          continue;
        int back = neighbor(other, curr.atom);
        if (back < 0)
          continue;
        step = {-vec(other.ideal[back]), other.cluster};
      }
      auto p = curr.path;
      if (p.cluster == step.cluster)
        p.d += step.d;
      else if (p.cluster) {
        auto tr = transition(v, step.cluster, p.cluster);
        if (tr.first == -2)
          continue;
        p.d += matrix(v, tr) * step.d;
      } else
        p = step;
      if (to == b) {
        result = p;
        break;
      }
      if (curr.depth < 3) {
        s.visited[location] = to;
        s.queue[tail++] = {p, to, curr.depth + 1, location};
      }
    }
  }
  for (int k = 0; k < tail; ++k)
    s.visited[s.queue[k].slot] = -1;
  return result;
}
TRACE_FN inline void mapEdge(View v, Graph g, int i, Scratch& scratch)
{
  auto& e = g.edges[i];
  int a = g.assigned[e.a], b = g.assigned[e.b];
  if (!a || !b)
    return;
  auto p = findPath(v, e.a, e.b, scratch);
  if (!p.cluster)
    return;
  if (p.cluster != a) {
    auto move = transition(v, p.cluster, a);
    if (move.first == -2)
      return;
    p.d = matrix(v, move) * p.d;
  }
  auto t = transition(v, a, b);
  if (t.first == -2)
    return;
  e.path1 = t.first;
  e.path2 = t.second;
  e.reversed = t.reversed;
  e.ideal = wire(p.d);
  e.backIdeal = wire(t.first == -1 ? -p.d : matrix(v, t) * (-p.d));
}
TRACE_FN inline bool compatible(View v, Graph g, int i)
{
  const Tet& t = v.tets[i];
  if (t.point[0] < 0)
    return false;
  Vector3 vectors[6];
  Steps steps[6];
  bool reversed[6];
  int d = 0;
  for (int j = 0; j < 4; ++j)
    for (int k = j + 1; k < 4; ++k, ++d) {
      int a = v.points[t.point[j]].atom, b = v.points[t.point[k]].atom;
      int key = edgeId(g, a, b);
      if (key == -1 || g.edges[key].path1 == -2)
        return false;
      auto& e = g.edges[key];
      steps[d] = {e.path1, e.path2, e.reversed};
      reversed[d] = e.a != a;
      vectors[d] = vec(e.ideal);
      if (reversed[d])
        vectors[d] = e.path1 == -1 ? -vectors[d] : matrix(v, steps[d]) * (-vectors[d]);
    }
  int faces[4][3] = {{0, 4, 2}, {1, 5, 2}, {0, 3, 1}, {3, 5, 4}};
  for (int f = 0; f < 4; ++f) {
    int a = faces[f][0], b = faces[f][1], c = faces[f][2];
    Vector3 sum = vectors[a];
    sum += steps[a].first == -1 ? vectors[b] : matrix(v, steps[a], !reversed[a]) * vectors[b];
    if (!(sum - vectors[c]).isZero(1e-3))
      return false;
    if (steps[a].first != -1 || steps[b].first != -1 || steps[c].first != -1) {
      auto frank = matrix(v, steps[c], !reversed[c]) * matrix(v, steps[b], reversed[b]) *
                   matrix(v, steps[a], reversed[a]);
      if (!frank.equals(Matrix3::Identity(), 1e-4))
        return false;
    }
  }
  return true;
}
TRACE_FN inline PairMatrix resolve(View v, Requested k)
{
  Matrix3 ab = matrix(v, {k.first, k.second, 0}), ba = inverse(ab);
  PairMatrix p;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      p.forward.a[i][j] = ab.a[i][j];
      p.reverse.a[i][j] = ba.a[i][j];
    }
  return p;
}
inline View view(const Input& in)
{
  return {
    in.points.data(),
    in.cells.data(),
    in.atoms.data(),
    in.first.data(),
    in.links.data(),
    int(in.atoms.size()),
    int(in.cells.size()),
    in.cell};
}
} // namespace dxa_mapping

namespace dxa_mapping
{
inline int initialCapacity(const Input& in)
{
  if (in.cells.size() > size_t(INT_MAX) || in.atoms.size() > size_t(INT_MAX / 16))
    PRINT_INPUT_ERROR("DXA mapping index overflow");
  return std::max(1, int(in.atoms.size()) * 8);
}
inline int nextCapacity(int n)
{
  if (n > INT_MAX / 2)
    PRINT_INPUT_ERROR("DXA mapping edge limit");
  return n * 2;
}
} // namespace dxa_mapping

namespace dxa_mapping
{
namespace
{

__global__ void makeEdges(View v, Graph g, int n) { buildEdges(v, g, n); }
__global__ void labelEdges(View v, Graph g, Scratch* work, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto& s = work[i];
  for (int k = 0; k < 8192; ++k)
    s.visited[k] = -1;
  for (size_t k = i; k < static_cast<size_t>(n); k += size_t(blockDim.x) * gridDim.x)
    mapEdge(v, g, int(k), s);
}
__global__ void labelTets(View v, Graph g, unsigned char* flags)
{
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(v.nt);
       i += size_t(blockDim.x) * gridDim.x)
    flags[i] = compatible(v, g, int(i));
}
__global__ void compose(View v, const Requested* req, PairMatrix* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = resolve(v, req[i]);
}
} // namespace
Result compute(const Input& in)
{
  auto v = view(in);
  compact_dxa::DeviceArray<Point> points(in.points);
  compact_dxa::DeviceArray<Tet> cells(in.cells);
  compact_dxa::DeviceArray<Atom> atoms(in.atoms);
  compact_dxa::DeviceArray<Link> links(in.links);
  compact_dxa::DeviceArray<int> first(in.first);
  v.points = points.data();
  v.tets = cells.data();
  v.atoms = atoms.data();
  v.first = first.data();
  v.links = links.data();
  compact_dxa::DeviceArray<int> out(v.na), into(v.na), assigned(v.na), size(1);
  compact_dxa::DeviceArray<unsigned char> flags(v.nt);
  for (int cap = initialCapacity(in);; cap = nextCapacity(cap)) {
    compact_dxa::DeviceArray<Edge> edges(cap);
    Graph g{out.data(), into.data(), assigned.data(), edges.data(), size.data()};
    makeEdges<<<1, 1>>>(v, g, cap);
    CHECK(gpuGetLastError());
    int n;
    size.download(&n, 1);
    if (n < 0)
      continue;
    if (n) {
      int blocks = std::min(16, 1 + (n - 1) / 32);
      compact_dxa::DeviceArray<Scratch> work(32 * blocks);
      labelEdges<<<blocks, 32>>>(v, g, work.data(), n);
      CHECK(gpuGetLastError());
      CHECK(gpuDeviceSynchronize());
    }
    if (v.nt) {
      labelTets<<<std::min(4096, 1 + (v.nt - 1) / 128), 128>>>(v, g, flags.data());
      CHECK(gpuGetLastError());
    }
    Result r;
    r.clusters.resize(v.na);
    r.edges.resize(n);
    r.compatible.resize(v.nt);
    assigned.download(r.clusters.data(), v.na);
    edges.download(r.edges.data(), n);
    flags.download(r.compatible.data(), v.nt);
    return r;
  }
}
std::vector<PairMatrix> resolvePairs(const Input& in, const std::vector<Requested>& keys)
{
  std::vector<PairMatrix> r(keys.size());
  if (keys.empty())
    return r;
  auto v = view(in);
  compact_dxa::DeviceArray<Link> links(in.links);
  v.links = links.data();
  compact_dxa::DeviceArray<Requested> req(keys);
  compact_dxa::DeviceArray<PairMatrix> pairs(keys.size());
  compose<<<(keys.size() + 63) / 64, 64>>>(v, req.data(), pairs.data(), int(keys.size()));
  CHECK(gpuGetLastError());
  pairs.download(r.data(), r.size());
  return r;
}
} // namespace dxa_mapping

////////////////////////////////////////////////////////////////////////////////////////
//
//  Copyright 2019 Alexander Stukowski
//
//  This file is part of OVITO (Open Visualization Tool).
//
//  OVITO is free software; you can redistribute it and/or modify it either under the
//  terms of the GNU General Public License version 3 as published by the Free Software
//  Foundation (the "GPL") or, at your option, under the terms of the MIT License.
//  If you do not alter this notice, a recipient may use your version of this
//  file under either the GPL or the MIT License.
//
//  You should have received a copy of the GPL along with this program in a
//  file ../../../../LICENSES/GPL-3.0.txt.  You should have received a copy of the MIT License along
//  with this program in a file NOTICES.txt
//
//  This software is distributed on an "AS IS" basis, WITHOUT WARRANTY OF ANY KIND,
//  either express or implied. See the GPL or the MIT License for the specific language
//  governing rights and limitations.
//
////////////////////////////////////////////////////////////////////////////////////////

// Adapted from ManifoldConstructionHelper.h and HalfEdgeMesh.cpp for one-sided DXA.

#ifdef __CUDACC__
#define DXA_MESH __host__ __device__ inline
#else
#define DXA_MESH inline
#endif
namespace dxa_mesh
{

struct Counts {
  int faces, vertices, transfers, initial_vertices, error;
};
struct View {
  Config cfg;
  const Cell* cells;
  const Vertex* vertices;
  int nc, nf, hash_slots;
  unsigned char* region;
  int* mask;
  int* first_face;
  int* cell_index;
  int* atom_to_vert;
  int* vertex_atoms;
  Face* faces;
  int* table;
  int* opposites;
  int* heads;
  int* next;
  unsigned char* visited;
  Transfer* transfers;
};

DXA_MESH int face_vertex(int f, int j)
{
  const int index[4][3] = {{2, 3, 1}, {3, 2, 0}, {1, 3, 0}, {2, 1, 0}};
  return index[f][j];
}
DXA_MESH int around(int i, int j)
{
  const int t[4][4] = {{-1, 2, 3, 1}, {3, -1, 0, 2}, {1, 3, -1, 0}, {2, 0, 1, -1}};
  return t[i][j];
}
DXA_MESH int local_vertex(const Cell& c, int v)
{
  for (int k = 0; k < 4; ++k)
    if (c.v[k] == v)
      return k;
  return -1;
}
DXA_MESH Vec delta(Vec a, Vec b) { return {{a.a[0] - b.a[0], a.a[1] - b.a[1], a.a[2] - b.a[2]}}; }
DXA_MESH bool wrapped(const Config& c, Vec a, double limit)
{
  for (int j = 0; j < 3; ++j)
    if (
      c.pbc[j] &&
      fabs(c.inverse[j][0] * a.a[0] + c.inverse[j][1] * a.a[1] + c.inverse[j][2] * a.a[2]) >= limit)
      return true;
  return false;
}
DXA_MESH unsigned char region_of(const Cell& cell, double alpha)
{
  return cell.finite && cell.compatible && cell.radius_squared < alpha;
}
DXA_MESH int face_mask(const View& v, int i, int& error)
{
  const Cell& c = v.cells[i];
  if (!v.region[i] || c.ghost)
    return 0;
  for (int j = 0; j < 3; ++j) {
    if (wrapped(v.cfg, delta(v.vertices[c.v[j]].position, v.vertices[c.v[3]].position), 0.5)) {
      error = 1;
      return 0;
    }
  }
  int result = 0;
  for (int k = 0; k < 4; ++k) {
    if (c.adj[k] < 0 || c.adj[k] >= v.nc) {
      error = 2;
      return 0;
    }
    if (!v.region[c.adj[k]])
      result |= (1 << k);
  }
  return result;
}
DXA_MESH int popcount4(int x) { return (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1); }
DXA_MESH int smallest_position(const int* a)
{
  int k = 0;
  if (a[1] < a[k])
    k = 1;
  if (a[2] < a[k])
    k = 2;
  return k;
}
DXA_MESH unsigned face_hash(const int* atoms)
{
  const int k = smallest_position(atoms);
  unsigned h = 2166136261u;
  for (int j = 0; j < 3; ++j)
    h = (h ^ unsigned(atoms[(k + j) % 3])) * 16777619u;
  return h;
}
DXA_MESH bool same_oriented(const int* a, const int* b)
{
  const int x = smallest_position(a), y = smallest_position(b);
  for (int j = 0; j < 3; ++j)
    if (a[(x + j) % 3] != b[(y + j) % 3])
      return false;
  return true;
}
DXA_MESH int face_lookup(const View& v, const int* atoms, int insert)
{
  unsigned slot = face_hash(atoms) & unsigned(v.hash_slots - 1);
  for (int tries = 0; tries < v.hash_slots; ++tries) {
    const int face = v.table[slot];
    if (face < 0) {
      if (insert >= 0)
        v.table[slot] = insert;
      return insert;
    }
    if (same_oriented(atoms, v.faces[face].atoms))
      return face;
    slot = (slot + 1u) & unsigned(v.hash_slots - 1);
  }
  return -1;
}
// Give retained faces the upstream cell/facet ordinal; give vertices their first occurrence
// ordinal. Populate the ghost-image lookup in that same order to preserve std::map::emplace
// first-wins semantics.
DXA_MESH void enumerate(const View& v, Counts& n)
{
  int next_face = 0, next_tet = 0;
  for (int i = 0; i < v.nc; ++i) {
    v.first_face[i] = next_face;
    int mask = v.mask[i];
    v.cell_index[i] = mask ? next_tet++ : -1;
    for (int f = 0; f < 4; ++f)
      if (mask & (1 << f)) {
        int id = next_face++;
        Face& tri = v.faces[id];
        tri.cell = i;
        tri.facet = f;
        for (int j = 0; j < 3; ++j) {
          int h0 = v.cells[i].v[face_vertex(f, j)];
          int h1 = v.cells[i].v[face_vertex(f, (j + 1) % 3)];
          const auto& p = v.vertices[h0];
          tri.atoms[j] = p.particle;
          tri.physical[j] = delta(v.vertices[h1].position, p.position);
          if (wrapped(v.cfg, tri.physical[j], 0.5 + v.cfg.precision)) {
            n.error = 3;
            return;
          }
          int& mv = v.atom_to_vert[p.particle];
          if (mv < 0) {
            mv = n.vertices++;
            v.vertex_atoms[mv] = p.particle;
          }
          tri.verts[j] = mv;
          int edge = id * 3 + j;
          v.next[edge] = v.heads[mv];
          v.heads[mv] = edge;
        }
        if (face_lookup(v, tri.atoms, id) < 0) {
          n.error = 4;
          return;
        }
      }
  }
  n.initial_vertices = n.vertices;
}
DXA_MESH int opposite_edge(const View& v, int edge)
{
  const Face& face = v.faces[edge / 3];
  int e = edge % 3;
  int source = face.cell, f = face.facet;
  const int s = v.cells[source].v[face_vertex(f, e)],
            t = v.cells[source].v[face_vertex(f, (e + 1) % 3)];
  // FacetCirculator::operator-- travels through the connected wedge of good tetrahedra.
  int current = source;
  for (int hop = 0; hop < v.nc; ++hop) {
    const Cell& c = v.cells[current];
    const int i = local_vertex(c, t), j = local_vertex(c, s);
    if (i < 0 || j < 0 || i == j)
      return -1;
    const int exit_face = around(i, j);
    const int target = c.adj[exit_face];
    if (target < 0 || target >= v.nc)
      return -1;
    if (!v.region[target]) {
      int other = -1;
      if (!c.ghost && (v.mask[current] & (1 << exit_face))) {
        other = v.first_face[current] + popcount4(v.mask[current] & ((1 << exit_face) - 1));
      } else {
        int atoms[3];
        for (int k = 0; k < 3; ++k)
          atoms[k] = v.vertices[c.v[face_vertex(exit_face, k)]].particle;
        other = face_lookup(v, atoms, -1);
      }
      if (other < 0)
        return -1;
      for (int k = 0; k < 3; ++k)
        if (
          v.faces[other].atoms[k] == face.atoms[(e + 1) % 3] &&
          v.faces[other].atoms[(k + 1) % 3] == face.atoms[e])
          return other * 3 + k;
      return -1;
    }
    current = target;
    if (current == source)
      return -1;
  }
  return -1;
}
// The original visits vertex stars in vertex ordinal order. Its linked list of outgoing
// halfedges is in reverse insertion order. Each additional star duplicates the vertex.
DXA_MESH void split_stars(const View& v, Counts& n)
{
  for (int vertex = 0; vertex < n.initial_vertices; ++vertex) {
    bool first = true;
    for (int a = v.heads[vertex]; a >= 0; a = v.next[a]) {
      if (v.visited[a])
        continue;
      const int duplicate = first ? vertex : n.vertices++;
      if (!first)
        v.vertex_atoms[duplicate] = v.vertex_atoms[vertex];
      int edge = a;
      do {
        if (edge < 0 || edge >= v.nf * 3 || v.visited[edge]) {
          n.error = 6;
          return;
        }
        const int opp = v.opposites[edge];
        if (opp < 0 || opp >= v.nf * 3 || v.opposites[opp] != edge) {
          n.error = 5;
          return;
        }
        v.visited[edge] = 1;
        if (!first)
          v.transfers[n.transfers++] = {edge, vertex, duplicate};
        edge = v.opposites[(edge / 3) * 3 + (edge % 3 + 2) % 3];
      } while (edge != a);
      first = false;
    }
  }
}
} // namespace dxa_mesh
#undef DXA_MESH

namespace dxa_mesh
{
namespace
{

__global__ void label_regions(View v)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < v.nc)
    v.region[i] = region_of(v.cells[i], v.cfg.alpha);
}
__global__ void count_faces(View v, Counts* n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < v.nc) {
    int error = 0, mask = face_mask(v, i, error);
    v.mask[i] = mask;
    if (mask)
      atomicAdd(&n->faces, popcount4(mask));
    if (error)
      atomicCAS(&n->error, 0, error);
  }
}
__global__ void number_faces(View v, Counts* n)
{
  if (!threadIdx.x && !blockIdx.x)
    enumerate(v, *n);
}
__global__ void opposite_links(View v, Counts* n)
{
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < v.nf * 3) {
    int match = opposite_edge(v, e);
    v.opposites[e] = match;
    if (match < 0)
      atomicCAS(&n->error, 0, 5);
  }
}
__global__ void separate_stars(View v, Counts* n)
{
  if (!threadIdx.x && !blockIdx.x && !n->error)
    split_stars(v, *n);
}
void ensure(const Counts& n)
{
  if (n.error)
    PRINT_INPUT_ERROR(
      ("CUDA DXA interface construction failed (periodic/adjacency/edge-star check " +
       std::to_string(n.error) + ")")
        .c_str());
}
} // namespace
Output construct(const Input& in)
{
  const int nc = static_cast<int>(in.cells.size());
  compact_dxa::DeviceArray<Cell> cells(in.cells);
  compact_dxa::DeviceArray<Vertex> verts(in.vertices);
  compact_dxa::DeviceArray<unsigned char> region(nc);
  compact_dxa::DeviceArray<int> mask(nc), first(nc), cell_index(nc);
  compact_dxa::DeviceArray<Counts> state(1);
  state.fill_bytes(0, 1);
  View v{};
  v.cells = cells.data();
  v.vertices = verts.data();
  v.nc = nc;
  v.cfg = in.config;
  v.mask = mask.data();
  v.first_face = first.data();
  v.cell_index = cell_index.data();
  v.region = region.data();
  constexpr int block = 128;
  if (nc) {
    label_regions<<<(nc - 1) / block + 1, block>>>(v);
    CHECK(gpuGetLastError());
    count_faces<<<(nc - 1) / block + 1, block>>>(v, state.data());
    CHECK(gpuGetLastError());
  }
  Counts n = state.download(1)[0];
  ensure(n);
  if (n.faces > std::numeric_limits<int>::max() / 4)
    PRINT_INPUT_ERROR("DXA interface face count");
  const int ne = n.faces * 3;
  int slots = 1;
  while (slots <= 2 * n.faces)
    slots *= 2;
  compact_dxa::DeviceArray<Face> faces(n.faces);
  compact_dxa::DeviceArray<int> vertex_atoms(ne), opp(ne), table(slots), atom_map(in.particles),
    heads(ne), next(ne);
  compact_dxa::DeviceArray<unsigned char> visited(ne);
  compact_dxa::DeviceArray<Transfer> transfer(ne);
  table.fill_bytes(-1, slots);
  atom_map.fill_bytes(-1, in.particles);
  heads.fill_bytes(-1, ne);
  visited.fill_bytes(0, ne);
  v.nf = n.faces;
  v.hash_slots = slots;
  v.atom_to_vert = atom_map.data();
  v.vertex_atoms = vertex_atoms.data();
  v.faces = faces.data();
  v.table = table.data();
  v.opposites = opp.data();
  v.heads = heads.data();
  v.next = next.data();
  v.visited = visited.data();
  v.transfers = transfer.data();
  number_faces<<<1, 1>>>(v, state.data());
  CHECK(gpuGetLastError());
  n = state.download(1)[0];
  ensure(n);
  if (ne) {
    opposite_links<<<(ne - 1) / block + 1, block>>>(v, state.data());
    CHECK(gpuGetLastError());
    separate_stars<<<1, 1>>>(v, state.data());
    CHECK(gpuGetLastError());
  }
  n = state.download(1)[0];
  ensure(n);
  Output out;
  out.region = region.download(nc);
  out.faces = faces.download(n.faces);
  out.opposites = opp.download(ne);
  out.vertex_atoms = vertex_atoms.download(n.vertices);
  out.cell_index = cell_index.download(nc);
  out.transfers = transfer.download(n.transfers);
  out.original_vertices = n.initial_vertices;
  return out;
}
} // namespace dxa_mesh
