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
  Alexander Stukowski: OVITO dislocation line processing and Burgers-family classification.
  OpenAI Codex: GPUMD network assembly and CUDA line statistics.
------------------------------------------------------------------------------*/

#include "analysis.cuh"
#include "device.cuh"
#include "network.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace dxa_stats
{

struct Vector {
  double x, y, z;
};

struct Segment {
  std::size_t first, end;
  int lattice;
  Vector burgers;
  bool loop, has_core;
};

struct CurveSettings {
  int smoothing;
  double spacing, coordinate_tolerance;
};

struct Prototype {
  int lattice;
  Vector burgers;
};

struct Measurement {
  std::size_t family;
  double length;
};

struct Row {
  int count;
  double length;
};

// Row 0 is Other. Rows 1..P follow prototype order; row P+1 is the total.
// Points are the unwrapped OVITO polylines in segment order. CurveSettings controls
// core-size adaptive coarsening and Taubin smoothing before measuring arc lengths.
std::vector<Row> measure(
  const std::vector<Vector>& points,
  const std::vector<Segment>& segments,
  const std::vector<Prototype>& prototypes,
  double tolerance,
  double half_sqrt3,
  const std::vector<int>& cores = {},
  CurveSettings settings = {0, 0.0, 1e-4});

} // namespace dxa_stats

////////////////////////////////////////////////////////////////////////////////////////
//  Copyright 2019 Alexander Stukowski
//  Adapted from OVITO DislocationNetwork.cpp for one CUDA thread per curve.
//  This file is part of OVITO (Open Visualization Tool).
//  OVITO is free software; you can redistribute it and/or modify it either under the
//  terms of the GNU General Public License version 3 as published by the Free Software
//  Foundation (the "GPL") or, at your option, under the terms of the MIT License.
//  If you do not alter this notice, a recipient may use your version of this
//  file under either the GPL or the MIT License.
//
//  You should have received a copy of the GPL along with this program in a
//  file ../../../../LICENSES/GPL-3.0.txt. You should have received a copy of the MIT License
//  along with this program in a file NOTICES.txt
//
//  This software is distributed on an "AS IS" basis, WITHOUT WARRANTY OF ANY KIND,
//  either express or implied. See the GPL or the MIT License for the specific language
//  governing rights and limitations.
////////////////////////////////////////////////////////////////////////////////////////

#ifdef __CUDACC__
#define DXA_CURVE __host__ __device__ inline
#else
#define DXA_CURVE inline
#endif

namespace dxa_stats
{
DXA_CURVE Vector add(Vector a, Vector b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
DXA_CURVE Vector sub(Vector a, Vector b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
DXA_CURVE Vector scale(Vector a, double s) { return {a.x * s, a.y * s, a.z * s}; }
DXA_CURVE Vector average(Vector sum, std::size_t n) { return {sum.x / n, sum.y / n, sum.z / n}; }
DXA_CURVE bool coincident(Vector a, Vector b, double tol)
{
  return fabs(a.x - b.x) <= tol && fabs(a.y - b.y) <= tol && fabs(a.z - b.z) <= tol;
}

DXA_CURVE std::size_t coarsen(
  const Vector* p,
  const int* core,
  std::size_t n,
  bool loop,
  double spacing,
  double tol,
  Vector* out)
{
  const bool same_end = coincident(p[0], p[n - 1], tol);
  if (spacing > 0 && loop && !same_end && n >= 3) {
    long long sum = 0;
    for (std::size_t i = 0; i + 1 < n; ++i)
      sum += core[i];
    const std::size_t count = n - 1;
    if (sum * spacing > double(count) * count) {
      Vector com = {0, 0, 0};
      for (std::size_t i = 0; i + 1 < n; ++i)
        com = add(com, sub(p[i], p[0]));
      const Vector shift = average(com, count);
      out[0] = add(p[0], shift);
      out[1] = add(p[n - 1], shift);
      return 2;
    }
  }
  if (spacing <= 0 || n < 4) {
    for (std::size_t i = 0; i < n; ++i)
      out[i] = p[i];
    return n;
  }
  const std::size_t min_points = same_end ? 4 : 2;
  std::size_t written = 0;
  if (!loop)
    out[written++] = p[0];

  std::size_t front = 0;
  std::size_t back = n - 1;
  std::size_t count = 0;
  long long sum = 0;
  Vector com = {0, 0, 0};
  do {
    sum += core[front];
    com = add(com, sub(p[front], p[0]));
    ++count;
    ++front;
  } while (2.0 * count * count < floor(spacing * sum) && count + 1 < n / min_points / 2);
  while (double(count) * count < floor(spacing * sum) && count < n / min_points) {
    sum += core[back];
    com = add(com, sub(p[back], p[n - 1]));
    ++count;
    --back;
  }
  const Vector shift = average(com, count);
  if (loop)
    out[written++] = add(p[0], shift);

  while (front < back) {
    std::size_t group = 0;
    long long core_sum = 0;
    Vector point_sum = {0, 0, 0};
    do {
      core_sum += core[front];
      point_sum = add(point_sum, p[front]);
      ++group;
      ++front;
    } while (double(group) * group < floor(spacing * core_sum) && group + 1 < n / min_points &&
             front != back);
    out[written++] = average(point_sum, group);
  }
  out[written++] = loop ? add(p[n - 1], shift) : p[n - 1];
  return written;
}

DXA_CURVE void
smooth(Vector* p, Vector* laplacians, std::size_t n, bool loop, int levels, double tol)
{
  if (!levels || n <= 2 || (n <= 4 && coincident(p[0], p[n - 1], tol)))
    return;
  const double k_pb = 0.1f;
  const double factors[2] = {0.5, 1.0 / (k_pb - 1.0 / 0.5)};
  for (int iteration = 0; iteration < levels; ++iteration) {
    for (int pass = 0; pass < 2; ++pass) {
      laplacians[0] =
        loop ? scale(add(sub(p[n - 2], p[n - 3]), sub(p[1], p[0])), 0.5) : Vector{0, 0, 0};
      for (std::size_t i = 1; i + 1 < n; ++i)
        laplacians[i] = scale(add(sub(p[i - 1], p[i]), sub(p[i + 1], p[i])), 0.5);
      laplacians[n - 1] = laplacians[0];
      for (std::size_t i = 0; i < n; ++i)
        p[i] = add(p[i], scale(laplacians[i], factors[pass]));
    }
  }
}

} // namespace dxa_stats
#undef DXA_CURVE

#ifdef __CUDACC__
#define DXA_STATS_FN __host__ __device__ inline
#else
#define DXA_STATS_FN inline
#endif

namespace dxa_stats
{

DXA_STATS_FN Vector absolute(Vector v) { return {fabs(v.x), fabs(v.y), fabs(v.z)}; }

DXA_STATS_FN void sort_pair(double& a, double& b)
{
  if (a > b) {
    const double old = a;
    a = b;
    b = old;
  }
}

DXA_STATS_FN Vector ordered(Vector v)
{
  sort_pair(v.x, v.y);
  sort_pair(v.y, v.z);
  sort_pair(v.x, v.y);
  return v;
}

DXA_STATS_FN bool near(Vector a, Vector b, double tolerance)
{
  return fabs(a.x - b.x) <= tolerance && fabs(a.y - b.y) <= tolerance &&
         fabs(a.z - b.z) <= tolerance;
}

DXA_STATS_FN bool member(Prototype prototype, Vector v, double tolerance, double half_sqrt3)
{
  const Vector b = prototype.burgers;
  v = absolute(v);
  if (prototype.lattice == 2 || prototype.lattice == 5) {
    const Vector rotated = {0.5 * b.x + half_sqrt3 * b.y, 0.5 * b.y - half_sqrt3 * b.x, b.z};
    return near(v, absolute(b), tolerance) || near(v, absolute(rotated), tolerance);
  }
  return near(ordered(v), ordered(absolute(b)), tolerance);
}

DXA_STATS_FN Measurement measure_segment(
  const Vector* points,
  Segment segment,
  const Prototype* prototypes,
  std::size_t prototype_count,
  double tolerance,
  double half_sqrt3)
{
  std::size_t family = 0;
  for (std::size_t k = 0; k < prototype_count; ++k) {
    if (
      segment.lattice == prototypes[k].lattice &&
      member(prototypes[k], segment.burgers, tolerance, half_sqrt3)) {
      family = k + 1;
      break;
    }
  }
  double length = 0;
  for (std::size_t j = segment.first + 1; j < segment.end; ++j) {
    const Vector a = points[j - 1];
    const Vector b = points[j];
    const double x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    length += sqrt(x * x + y * y + z * z);
  }
  return {family, length};
}

DXA_STATS_FN Measurement process_segment(
  const Vector* points,
  Segment segment,
  const Prototype* prototypes,
  std::size_t prototype_count,
  double tolerance,
  double half_sqrt3,
  const int* cores,
  CurveSettings settings,
  Vector* curves,
  Vector* scratch)
{
  if (segment.has_core && (settings.smoothing > 0 || settings.spacing > 0)) {
    const std::size_t first = segment.first;
    const std::size_t count = coarsen(
      points + first,
      cores + first,
      segment.end - first,
      segment.loop,
      settings.spacing,
      settings.coordinate_tolerance,
      curves + first);
    if (settings.smoothing > 0)
      smooth(
        curves + first,
        scratch + first,
        count,
        segment.loop,
        settings.smoothing,
        settings.coordinate_tolerance);
    segment.end = first + count;
    return measure_segment(curves, segment, prototypes, prototype_count, tolerance, half_sqrt3);
  }
  return measure_segment(points, segment, prototypes, prototype_count, tolerance, half_sqrt3);
}

// Reproduce the reference's left-to-right summation per family and for the total.
// Families can run concurrently; no floating-point atomics or reordered reductions.
DXA_STATS_FN Row measure_row(
  std::size_t family, std::size_t total_slot, const Measurement* measurements, std::size_t count)
{
  Row result = {0, 0.0};
  for (std::size_t j = 0; j < count; ++j) {
    if (family == total_slot || measurements[j].family == family) {
      ++result.count;
      result.length += measurements[j].length;
    }
  }
  return result;
}

} // namespace dxa_stats
#undef DXA_STATS_FN

namespace dxa_stats
{
namespace
{

__global__ void segment_kernel(
  const Vector* points,
  const Segment* segments,
  std::size_t count,
  const Prototype* prototypes,
  std::size_t prototype_count,
  double tolerance,
  double half_sqrt3,
  const int* cores,
  CurveSettings settings,
  Vector* curves,
  Vector* scratch,
  Measurement* measured)
{
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x) {
    measured[i] = process_segment(
      points,
      segments[i],
      prototypes,
      prototype_count,
      tolerance,
      half_sqrt3,
      cores,
      settings,
      curves,
      scratch);
  }
}

__global__ void
family_kernel(const Measurement* measured, std::size_t count, std::size_t total_slot, Row* result)
{
  const std::size_t row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row <= total_slot)
    result[row] = measure_row(row, total_slot, measured, count);
}

} // namespace

std::vector<Row> measure(
  const std::vector<Vector>& points,
  const std::vector<Segment>& segments,
  const std::vector<Prototype>& prototypes,
  double tolerance,
  double half_sqrt3,
  const std::vector<int>& cores,
  CurveSettings settings)
{
  compact_dxa::DeviceArray<Vector> dev_points(points);
  const bool process = settings.smoothing > 0 || settings.spacing > 0;
  compact_dxa::DeviceArray<Vector> dev_curves(process ? points.size() : 0);
  compact_dxa::DeviceArray<Vector> dev_scratch(settings.smoothing > 0 ? points.size() : 0);
  compact_dxa::DeviceArray<int> dev_cores(cores);
  compact_dxa::DeviceArray<Segment> dev_segments(segments);
  compact_dxa::DeviceArray<Prototype> dev_prototypes(prototypes);
  compact_dxa::DeviceArray<Measurement> dev_measurements(segments.size());
  std::vector<Row> rows(prototypes.size() + 2);
  compact_dxa::DeviceArray<Row> dev_rows(rows.size());
  if (!segments.empty()) {
    constexpr unsigned threads = 128;
    const unsigned blocks =
      static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (segments.size() - 1) / threads));
    segment_kernel<<<blocks, threads>>>(
      dev_points.data(),
      dev_segments.data(),
      segments.size(),
      dev_prototypes.data(),
      prototypes.size(),
      tolerance,
      half_sqrt3,
      dev_cores.data(),
      settings,
      dev_curves.data(),
      dev_scratch.data(),
      dev_measurements.data());
    CHECK(gpuGetLastError());
  }
  family_kernel<<<static_cast<unsigned>((rows.size() + 31) / 32), 32>>>(
    dev_measurements.data(), segments.size(), rows.size() - 1, dev_rows.data());
  CHECK(gpuGetLastError());
  CHECK(gpuMemcpy(rows.data(), dev_rows.data(), rows.size() * sizeof(Row), gpuMemcpyDeviceToHost));
  return rows;
}

} // namespace dxa_stats

// Adapted from OVITO 5c2fa55c ElasticMapping, InterfaceMesh, HalfEdgeMesh,
// DislocationNetwork and DislocationAnalysisModifier. See NOTICES.txt.

namespace compact_dxa
{
namespace
{
namespace dm = dxa_mapping;
namespace nm = dxa_mesh;
namespace nt = native_trace;
namespace ds = dxa_stats;

int index32(std::size_t n)
{
  if (n > std::size_t(std::numeric_limits<int>::max() - 1))
    PRINT_INPUT_ERROR("DXA input exceeds 32-bit index range");
  return static_cast<int>(n);
}

int valid_index(std::int64_t value, std::size_t count)
{
  if (value < 0 || static_cast<std::uint64_t>(value) >= count)
    PRINT_INPUT_ERROR("Invalid DXA connectivity index");
  return index32(static_cast<std::size_t>(value));
}

nt::Mat matrix(const native_clusters::Mat& in)
{
  nt::Mat result;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      result.a[i][j] = in.v[i][j];
  return result;
}

nt::Vec vector(const native_clusters::Vec& v) { return {{v.v[0], v.v[1], v.v[2]}}; }

dm::Input mapping_input(const Front& f)
{
  dm::Input in;
  const auto& a = f.frame;
  const auto& g = f.graph;
  const auto n = a.xyz.size();
  if (
    a.width < 1 || a.width > 16 || g.neighbors.size() != n * a.width || g.labels.size() != n ||
    g.perms.size() != n || a.types.size() != n || g.clusters.empty())
    PRINT_INPUT_ERROR("Inconsistent DXA crystal neighborhood dimensions");
  in.cell.h = matrix(a.cell.h);
  in.cell.inv = matrix(a.cell.inv);
  std::copy_n(a.cell.pbc, 3, in.cell.periodic);
  in.atoms.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    auto& atom = in.atoms[i];
    atom.cluster = valid_index(g.labels[i], g.clusters.size());
    const int* row = g.neighbors.data() + i * a.width;
    atom.degree = int(std::find(row, row + a.width, -1) - row);
    std::copy_n(row, atom.degree, atom.neighbors);
    if (atom.cluster) {
      const auto& lattice = a.lattices.at(a.types[i]);
      const auto& permutation = a.sym.at(lattice.sym_start + g.perms[i]);
      if (atom.degree != lattice.count)
        PRINT_INPUT_ERROR("Invalid DXA crystal coordination");
      for (int j = 0; j < atom.degree; ++j)
        atom.ideal[j] = vector(a.vectors.at(lattice.vector_start + permutation.perm[j]));
    }
  }
  in.first.assign(g.clusters.size(), -1);
  // ClusterGraph::insertTransition prepends links of equal distance. Graph
  // discovery order is also the order in which the reference inserts pairs.
  for (const auto& pair : g.transitions) {
    index32(in.links.size() + 2);
    const int first = static_cast<int>(in.links.size());
    for (int direction = 0; direction < 2; ++direction) {
      const int from = pair.ends[direction], to = pair.ends[1 - direction];
      in.links.push_back(
        {from,
         to,
         in.first.at(from),
         first + 1 - direction,
         matrix(direction ? pair.reverse : pair.matrix)});
      in.first[from] = first + direction;
    }
  }

  if (
    f.points.size() != 3 * f.particle.size() || f.vertices.size() % 4 ||
    f.adjacent.size() != f.vertices.size() || f.local_index.size() != f.finite_cells ||
    f.radius2.size() != f.finite_cells || f.finite_cells > f.vertices.size() / 4)
    PRINT_INPUT_ERROR("Inconsistent DXA tessellation dimensions");
  index32(f.particle.size());
  // The mesh and the mapping traverse tetrahedra in exactly this ordinal order.
  if (f.vertices.size() / 4 > std::size_t(std::numeric_limits<int>::max() / 4))
    PRINT_INPUT_ERROR("Too many DXA tetrahedra");
  in.points.reserve(f.particle.size());
  for (std::size_t i = 0; i < f.particle.size(); ++i) {
    if (f.particle[i] >= n)
      PRINT_INPUT_ERROR("Invalid DXA periodic atom image");
    in.points.push_back(
      {{{f.points[3 * i], f.points[3 * i + 1], f.points[3 * i + 2]}}, index32(f.particle[i])});
  }
  in.cells.resize(f.vertices.size() / 4, dm::Tet{{-1, -1, -1, -1}, 0});
  for (std::size_t i = 0; i < f.finite_cells; ++i) {
    auto& cell = in.cells[i];
    cell.primary = f.local_index[i] >= 0;
    for (int j = 0; j < 4; ++j)
      cell.point[j] = valid_index(f.vertices[4 * i + j], in.points.size());
  }
  return in;
}

nm::Output surface(const Front& f, const dm::Input& in, const dm::Result& mapping)
{
  nm::Input mesh{};
  mesh.config.alpha = 5.0 * f.max_neighbor;
  mesh.config.precision = 1e-12;
  mesh.particles = index32(f.frame.xyz.size());
  for (int i = 0; i < 3; ++i) {
    mesh.config.pbc[i] = in.cell.periodic[i];
    std::copy_n(in.cell.inv.a[i], 3, mesh.config.inverse[i]);
  }
  mesh.cells.resize(in.cells.size());
  mesh.vertices.reserve(in.points.size());
  for (const auto& p : in.points)
    mesh.vertices.push_back({p.atom, {{p.x.a[0], p.x.a[1], p.x.a[2]}}});
  for (std::size_t i = 0; i < mesh.cells.size(); ++i) {
    auto& cell = mesh.cells[i];
    cell.finite = i < f.finite_cells;
    cell.ghost = !in.cells[i].primary;
    if (cell.finite) {
      cell.radius_squared = f.radius2[i];
      cell.compatible = mapping.compatible.at(i);
      for (int j = 0; j < 4; ++j) {
        cell.v[j] = in.cells[i].point[j];
        cell.adj[j] = valid_index(f.adjacent[4 * i + j], mesh.cells.size());
      }
    }
  }
  return nm::construct(mesh);
}

// Keep the per-atom linked lists produced by the mapping kernel. Each physical
// bond stores an independently calculated vector for each orientation.
struct Bonds {
  const std::vector<dm::Edge>& edges;
  std::vector<int> outgoing, incoming, transition;
  int lookup(int a, int b) const
  {
    for (int k = outgoing[a]; k >= 0; k = edges[k].nextOut)
      if (edges[k].b == b)
        return k;
    for (int k = incoming[a]; k >= 0; k = edges[k].nextIn)
      if (edges[k].a == b)
        return k;
    PRINT_INPUT_ERROR("DXA interface face has no mapped bond");
  }
};

Bonds cluster_transitions(
  const Front& f, const dm::Input& input, const dm::Result& map, nt::HostInput& trace)
{
  for (std::size_t i = 0; i < f.graph.clusters.size(); ++i)
    trace.clusters.push_back({index32(i), i ? f.graph.clusters[i].type : 0, input.first[i]});
  for (const auto& t : input.links)
    trace.transitions.push_back({t.transform, t.from, t.to, t.reverse, t.next, 1});
  std::map<std::pair<int, int>, int> pair_ids;
  std::vector<dm::Requested> pairs;
  for (const auto& e : map.edges) {
    if (
      e.path2 >= 0 &&
      pair_ids.emplace(std::make_pair(e.path1, e.path2), index32(pairs.size())).second)
      pairs.push_back({e.path1, e.path2});
  }
  const auto transforms = dm::resolvePairs(input, pairs);
  const auto pairs_start = trace.transitions.size();
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    index32(trace.transitions.size() + 2);
    int t = static_cast<int>(trace.transitions.size());
    int from = input.links[pairs[i].first].from;
    int to = input.links[pairs[i].second].to;
    trace.transitions.push_back({transforms[i].forward, from, to, t + 1, -1, 2});
    trace.transitions.push_back({transforms[i].reverse, to, from, t, -1, 2});
  }
  std::vector<int> self(trace.clusters.size(), -1);
  const nt::Mat identity = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  Bonds bonds{
    map.edges,
    std::vector<int>(map.clusters.size(), -1),
    std::vector<int>(map.clusters.size(), -1),
    {}};
  bonds.transition.reserve(map.edges.size());
  for (std::size_t i = 0; i < map.edges.size(); ++i) {
    const auto& e = map.edges[i];
    bonds.outgoing[e.a] = bonds.incoming[e.b] = index32(i);
    int id = e.path1;
    if (id == -1) {
      const int cluster = map.clusters[e.a];
      int& cached = self.at(cluster);
      if (cached < 0) {
        cached = index32(trace.transitions.size());
        auto& head = trace.clusters[cluster].first;
        trace.transitions.push_back({identity, cluster, cluster, cached, head, 0});
        head = cached;
      }
      id = cached;
    } else if (e.path2 >= 0) {
      id = index32(pairs_start + 2 * std::size_t(pair_ids.at({e.path1, e.path2})) + e.reversed);
    }
    bonds.transition.push_back(id);
  }
  return bonds;
}

void populate_surface(
  const Front& f, const nm::Output& mesh, const Bonds& bonds, nt::HostInput& trace)
{
  trace.faces = index32(mesh.faces.size());
  index32(mesh.opposites.size());
  for (int atom : mesh.vertex_atoms)
    trace.vertices.push_back({vector(f.frame.xyz.at(atom)), -1});
  trace.edges.reserve(mesh.opposites.size());
  for (int face = 0; face < trace.faces; ++face) {
    const auto& tri = mesh.faces[face];
    for (int j = 0; j < 3; ++j) {
      int k = (j + 1) % 3, id = 3 * face + j;
      int bond = bonds.lookup(tri.atoms[j], tri.atoms[k]);
      const auto& e = bonds.edges[bond];
      bool forward = e.a == tri.atoms[j];
      int t = bonds.transition[bond];
      if (t < 0)
        PRINT_INPUT_ERROR("DXA boundary bond has no crystal transition");
      const auto& p = tri.physical[j];
      auto& head = trace.vertices[tri.verts[j]].edge;
      trace.edges.push_back(
        {{{p.a[0], p.a[1], p.a[2]}},
         forward ? e.ideal : e.backIdeal,
         forward ? t : trace.transitions[t].reverse,
         tri.verts[k],
         face,
         mesh.opposites[id],
         head,
         3 * face + k,
         3 * face + (j + 2) % 3});
      head = id;
    }
  }
  // Manifold separation moves outgoing halfedges in recorded traversal order.
  // Preserve the original linked list head when a predecessor is removed.
  for (const auto& transfer : mesh.transfers) {
    auto& edge = trace.edges.at(transfer.edge);
    auto& opposite = trace.edges.at(edge.opposite);
    if (opposite.target != transfer.original)
      PRINT_INPUT_ERROR("Invalid DXA manifold transfer");
    opposite.target = transfer.duplicate;
    int* predecessor = &trace.vertices.at(transfer.original).edge;
    while (*predecessor != transfer.edge) {
      if (*predecessor < 0)
        PRINT_INPUT_ERROR("Missing DXA manifold vertex edge");
      predecessor = &trace.edges.at(*predecessor).nextVertex;
    }
    *predecessor = edge.nextVertex;
    auto& head = trace.vertices.at(transfer.duplicate).edge;
    edge.nextVertex = head;
    head = transfer.edge;
  }
}

struct Prototype {
  int lattice, id;
  const char* name;
  ds::Vector b;
};
using std::sqrt;
const Prototype catalog[] = {
  {1, 1, "1/2<110> (Perfect)", {1.0f / 2.0f, 1.0f / 2.0f, 0.0f}},
  {1, 2, "1/6<112> (Shockley)", {1.0f / 6.0f, 1.0f / 6.0f, 2.0f / 6.0f}},
  {1, 3, "1/6<110> (Stair-rod)", {1.0f / 6.0f, 1.0f / 6.0f, 0.0f / 6.0f}},
  {1, 4, "1/3<100> (Hirth)", {1.0f / 3.0f, 0.0f, 0.0f}},
  {1, 5, "1/3<111> (Frank)", {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f}},
  {3, 11, "1/2<111>", {1.0f / 2.0f, 1.0f / 2.0f, 1.0f / 2.0f}},
  {3, 12, "<100>", {1.0f, 0.0f, 0.0f}},
  {3, 13, "<110>", {1.0f, 1.0f, 0.0f}},
  {2, 21, "1/3<1-210>", {sqrt(0.5f), 0.0f, 0.0f}},
  {2, 22, "<0001>", {0.0f, 0.0f, sqrt(4.0f / 3.0f)}},
  {2, 23, "<1-100>", {0.0f, sqrt(3.0f / 2.0f), 0.0f}},
  {2, 24, "1/3<1-100>", {0.0f, sqrt(3.0f / 2.0f) / 3.0f, 0.0f}},
  {2, 25, "1/3<1-213>", {sqrt(0.5f), 0.0f, sqrt(4.0f / 3.0f)}},
  {4, 31, "1/2<110>", {1.0f / 2.0f, 1.0f / 2.0f, 0.0f}},
  {4, 32, "1/6<112>", {1.0f / 6.0f, 1.0f / 6.0f, 2.0f / 6.0f}},
  {4, 33, "1/6<110>", {1.0f / 6.0f, 1.0f / 6.0f, 0.0f}},
  {4, 34, "1/3<111>", {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f}},
  {5, 41, "1/3<1-210>", {sqrt(0.5f), 0.0f, 0.0f}},
  {5, 42, "<0001>", {0.0f, 0.0f, sqrt(4.0f / 3.0f)}},
  {5, 43, "<1-100>", {0.0f, sqrt(3.0f / 2.0f), 0.0f}},
  {5, 44, "1/3<1-100>", {0.0f, sqrt(3.0f / 2.0f) / 3.0f, 0.0f}},
};

Totals measure(const nt::Result& lines, const nt::HostInput& trace, int smoothing, double spacing)
{
  std::vector<ds::Vector> points;
  std::vector<int> cores;
  std::vector<ds::Segment> segments;
  std::vector<ds::Prototype> prototypes;
  points.reserve(lines.points.size());
  cores.reserve(lines.points.size());
  for (const auto& p : lines.points) {
    points.push_back({p.pos.a[0], p.pos.a[1], p.pos.a[2]});
    cores.push_back(p.core);
  }
  for (std::size_t i = 0; i < lines.segments.size(); ++i) {
    const auto& s = lines.segments[i];
    const int node = index32(2 * i);
    const bool closed = s.ring[0] == node + 1 && s.ring[1] == node;
    segments.push_back(
      {std::size_t(s.begin),
       std::size_t(s.begin) + s.count,
       trace.clusters.at(s.cluster).structure,
       {s.burgers.a[0], s.burgers.a[1], s.burgers.a[2]},
       closed,
       true});
  }
  for (const auto& item : catalog)
    prototypes.push_back({item.lattice, item.b});
  const auto rows = ds::measure(
    points, segments, prototypes, 1e-3, sqrt(3.f) / 2, cores, {smoothing, spacing, 1e-4});
  Totals total{
    rows.back().length, rows.back().count, {{0, "Other", rows[0].count, rows[0].length}}};
  for (std::size_t i = 0; i < prototypes.size(); ++i) {
    const auto& item = catalog[i];
    const auto& row = rows[i + 1];
    if (item.lattice == trace.lattice || row.count)
      total.families.push_back({item.id, item.name, row.count, row.length});
  }
  std::sort(total.families.begin(), total.families.end(), [](const Family& x, const Family& y) {
    return x.id < y.id;
  });
  return total;
}
} // namespace

Totals
analyze_back(const Front& f, int lattice, int trial, int stretch, int smoothing, double spacing)
{
  nt::HostInput trace{};
  trace.lattice = lattice;
  trace.trial = trial;
  trace.stretch = stretch;
  if (
    lattice < 1 || lattice > 5 || trial < 3 || stretch < 0 ||
    stretch >= std::numeric_limits<int>::max() - trial || smoothing < 0 ||
    !std::isfinite(spacing) || spacing < 0)
    PRINT_INPUT_ERROR("Invalid DXA circuit or line parameters");
  {
    const auto input = mapping_input(f);
    trace.cell = input.cell;
    const auto map = dm::compute(input);
    const auto mesh = surface(f, input, map);
    const auto bonds = cluster_transitions(f, input, map, trace);
    populate_surface(f, mesh, bonds, trace);
  }
  return measure(nt::trace(trace), trace, smoothing, spacing);
}
} // namespace compact_dxa
