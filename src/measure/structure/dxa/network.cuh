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

// Transfer format for the OVITO interface mesh and extracted line network.
#pragma once
#include <cstddef>
#include <vector>

namespace native_trace
{
struct Vec {
  double a[3];
};
struct Mat {
  double a[3][3];
};
struct Frame {
  Mat h, inv;
  int periodic[3];
};
struct VertexIn {
  Vec pos;
  int edge;
};
struct EdgeIn {
  Vec physical, ideal;
  int transition, target, face, opposite, nextVertex, nextFace, prevFace;
};
struct ClusterIn {
  int id, structure, first;
};
struct TransitionIn {
  Mat tm;
  int c1, c2, reverse, next, distance;
};
struct SegmentOut {
  Vec burgers;
  int cluster, ring[2], begin, count;
};
struct LinePoint {
  Vec pos;
  int core;
};
struct HostInput {
  Frame cell;
  int faces, trial, stretch, lattice;
  std::vector<VertexIn> vertices;
  std::vector<EdgeIn> edges;
  std::vector<ClusterIn> clusters;
  std::vector<TransitionIn> transitions;
};
struct Result {
  std::vector<SegmentOut> segments;
  std::vector<LinePoint> points;
};
Result trace(const HostInput&);
} // namespace native_trace

namespace dxa_mapping
{
using native_trace::Mat;
using native_trace::Vec;
struct Point {
  Vec x;
  int atom;
};
struct Tet {
  int point[4];
  int primary;
};
struct Atom {
  int cluster, degree, neighbors[16];
  Vec ideal[16];
};
struct Link {
  int from, to, next, reverse;
  Mat transform;
};
struct Edge {
  int a, b, nextOut, nextIn;
  Vec ideal, backIdeal;
  int path1, path2, reversed;
};
// pair codes in Edge: -2 unavailable, -1 identity, >=0 directed link.
struct Input {
  std::vector<Point> points;
  std::vector<Tet> cells;
  std::vector<Atom> atoms;
  std::vector<int> first;
  std::vector<Link> links;
  native_trace::Frame cell;
};
struct Result {
  std::vector<int> clusters;
  std::vector<Edge> edges;
  std::vector<unsigned char> compatible;
};
struct Requested {
  int first, second;
};
struct PairMatrix {
  Mat forward, reverse;
};
std::vector<PairMatrix> resolvePairs(const Input&, const std::vector<Requested>&);
Result compute(const Input&);
} // namespace dxa_mapping

namespace dxa_mesh
{
struct Vec {
  double a[3];
};
struct Vertex {
  int particle;
  Vec position;
};
struct Cell {
  int v[4], adj[4];
  double radius_squared;
  bool finite, compatible, ghost;
};
struct Config {
  double inverse[3][3], precision, alpha;
  bool pbc[3];
};
struct Input {
  Config config;
  int particles;
  std::vector<Cell> cells;
  std::vector<Vertex> vertices;
};

struct Face {
  int cell, facet, atoms[3], verts[3];
  Vec physical[3];
};
struct Transfer {
  int edge, original, duplicate;
};
struct Output {
  std::vector<Face> faces;
  std::vector<int> opposites, vertex_atoms, cell_index;
  std::vector<unsigned char> region;
  std::vector<Transfer> transfers;
  int original_vertices;
};
Output construct(const Input& input);
} // namespace dxa_mesh
