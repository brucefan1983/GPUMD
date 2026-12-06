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

// SPDX-License-Identifier: MIT
// Copyright 2009-2019 Alexander Stukowski and Technische Universitaet Darmstadt.
// Derived from OVITO 5c2fa55c StructureAnalysis; see NOTICES.txt.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace native_clusters
{
struct Vec {
  double v[3];
};
struct Mat {
  double v[3][3];
};
struct Lattice {
  int count, vector_start, sym_start, nsym, product_start, common[16][2];
};
struct Symmetry {
  Mat transform;
  int perm[16];
};
struct Cell {
  Mat h, inv;
  int pbc[3];
};
struct Cluster {
  int type, count, symmetry, head;
  Mat orientation;
};
struct Transition {
  int ends[2], next[2], area;
  Mat matrix, reverse;
};
struct Sizes {
  int clusters, transitions, status;
};
struct Input {
  int n, width, crystal, npreferred;
  Cell cell;
  const Vec *xyz, *vectors;
  const int *types, *inverse_products;
  const Lattice* lattices;
  const Symmetry* sym;
  const Mat* preferred;
};
struct Frame {
  int width, crystal;
  Cell cell;
  std::vector<Vec> xyz, vectors;
  std::vector<int> types, inverse_products, neighbors;
  std::vector<Lattice> lattices;
  std::vector<Symmetry> sym;
  std::vector<Mat> preferred;
};
struct Result {
  std::vector<int> neighbors, labels, perms;
  std::vector<Cluster> clusters; // Entry zero is the existing unclassified pseudo-cluster.
  std::vector<Transition> transitions;
};
struct Work {
  int* neighbors;
  int* labels;
  int* perms;
  int* queue;
  Cluster* clusters;
  Transition* transitions;
  int cluster_capacity, transition_capacity;
};
Result classify(const Frame& f);
} // namespace native_clusters

// SPDX-License-Identifier: LGPL-3.0-or-later

namespace compact_dxa
{
struct Front {
  native_clusters::Frame frame{};
  native_clusters::Result graph;
  std::vector<double> points;        // Perturbed primary and ghost points, interleaved x,y,z.
  std::vector<std::size_t> particle; // Map each point to its original zero-based atom index.
  std::vector<std::int64_t> vertices, adjacent; // Four entries per finite or infinite tetrahedron.
  std::vector<std::int64_t> local_index; // Finite cells only. Ghost cells have negative indices.
  std::vector<double> radius2;
  std::size_t primary_vertices{}, finite_cells{}, primary_cells{};
  double max_neighbor{};
};

// Original particle positions are SoA; h is row-major, with cell vectors in its columns.
Front build_front(
  const double* xyz, int n, const double* h, const int* pbc, int lattice, bool perfect_only);
} // namespace compact_dxa

namespace compact_dxa
{
struct Family {
  int id;
  const char* name;
  int segments;
  double length;
};
struct Totals {
  double length;
  int segments;
  std::vector<Family> families;
};
Totals analyze_back(
  const Front& front, int lattice, int trial, int stretch, int smoothing, double spacing);
} // namespace compact_dxa
