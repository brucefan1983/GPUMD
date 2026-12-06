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
  Alexander Stukowski: OVITO periodic-image and tetrahedron geometry.
  Bruno Levy: Geogram tetrahedron reordering and compaction.
  OpenAI Codex: Shared CPU/CUDA geometry routines.
------------------------------------------------------------------------------*/

// SPDX-License-Identifier: MIT
// Copyright 2009-2019 Alexander Stukowski and Technische Universitaet Darmstadt.
// Periodic point generation and tetrahedron geometry from OVITO 5c2fa55c,
// DelaunayTessellation.cpp. All positions and circumsphere tests use binary64.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define DXAGEOM_HD __host__ __device__
#else
#define DXAGEOM_HD
#endif

namespace dxa_geometry
{
using std::size_t;
struct Cell {
  double h[3][3], inverse[3][4], origin[3], ghost, normal_epsilon;
  double normal[3][3], cut[3][2];
  int stencil[3], periodic[3];
};
struct Point {
  double v[3];
};

// SimulationCell::cellNormalVector and DelaunayTessellation's six clipping planes.
DXAGEOM_HD inline bool prepare_cell(Cell& c)
{
  double corner[3];
  for (int k = 0; k < 3; ++k)
    corner[k] = c.h[k][0] + c.h[k][1] + c.h[k][2] + c.origin[k];
  for (int d = 0; d < 3; ++d) {
    int a = (d + 1) % 3, b = (d + 2) % 3;
    double* n = c.normal[d];
    n[0] = c.h[1][a] * c.h[2][b] - c.h[2][a] * c.h[1][b];
    n[1] = c.h[2][a] * c.h[0][b] - c.h[0][a] * c.h[2][b];
    n[2] = c.h[0][a] * c.h[1][b] - c.h[1][a] * c.h[0][b];
    double length = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    double direction = n[0] * c.h[0][d] + n[1] * c.h[1][d] + n[2] * c.h[2][d];
    if (direction < 0)
      length = -length;
    for (int k = 0; k < 3; ++k)
      n[k] = (direction < 0 || length > c.normal_epsilon) ? n[k] / length : 0.;
    c.cut[d][0] = (n[0] * c.origin[0] + n[1] * c.origin[1] + n[2] * c.origin[2]) - c.ghost;
    c.cut[d][1] = (n[0] * corner[0] + n[1] * corner[1] + n[2] * corner[2]) + c.ghost;
    c.stencil[d] = 0;
    if (c.periodic[d]) {
      double height = n[0] * c.h[0][d] + n[1] * c.h[1][d] + n[2] * c.h[2][d];
      double images = ceil(c.ghost / height);
      if (!(images >= 0 && images < 2147483647.0))
        return false;
      c.stencil[d] = static_cast<int>(images);
    }
  }
  return true;
}

struct Mt19937 {
  uint32_t state[624];
  unsigned index;
  DXAGEOM_HD void seed(uint32_t x)
  {
    state[0] = x;
    for (unsigned i = 1; i < 624; ++i)
      state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + i;
    index = 624;
  }
  DXAGEOM_HD uint32_t next()
  {
    if (index == 624) {
      for (unsigned k = 0; k < 624; ++k) {
        uint32_t y = (state[k] & 0x80000000u) | (state[(k + 1) % 624] & 0x7fffffffu);
        state[k] = state[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
      }
      index = 0;
    }
    uint32_t y = state[index++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
  }
};

DXAGEOM_HD inline Point primary(const Cell& c, const double* p, const uint32_t* random)
{
  Point out{{p[0], p[1], p[2]}};
  for (int dim = 0; dim < 3; ++dim) {
    if (!c.periodic[dim])
      continue;
    const double* row = c.inverse[dim];
    double s = floor(row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3]);
    if (s != 0)
      for (int k = 0; k < 3; ++k)
        out.v[k] -= s * c.h[k][dim];
  }
  constexpr double eps = 2e-5;
  for (int k = 0; k < 3; ++k)
    out.v[k] += (static_cast<double>(random[k]) / 4294967296.0) * (2 * eps) - eps;
  return out;
}

DXAGEOM_HD inline Point shift(const Cell& c, int x, int y, int z)
{
  Point delta;
  for (int k = 0; k < 3; ++k)
    delta.v[k] = c.h[k][0] * x + c.h[k][1] * y + c.h[k][2] * z;
  return delta;
}
DXAGEOM_HD inline bool image(const Cell& c, Point p, Point delta, Point& out)
{
  for (int k = 0; k < 3; ++k)
    out.v[k] = p.v[k] + delta.v[k];
  for (int d = 0; d < 3; ++d) {
    const double* n = c.normal[d];
    const double v = n[0] * out.v[0] + n[1] * out.v[1] + n[2] * out.v[2];
    if (v < c.cut[d][0] || v > c.cut[d][1])
      return false;
  }
  return true;
}

DXAGEOM_HD inline double det(
  double a00,
  double a01,
  double a02,
  double a10,
  double a11,
  double a12,
  double a20,
  double a21,
  double a22)
{
  const double m02 = a00 * a21 - a20 * a01, m01 = a00 * a11 - a10 * a01,
               m12 = a10 * a21 - a20 * a11;
  return m01 * a22 - m02 * a12 + m12 * a02;
}
DXAGEOM_HD inline double
radius_squared(const double* p, const double* q, const double* r, const double* s)
{
  double x = q[0] - p[0], y = q[1] - p[1], z = q[2] - p[2], q2 = x * x + y * y + z * z;
  double a = r[0] - p[0], b = r[1] - p[1], c = r[2] - p[2], r2 = a * a + b * b + c * c;
  double u = s[0] - p[0], v = s[1] - p[1], w = s[2] - p[2], s2 = u * u + v * v + w * w;
  double nx = det(y, z, q2, b, c, r2, v, w, s2), ny = det(x, z, q2, a, c, r2, u, w, s2);
  double nz = det(x, y, q2, a, b, r2, u, v, s2), den = det(x, y, z, a, b, c, u, v, w);
  return (nx * nx + ny * ny + nz * nz) / (4 * den * den);
}
DXAGEOM_HD inline bool local_cell(const int64_t* verts, const size_t* ids, size_t nprimary)
{
  int64_t head = verts[0];
  for (int k = 1; k < 4; ++k)
    if (ids[verts[k]] < ids[head])
      head = verts[k];
  return static_cast<size_t>(head) < nprimary;
}

// Input particles and returned point/ID arrays are in the legacy order.
// When selected is null the identity mapping is used and all n atoms are input.
void make_points(
  const Cell&,
  const double* xyz,
  size_t n,
  const int* selected,
  std::vector<double>& points,
  std::vector<size_t>& ids,
  size_t& nprimary);
void measure_cells(
  const std::vector<double>& points,
  const std::vector<size_t>& ids,
  size_t nprimary,
  const int64_t* vertices,
  size_t nfinite,
  std::vector<int64_t>& local,
  std::vector<double>& radius2,
  size_t& nlocal);
} // namespace dxa_geometry
#undef DXAGEOM_HD

// SPDX-License-Identifier: BSD-3-Clause
// Geogram Delaunay3d::stellate_cavity and set_vertices compaction, from
// the bundled Geogram sources. See NOTICES.txt for original notices.

#ifdef __CUDACC__
#define BDEL_HD __host__ __device__
#else
#define BDEL_HD
#endif
namespace dxa_geometry
{
constexpr int max_boundary = 128; // Original Geogram Cavity::MAX_F.
struct MeshCounts {
  std::size_t cells, finite;
};
BDEL_HD inline bool is_finite(const int64_t* v)
{
  return v[0] >= 0 && v[1] >= 0 && v[2] >= 0 && v[3] >= 0;
}
// Replicate Geogram's increasing free-slot removal and two-ended
// finite/infinite partition exactly. Equal geometric tets retain historical IDs.
BDEL_HD inline MeshCounts build_cell_maps(
  const int64_t* v,
  const uint64_t* next,
  std::size_t count,
  uint64_t* new_to_old,
  uint64_t* old_to_new)
{
  std::size_t used = 0;
  for (std::size_t i = 0; i < count; ++i)
    if ((next[i] & (uint64_t(1) << 31)) != 0)
      new_to_old[used++] = i;
  std::size_t left = 0, right = used;
  while (left < right) {
    while (left < right && is_finite(v + 4 * new_to_old[left]))
      ++left;
    while (left < right && !is_finite(v + 4 * new_to_old[right - 1]))
      --right;
    if (left < right) {
      --right;
      uint64_t tmp = new_to_old[left];
      new_to_old[left++] = new_to_old[right];
      new_to_old[right] = tmp;
    }
  }
  for (std::size_t i = 0; i < used; ++i)
    old_to_new[new_to_old[i]] = i;
  return {used, left};
}
BDEL_HD inline void compact_one(
  std::size_t i,
  const int64_t* v,
  const int64_t* a,
  const uint64_t* new_to_old,
  const uint64_t* old_to_new,
  int64_t* new_v,
  int64_t* new_a)
{
  const std::size_t j = 4 * new_to_old[i];
  for (int k = 0; k < 4; ++k) {
    new_v[4 * i + k] = v[j + k];
    new_a[4 * i + k] = static_cast<int64_t>(old_to_new[a[j + k]]);
  }
}
MeshCounts build_topology(
  const double* xyz,
  std::size_t count,
  std::vector<int64_t>& vertices,
  std::vector<int64_t>& adjacent);
} // namespace dxa_geometry
#undef BDEL_HD
