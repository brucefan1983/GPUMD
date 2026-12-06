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
  Bruno Levy: Geogram Delaunay triangulation and point ordering.
  Microsoft STL contributors: Partition routines used by the reference ordering.
  Alexander Stukowski: OVITO periodic-cell tessellation.
  OpenAI Codex: CUDA adaptation and integration of periodic topology construction.
------------------------------------------------------------------------------*/

// SPDX-License-Identifier: BSD-3-Clause
// Original Geogram in_sphere_3d_SOS sign and address tie-break convention.
// The exact determinants use Shewchuk's adaptive routines in predicates.cuh.
#include "device.cuh"
#include "geometry.cuh"
#include "predicates.cuh"
#include <algorithm>
#include <cstdint>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cuda_runtime.h>
#include <iterator>
#include <limits>
#include <string>
#include <utility>

#ifdef __CUDACC__
#define PRED_FN __device__ __host__ inline
#else
#define PRED_FN inline
#endif
namespace dxa_bdel
{
PRED_FN int sign(double x) { return (x > 0) - (x < 0); }
PRED_FN int
orient(const double* a, const double* b, const double* c, const double* d, double* workspace)
{
  return -sign(dxa_predicates::orient3d(a, b, c, d, workspace));
}
PRED_FN int orient_quick(const double* a, const double* b, const double* c, const double* d)
{
  const double x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2];
  const double s = c[0] - a[0], t = c[1] - a[1], u = c[2] - a[2];
  const double m = d[0] - a[0], n = d[1] - a[1], o = d[2] - a[2];
  return sign(x * (t * o - u * n) - s * (y * o - z * n) + m * (y * u - z * t));
}
PRED_FN bool identical(const double* a, const double* b)
{
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}
PRED_FN bool colinear(const double* a, const double* b, const double* c)
{
  for (int k = 0; k < 3; ++k) {
    int j = (k + 1) % 3;
    double u[2] = {a[k], a[j]}, v[2] = {b[k], b[j]}, w[2] = {c[k], c[j]};
    if (dxa_predicates::orient2d(u, v, w) != 0)
      return false;
  }
  return true;
}
PRED_FN int sphere(
  const double* a,
  const double* b,
  const double* c,
  const double* d,
  const double* e,
  double* workspace)
{
  // Geogram calls this routine for tetrahedra with positive orientation.
  int s = -sign(dxa_predicates::insphere(a, b, c, d, e, workspace));
  if (s)
    return s;
  // Geogram's SOS_ADDRESS orders points by original contiguous coordinate address.
  const double* points[5] = {a, b, c, d, e};
  int order[5] = {0, 1, 2, 3, 4};
  for (int i = 1; i < 5; ++i) {
    int k = i, v = order[i];
    while (k && points[v] < points[order[k - 1]]) {
      order[k] = order[k - 1];
      --k;
    }
    order[k] = v;
  }
  for (int i = 0; i < 5; ++i) {
    switch (order[i]) {
      case 0:
        s = orient(b, c, d, e, workspace);
        break;
      case 1:
        s = -orient(a, c, d, e, workspace);
        break;
      case 2:
        s = orient(a, b, d, e, workspace);
        break;
      case 3:
        s = -orient(a, b, c, e, workspace);
        break;
      default:
        return 1;
    }
    if (s)
      return s;
  }
  return 1;
}
} // namespace dxa_bdel
#undef PRED_FN

// SPDX-License-Identifier: BSD-3-Clause

namespace dxa_bdel
{
#ifdef __CUDACC__
#define BDEL_FN __host__ __device__ inline
#else
#define BDEL_FN inline
#endif
using index_t = uint64_t;
using signed_index_t = int64_t;
using Sign = int;
constexpr int NEGATIVE = -1, ZERO = 0, POSITIVE = 1;

struct IndexStack {
  index_t* storage = nullptr;
  index_t count = 0;
  BDEL_FN void push(index_t v) { storage[count++] = v; }
  BDEL_FN index_t top() const { return storage[count - 1]; }
  BDEL_FN void pop() { --count; }
  BDEL_FN bool empty() const { return count == 0; }
};
struct WalkFrame {
  index_t t, created;
  uint8_t boundary, previous, next, opposite;
};
struct WalkStack {
  WalkFrame* storage = nullptr;
  index_t count = 0;
  BDEL_FN void push(index_t t, index_t boundary, index_t previous)
  {
    auto& f = storage[count++];
    f.t = t;
    f.boundary = uint8_t(boundary);
    f.previous = uint8_t(previous);
  }
  BDEL_FN void save_locals(index_t t, index_t next, index_t opposite)
  {
    auto& f = storage[count - 1];
    f.created = t;
    f.next = uint8_t(next);
    f.opposite = uint8_t(opposite);
  }
  BDEL_FN void get_parameters(index_t& t, index_t& b, index_t& p) const
  {
    auto& f = storage[count - 1];
    t = f.t;
    b = f.boundary;
    p = f.previous;
  }
  BDEL_FN void get_locals(index_t& t, index_t& n, index_t& o) const
  {
    auto& f = storage[count - 1];
    t = f.created;
    n = f.next;
    o = f.opposite;
  }
  BDEL_FN void pop() { --count; }
  BDEL_FN bool empty() const { return count == 0; }
};
struct Cavity {
  struct Facet {
    index_t old, face;
    int64_t v[3];
  };
  Facet f[dxa_geometry::max_boundary];
  index_t count = 0;
  uint8_t lookup[1024];
  BDEL_FN void clear()
  {
    count = 0;
    for (int i = 0; i < 1024; ++i)
      lookup[i] = 255;
  }
  BDEL_FN static unsigned hash(int64_t a, int64_t b)
  {
    return static_cast<unsigned>((uint64_t(a + 1) ^ (419 * uint64_t(b + 1))) & 1023);
  }
  BDEL_FN void record(int64_t a, int64_t b)
  {
    unsigned h = hash(a, b);
    while (lookup[h] != 255)
      h = (h + 1) & 1023;
    lookup[h] = static_cast<uint8_t>(count);
  }
  BDEL_FN index_t neighbor(int64_t a, int64_t b) const
  {
    unsigned h = hash(a, b);
    while (lookup[h] != 255) {
      auto j = lookup[h];
      const auto* v = f[j].v;
      if ((v[0] == a && v[1] == b) || (v[1] == a && v[2] == b) || (v[2] == a && v[0] == b))
        return j;
      h = (h + 1) & 1023;
    }
    return ~index_t(0);
  }
  BDEL_FN void new_facet(index_t t, index_t face, int64_t a, int64_t b, int64_t c)
  {
    if (count < dxa_geometry::max_boundary) {
      f[count] = {t, face, {a, b, c}};
      record(a, b);
      record(b, c);
      record(c, a);
    }
    ++count;
  }
  BDEL_FN bool OK() const { return count <= dxa_geometry::max_boundary; }
};
} // namespace dxa_bdel

/*
 *  Copyright (c) 2012-2014, Bruno Levy
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  * Redistributions of source code must retain the above copyright notice,
 *  this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright notice,
 *  this list of conditions and the following disclaimer in the documentation
 *  and/or other materials provided with the distribution.
 *  * Neither the name of the ALICE Project-Team nor the names of its
 *  contributors may be used to endorse or promote products derived from this
 *  software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 *  If you modify this software, you should include a notice giving the
 *  name of the person performing the modification, the date of modification,
 *  and the reason for such modification.
 *
 *  Contact: Bruno Levy
 *
 *     Bruno.Levy@inria.fr
 *     http://www.loria.fr/~levy
 *
 *     ALICE Project
 *     LORIA, INRIA Lorraine,
 *     Campus Scientifique, BP 239
 *     54506 VANDOEUVRE LES NANCY CEDEX
 *     FRANCE
 *
 */
// Modified by Codex 2026-12-05. Device-callable unweighted 3D incremental
// construction, fixed-capacity work arrays, explicit resumable insertion cursor.
// The cavity discovery order and integer adjacency layout are the original BDEL's.

namespace dxa_bdel
{
struct Builder {
  const double* positions;
  double* exact_workspace;
  const index_t* order;
  index_t n, capacity;
  signed_index_t* cell_to_v_store_;
  signed_index_t* cell_to_cell_store_;
  index_t* cell_next_;
  IndexStack S_;
  WalkStack S2_;
  Cavity cavity_;
  index_t used = 0, free_slots = 0, conflicts = 0, cur_stamp_ = 0;
  static constexpr index_t NO_TETRAHEDRON = ~index_t(0), NOT_IN_LIST = ~index_t(0);
  static constexpr index_t NOT_IN_LIST_BIT = index_t(1) << 31, END_OF_LIST = ~NOT_IN_LIST_BIT;
  static constexpr signed_index_t VERTEX_AT_INFINITY = -1;
  index_t first_free_ = END_OF_LIST, hint = NO_TETRAHEDRON, seed[4]{}, cursor = 0;
  // error 1 requests more cell storage; error 2 denotes an invalid boundary.
  int error = 0;
  uint32_t random_state = 1;
  index_t oversize_cavities = 0;
  BDEL_FN uint32_t random_int32()
  {
    random_state = 214013u * random_state + 2531011u;
    return (random_state >> 16) & 32767;
  }
  BDEL_FN index_t max_t() const { return used; }
  BDEL_FN index_t nb_vertices() const { return n; }
  BDEL_FN const double* vertex_ptr(index_t v) const { return positions + 3 * v; }
  BDEL_FN static index_t halfedge(int a, int b)
  {
    const unsigned char table[4][4] = {{4, 2, 3, 1}, {3, 4, 0, 2}, {1, 3, 4, 0}, {2, 0, 1, 4}};
    return table[a][b];
  }
  BDEL_FN static index_t tet_facet_vertex(index_t f, index_t k)
  {
    const unsigned char table[4][3] = {{1, 2, 3}, {0, 3, 2}, {3, 0, 1}, {1, 0, 2}};
    return table[f][k];
  }
  BDEL_FN index_t new_tetrahedron()
  {
    index_t t;
    if (first_free_ == END_OF_LIST) {
      t = used++;
    } else {
      t = first_free_;
      first_free_ = cell_next_[t];
      --free_slots;
    }
    cell_next_[t] = NOT_IN_LIST;
    for (int k = 0; k < 4; ++k)
      cell_to_cell_store_[4 * t + k] = -1;
    return t;
  }
  BDEL_FN index_t new_tetrahedron(int64_t a, int64_t b, int64_t c, int64_t d)
  {
    const index_t t = new_tetrahedron();
    int64_t* v = cell_to_v_store_ + 4 * t;
    v[0] = a;
    v[1] = b;
    v[2] = c;
    v[3] = d;
    return t;
  }
  BDEL_FN int
  robust_orient(const double* a, const double* b, const double* c, const double* d) const
  {
    return ::dxa_bdel::orient(a, b, c, d, exact_workspace);
  }
  BDEL_FN bool tet_is_conflict(index_t t, const double* point)
  {
    const double* v[4];
    for (int k = 0; k < 4; ++k) {
      const int64_t i = tet_vertex(t, k);
      v[k] = i < 0 ? nullptr : vertex_ptr(i);
    }
    for (int k = 0; k < 4; ++k)
      if (!v[k]) {
        v[k] = point;
        const int s = robust_orient(v[0], v[1], v[2], v[3]);
        if (s)
          return s > 0;
        const index_t nb = tet_adjacent(t, k);
        if (tet_is_in_list(nb))
          return true;
        if (tet_is_marked(nb))
          return false;
        for (int j = 0; j < 4; ++j)
          v[j] = vertex_ptr(tet_vertex(nb, j));
        break;
      }
    return sphere(v[0], v[1], v[2], v[3], point, exact_workspace) > 0;
  }
  BDEL_FN index_t stellate_cavity(index_t apex)
  {
    const int count = int(cavity_.count);
    for (int i = 0; i < count; ++i) {
      auto& f = cavity_.f[i];
      index_t outside = tet_adjacent(f.old, f.face);
      index_t slot = find_tet_adjacent(outside, f.old);
      index_t t = new_tetrahedron(int64_t(apex), f.v[0], f.v[1], f.v[2]);
      set_tet_adjacent(t, 0, outside);
      set_tet_adjacent(outside, slot, t);
      f.old = t;
    }
    for (int i = 0; i < count; ++i) {
      const auto& f = cavity_.f[i];
      for (int k = 0; k < 3; ++k) {
        auto j = cavity_.neighbor(f.v[(k + 2) % 3], f.v[(k + 1) % 3]);
        if (j == NO_TETRAHEDRON) {
          error = 2;
          return NO_TETRAHEDRON;
        }
        set_tet_adjacent(f.old, k + 1, cavity_.f[j].old);
      }
    }
    return cavity_.f[count - 1].old;
  }
  BDEL_FN bool tet_is_in_list(index_t t) const { return (cell_next_[t] & NOT_IN_LIST_BIT) == 0; }
  BDEL_FN void add_tet_to_list(index_t t, index_t& first, index_t& last)
  {
    ++conflicts;
    if (last == END_OF_LIST) {
      first = last = t;
      cell_next_[t] = END_OF_LIST;
    } else {
      cell_next_[t] = first;
      first = t;
    }
  }
  BDEL_FN bool tet_is_finite(index_t t) const
  {
    return cell_to_v_store_[4 * t] >= 0 && cell_to_v_store_[4 * t + 1] >= 0 &&
           cell_to_v_store_[4 * t + 2] >= 0 && cell_to_v_store_[4 * t + 3] >= 0;
  }
  BDEL_FN bool tet_is_virtual(index_t t) const
  {
    return !tet_is_free(t) && (cell_to_v_store_[4 * t] == VERTEX_AT_INFINITY ||
                               cell_to_v_store_[4 * t + 1] == VERTEX_AT_INFINITY ||
                               cell_to_v_store_[4 * t + 2] == VERTEX_AT_INFINITY ||
                               cell_to_v_store_[4 * t + 3] == VERTEX_AT_INFINITY);
  }
  BDEL_FN bool tet_is_free(index_t t) const { return tet_is_in_list(t); }
  BDEL_FN void set_tet_mark_stamp(index_t stamp) { cur_stamp_ = (stamp | NOT_IN_LIST_BIT); }
  BDEL_FN bool tet_is_marked(index_t t) const { return cell_next_[t] == cur_stamp_; }
  BDEL_FN void mark_tet(index_t t) { cell_next_[t] = cur_stamp_; }
  BDEL_FN signed_index_t tet_vertex(index_t t, index_t lv) const
  {
    return cell_to_v_store_[4 * t + lv];
  }
  BDEL_FN index_t find_tet_vertex(index_t t, signed_index_t v) const
  {
    const signed_index_t* T = &(cell_to_v_store_[4 * t]);
    return find_4(T, v);
  }
  BDEL_FN index_t finite_tet_vertex(index_t t, index_t lv) const
  {
    return index_t(cell_to_v_store_[4 * t + lv]);
  }
  BDEL_FN void set_tet_vertex(index_t t, index_t lv, signed_index_t v)
  {
    cell_to_v_store_[4 * t + lv] = v;
  }
  BDEL_FN signed_index_t tet_adjacent(index_t t, index_t lf) const
  {
    signed_index_t result = cell_to_cell_store_[4 * t + lf];
    return result;
  }
  BDEL_FN void set_tet_adjacent(index_t t1, index_t lf1, index_t t2)
  {
    cell_to_cell_store_[4 * t1 + lf1] = signed_index_t(t2);
  }
  BDEL_FN index_t find_tet_adjacent(index_t t1, index_t t2_in) const
  {
    signed_index_t t2 = signed_index_t(t2_in);
    const signed_index_t* T = &(cell_to_cell_store_[4 * t1]);
    index_t result = find_4(T, t2);
    return result;
  }
  BDEL_FN index_t get_facet_by_halfedge(index_t t, signed_index_t v1, signed_index_t v2) const
  {
    const signed_index_t* T = &(cell_to_v_store_[4 * t]);
    index_t lv1 = find_4(T, v1);
    index_t lv2 = find_4(T, v2);
    return index_t(halfedge(lv1, lv2));
  }
  BDEL_FN void get_facets_by_halfedge(
    index_t t, signed_index_t v1, signed_index_t v2, index_t& f12, index_t& f21) const
  {
    const signed_index_t* T = &(cell_to_v_store_[4 * t]);
    signed_index_t lv1 = (T[1] == v1) | ((T[2] == v1) * 2) | ((T[3] == v1) * 3);
    signed_index_t lv2 = (T[1] == v2) | ((T[2] == v2) * 2) | ((T[3] == v2) * 3);
    f12 = index_t(halfedge(lv1, lv2));
    f21 = index_t(halfedge(lv2, lv1));
  }
  BDEL_FN static index_t find_4(const signed_index_t* T, signed_index_t v)
  {
    index_t result = index_t((T[1] == v) | ((T[2] == v) * 2) | ((T[3] == v) * 3));
    return result;
  }
  BDEL_FN bool get_neighbor_along_conflict_zone_border(
    index_t t1, index_t t1fborder, index_t t1ft2, index_t& t2, index_t& t2fborder, index_t& t2ft1)
    const
  {
    signed_index_t ev1 = tet_vertex(t1, index_t(halfedge(t1ft2, t1fborder)));
    signed_index_t ev2 = tet_vertex(t1, index_t(halfedge(t1fborder, t1ft2)));
    index_t cur_t = t1;
    index_t cur_f = t1ft2;
    index_t next_t = index_t(tet_adjacent(cur_t, cur_f));
    while (tet_is_in_list(next_t)) {
      cur_t = next_t;
      cur_f = get_facet_by_halfedge(cur_t, ev1, ev2);
      next_t = index_t(tet_adjacent(cur_t, cur_f));
    }
    index_t f12, f21;
    get_facets_by_halfedge(next_t, ev1, ev2, f12, f21);
    t2 = index_t(tet_adjacent(next_t, f21));
    signed_index_t v_neigh_opposite = tet_vertex(next_t, f12);
    t2ft1 = find_tet_vertex(t2, v_neigh_opposite);
    t2fborder = cur_f;
    return (t2 != cur_t);
  }
  BDEL_FN bool create_first_tetrahedron(index_t& iv0, index_t& iv1, index_t& iv2, index_t& iv3)
  {
    if (nb_vertices() < 4) {
      return false;
    }
    iv0 = 0;
    iv1 = 1;
    while (iv1 < nb_vertices() && identical(vertex_ptr(iv0), vertex_ptr(iv1))) {
      ++iv1;
    }
    if (iv1 == nb_vertices()) {
      return false;
    }
    iv2 = iv1 + 1;
    while (iv2 < nb_vertices() && colinear(vertex_ptr(iv0), vertex_ptr(iv1), vertex_ptr(iv2))) {
      ++iv2;
    }
    if (iv2 == nb_vertices()) {
      return false;
    }
    iv3 = iv2 + 1;
    Sign s = ZERO;
    while (iv3 < nb_vertices() &&
           (s = robust_orient(
              vertex_ptr(iv0), vertex_ptr(iv1), vertex_ptr(iv2), vertex_ptr(iv3))) == ZERO) {
      ++iv3;
    }
    if (iv3 == nb_vertices()) {
      return false;
    }
    if (s == NEGATIVE) {
      index_t tmp = iv2;
      iv2 = iv3;
      iv3 = tmp;
    }
    index_t t0 = new_tetrahedron(
      signed_index_t(iv0), signed_index_t(iv1), signed_index_t(iv2), signed_index_t(iv3));
    index_t t[4];
    for (index_t f = 0; f < 4; ++f) {
      signed_index_t v1 = tet_vertex(t0, tet_facet_vertex(f, 2));
      signed_index_t v2 = tet_vertex(t0, tet_facet_vertex(f, 1));
      signed_index_t v3 = tet_vertex(t0, tet_facet_vertex(f, 0));
      t[f] = new_tetrahedron(VERTEX_AT_INFINITY, v1, v2, v3);
    }
    for (index_t f = 0; f < 4; ++f) {
      set_tet_adjacent(t[f], 0, t0);
      set_tet_adjacent(t0, f, t[f]);
    }
    for (index_t f = 0; f < 4; ++f) {
      index_t lv1 = tet_facet_vertex(f, 2);
      index_t lv2 = tet_facet_vertex(f, 1);
      index_t lv3 = tet_facet_vertex(f, 0);
      set_tet_adjacent(t[f], 1, t[lv1]);
      set_tet_adjacent(t[f], 2, t[lv2]);
      set_tet_adjacent(t[f], 3, t[lv3]);
    }
    return true;
  }
  BDEL_FN index_t locate_inexact(const double* p, index_t hint, index_t max_iter)
  {
    while (hint == NO_TETRAHEDRON) {
      hint = index_t(random_int32()) % max_t();
      if (tet_is_free(hint)) {
        hint = NO_TETRAHEDRON;
      }
    }
    if (tet_is_virtual(hint)) {
      for (index_t lf = 0; lf < 4; ++lf) {
        if (tet_vertex(hint, lf) == VERTEX_AT_INFINITY) {
          hint = index_t(tet_adjacent(hint, lf));
          break;
        }
      }
    }
    index_t t = hint;
    index_t t_pred = NO_TETRAHEDRON;
  still_walking: {
    const double* pv[4];
    pv[0] = vertex_ptr(finite_tet_vertex(t, 0));
    pv[1] = vertex_ptr(finite_tet_vertex(t, 1));
    pv[2] = vertex_ptr(finite_tet_vertex(t, 2));
    pv[3] = vertex_ptr(finite_tet_vertex(t, 3));
    for (index_t f = 0; f < 4; ++f) {
      signed_index_t s_t_next = tet_adjacent(t, f);
      if (s_t_next == -1) {
        return NO_TETRAHEDRON;
      }
      index_t t_next = index_t(s_t_next);
      if (t_next == t_pred) {
        continue;
      }
      const double* pv_bkp = pv[f];
      pv[f] = p;
      Sign ori = ::dxa_bdel::orient_quick(pv[0], pv[1], pv[2], pv[3]);
      if (ori != NEGATIVE) {
        pv[f] = pv_bkp;
        continue;
      }
      if (tet_is_virtual(t_next)) {
        return t_next;
      }
      t_pred = t;
      t = t_next;
      if (--max_iter != 0) {
        goto still_walking;
      }
    }
  }
    return t;
  }
  BDEL_FN index_t locate(const double* p, index_t hint, bool thread_safe, Sign* orient)
  {
    hint = locate_inexact(p, hint, 2500);
    while (hint == NO_TETRAHEDRON) {
      hint = index_t(random_int32()) % max_t();
      if (tet_is_free(hint)) {
        hint = NO_TETRAHEDRON;
      }
    }
    if (tet_is_virtual(hint)) {
      for (index_t lf = 0; lf < 4; ++lf) {
        if (tet_vertex(hint, lf) == VERTEX_AT_INFINITY) {
          hint = index_t(tet_adjacent(hint, lf));
          break;
        }
      }
    }
    index_t t = hint;
    index_t t_pred = NO_TETRAHEDRON;
    Sign orient_local[4];
    if (orient == nullptr) {
      orient = orient_local;
    }
  still_walking: {
    const double* pv[4];
    pv[0] = vertex_ptr(finite_tet_vertex(t, 0));
    pv[1] = vertex_ptr(finite_tet_vertex(t, 1));
    pv[2] = vertex_ptr(finite_tet_vertex(t, 2));
    pv[3] = vertex_ptr(finite_tet_vertex(t, 3));
    index_t f0 = index_t(random_int32()) % 4;
    for (index_t df = 0; df < 4; ++df) {
      index_t f = (f0 + df) % 4;
      signed_index_t s_t_next = tet_adjacent(t, f);
      if (s_t_next == -1) {
        return NO_TETRAHEDRON;
      }
      index_t t_next = index_t(s_t_next);
      if (t_next == t_pred) {
        orient[f] = POSITIVE;
        continue;
      }
      const double* pv_bkp = pv[f];
      pv[f] = p;
      orient[f] = robust_orient(pv[0], pv[1], pv[2], pv[3]);
      if (orient[f] != NEGATIVE) {
        pv[f] = pv_bkp;
        continue;
      }
      if (tet_is_virtual(t_next)) {
        for (index_t lf = 0; lf < 4; ++lf) {
          orient[lf] = POSITIVE;
        }
        return t_next;
      }
      t_pred = t;
      t = t_next;
      goto still_walking;
    }
  }
    return t;
  }
  BDEL_FN void find_conflict_zone_iterative(
    const double* p,
    index_t t_in,
    index_t& t_bndry,
    index_t& f_bndry,
    index_t& first,
    index_t& last)
  {
    S_.push(t_in);
    while (!S_.empty()) {
      index_t t = S_.top();
      S_.pop();
      for (index_t lf = 0; lf < 4; ++lf) {
        index_t t2 = index_t(tet_adjacent(t, lf));
        if (tet_is_in_list(t2)) {
          continue;
        }
        if (tet_is_marked(t2)) {
          cavity_.new_facet(
            t,
            lf,
            tet_vertex(t, tet_facet_vertex(lf, 0)),
            tet_vertex(t, tet_facet_vertex(lf, 1)),
            tet_vertex(t, tet_facet_vertex(lf, 2)));
          continue;
        }
        if (tet_is_conflict(t2, p)) {
          add_tet_to_list(t2, first, last);
          S_.push(t2);
          continue;
        }
        t_bndry = t;
        f_bndry = lf;
        mark_tet(t2);
        cavity_.new_facet(
          t,
          lf,
          tet_vertex(t, tet_facet_vertex(lf, 0)),
          tet_vertex(t, tet_facet_vertex(lf, 1)),
          tet_vertex(t, tet_facet_vertex(lf, 2)));
      }
    }
  }
  BDEL_FN void find_conflict_zone(
    index_t v,
    index_t t,
    const Sign* orient,
    index_t& t_bndry,
    index_t& f_bndry,
    index_t& first,
    index_t& last)
  {
    cavity_.clear();
    first = last = END_OF_LIST;
    set_tet_mark_stamp(v);
    const double* p = vertex_ptr(v);
    int nb_zero =
      (orient[0] == ZERO) + (orient[1] == ZERO) + (orient[2] == ZERO) + (orient[3] == ZERO);
    if (nb_zero >= 3) {
      return;
    }
    add_tet_to_list(t, first, last);
    if (nb_zero != 0) {
      for (index_t lf = 0; lf < 4; ++lf) {
        if (orient[lf] == ZERO) {
          index_t t2 = index_t(tet_adjacent(t, lf));
          add_tet_to_list(t2, first, last);
        }
      }
      for (index_t lf = 0; lf < 4; ++lf) {
        if (orient[lf] == ZERO) {
          index_t t2 = index_t(tet_adjacent(t, lf));
          find_conflict_zone_iterative(p, t2, t_bndry, f_bndry, first, last);
        }
      }
    }
    find_conflict_zone_iterative(p, t, t_bndry, f_bndry, first, last);
  }
  BDEL_FN index_t
  stellate_conflict_zone_iterative(index_t v_in, index_t t1, index_t t1fbord, index_t t1fprev)
  {
    signed_index_t v = signed_index_t(v_in);
    S2_.push(t1, t1fbord, t1fprev);
    index_t new_t;
    index_t t1ft2;
    index_t t2;
    index_t t2fbord;
    index_t t2ft1;
  entry_point:
    S2_.get_parameters(t1, t1fbord, t1fprev);
    new_t =
      new_tetrahedron(tet_vertex(t1, 0), tet_vertex(t1, 1), tet_vertex(t1, 2), tet_vertex(t1, 3));
    set_tet_vertex(new_t, t1fbord, v);
    {
      index_t tbord = index_t(tet_adjacent(t1, t1fbord));
      set_tet_adjacent(new_t, t1fbord, tbord);
      set_tet_adjacent(tbord, find_tet_adjacent(tbord, t1), new_t);
    }
    for (t1ft2 = 0; t1ft2 < 4; ++t1ft2) {
      if (t1ft2 == t1fprev || tet_adjacent(new_t, t1ft2) != -1) {
        continue;
      }
      if (!get_neighbor_along_conflict_zone_border(t1, t1fbord, t1ft2, t2, t2fbord, t2ft1)) {
        S2_.save_locals(new_t, t1ft2, t2ft1);
        S2_.push(t2, t2fbord, t2ft1);
        goto entry_point;
      return_point:
        index_t result = new_t;
        S2_.pop();
        if (S2_.empty()) {
          return result;
        }
        S2_.get_parameters(t1, t1fbord, t1fprev);
        S2_.get_locals(new_t, t1ft2, t2ft1);
        t2 = result;
      }
      set_tet_adjacent(t2, t2ft1, new_t);
      set_tet_adjacent(new_t, t1ft2, t2);
    }
    goto return_point;
  }
  BDEL_FN index_t insert(index_t v, index_t hint)
  {
    index_t t_bndry = NO_TETRAHEDRON;
    index_t f_bndry = index_t(-1);
    index_t first_conflict = NO_TETRAHEDRON;
    index_t last_conflict = NO_TETRAHEDRON;
    const double* p = vertex_ptr(v);
    conflicts = 0;
    Sign orient[4];
    index_t t = locate(p, hint, false, orient);
    find_conflict_zone(v, t, orient, t_bndry, f_bndry, first_conflict, last_conflict);
    if (first_conflict == END_OF_LIST) {
      return NO_TETRAHEDRON;
    }
    index_t new_tet = index_t(-1);
    if (cavity_.count > capacity - used + free_slots) {
      error = 1;
      return NO_TETRAHEDRON;
    }
    if (cavity_.OK()) {
      new_tet = stellate_cavity(v);
    } else {
      ++oversize_cavities;
      new_tet = stellate_conflict_zone_iterative(v, t_bndry, f_bndry, index_t(-1));
    }
    cell_next_[last_conflict] = first_free_;
    first_free_ = first_conflict;
    free_slots += conflicts;
    return new_tet;
  }

  // Run independent fixed-length launches on one resident mesh. All scientific
  // state including random stream, free list, and hint survives each launch.
  BDEL_FN void run(index_t end)
  {
    if (error)
      return;
    if (!cursor && !used) {
      if (!create_first_tetrahedron(seed[0], seed[1], seed[2], seed[3])) {
        cursor = n;
        return;
      }
    }
    while (cursor < end && cursor < n && !error) {
      const index_t v = order[cursor++];
      if (v == seed[0] || v == seed[1] || v == seed[2] || v == seed[3])
        continue;
      const index_t updated = insert(v, hint);
      if (updated != NO_TETRAHEDRON)
        hint = updated;
    }
  }
};
} // namespace dxa_bdel

// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Adapted by Codex on 2026-12-05 from Microsoft's STL vs-2019-16.5,
// stl/inc/algorithm. The original comparison, partition and swap order is
// retained. Internal iterator wrappers were removed, names made local, and
// stable insertion of integer indices supplies the small-range base case.
// See NOTICES.txt in this directory.

#ifdef __CUDACC__
#define BRIO_FN __host__ __device__
#else
#define BRIO_FN
#endif

namespace brio_stl
{
template <class IT>
struct Cut {
  IT first, second;
};
template <class IT>
BRIO_FN void swap_values(IT a, IT b)
{
  auto t = *a;
  *a = *b;
  *b = t;
}
template <class Iterator, class Compare>
BRIO_FN void sort_three(Iterator first, Iterator mid, Iterator last, Compare less)
{ // sort median of three elements to middle
  if (less(*mid, *first)) {
    swap_values(mid, first);
  }

  if (less(*last, *mid)) { // swap middle and last, then test first again
    swap_values(last, mid);

    if (less(*mid, *first)) {
      swap_values(mid, first);
    }
  }
}

template <class Iterator, class Compare>
BRIO_FN void select_median(Iterator first, Iterator mid, Iterator last, Compare less)
{ // sort median element to middle
  using Difference = typename std::iterator_traits<Iterator>::difference_type;
  const Difference count = last - first;
  if (40 < count) { // Tukey's ninther
    const Difference step =
      (count + 1) >> 3; // +1 can't overflow because range was made inclusive in caller
    const Difference two_steps = step << 1; // note: intentionally discards low-order bit
    sort_three(first, first + step, first + two_steps, less);
    sort_three(mid - step, mid, mid + step, less);
    sort_three(last - two_steps, last - step, last, less);
    sort_three(first + step, mid, last - step, less);
  } else {
    sort_three(first, mid, last, less);
  }
}

template <class Iterator, class Compare>
BRIO_FN Cut<Iterator> partition_around_median(Iterator first, Iterator last, Compare less)
{
  // partition [first, last), using less
  Iterator mid = first + ((last - first) >> 1); // shift for codegen
  select_median(first, mid, last - 1, less);
  Iterator pivot_first = mid;
  Iterator pivot_last = pivot_first + 1;

  while (first < pivot_first && !less(*(pivot_first - 1), *pivot_first) &&
         !less(*pivot_first, *(pivot_first - 1))) {
    --pivot_first;
  }

  while (pivot_last < last && !less(*pivot_last, *pivot_first) &&
         !less(*pivot_first, *pivot_last)) {
    ++pivot_last;
  }

  Iterator greater_scan = pivot_last;
  Iterator less_scan = pivot_first;

  for (;;) { // partition
    for (; greater_scan < last; ++greater_scan) {
      if (less(*pivot_first, *greater_scan)) {
      } else if (less(*greater_scan, *pivot_first)) {
        break;
      } else if (pivot_last != greater_scan) {
        swap_values(pivot_last, greater_scan);
        ++pivot_last;
      } else {
        ++pivot_last;
      }
    }

    for (; first < less_scan; --less_scan) {
      if (less(*(less_scan - 1), *pivot_first)) {
      } else if (less(*pivot_first, *(less_scan - 1))) {
        break;
      } else if (--pivot_first != less_scan - 1) {
        swap_values(pivot_first, less_scan - 1);
      }
    }

    if (less_scan == first && greater_scan == last) {
      return Cut<Iterator>{pivot_first, pivot_last};
    }

    if (less_scan == first) { // no room at bottom, rotate pivot upward
      if (pivot_last != greater_scan) {
        swap_values(pivot_first, pivot_last);
      }

      ++pivot_last;
      swap_values(pivot_first, greater_scan);
      ++pivot_first;
      ++greater_scan;
    } else if (greater_scan == last) { // no room at top, rotate pivot downward
      if (--less_scan != --pivot_first) {
        swap_values(less_scan, pivot_first);
      }

      swap_values(pivot_first, --pivot_last);
    } else {
      swap_values(greater_scan, --less_scan);
      ++greater_scan;
    }
  }
}

template <class Iterator, class Compare>
BRIO_FN void nth_element(Iterator first, Iterator nth, Iterator last, Compare less)
{ // order Nth element, using less
  auto lo = first;
  const auto target = nth;
  auto hi = last;
  if (target == hi) {
    return; // nothing to do
  }

  while (32 < hi - lo) { // divide and conquer, ordering partition containing Nth
    auto pivot = partition_around_median(lo, hi, less);

    if (pivot.second <= target) {
      lo = pivot.second;
    } else if (pivot.first <= target) {
      return; // Nth inside fat pivot, done
    } else {
      hi = pivot.first;
    }
  }

  // Stable in-place insertion sort on the remaining at most 32 indices.
  if (lo != hi) {
    for (auto it = lo + 1; it != hi; ++it) {
      auto value = *it;
      auto hole = it;
      while (hole != lo && less(value, *(hole - 1))) {
        *hole = *(hole - 1);
        --hole;
      }
      *hole = value;
    }
  }
}
} // namespace brio_stl

// Device adaptation of Geogram's 3D BRIO/Hilbert order and the dev609
// bounded shuffle. Each octant keeps the reference MSVC partition tie order.

namespace dxa_geometry
{
struct Region {
  size_t a, b;
  int x;
  bool upX, upY, upZ;
};
struct VertexLess {
  const double* xyz;
  int axis;
  bool ascending;
  BRIO_FN bool operator()(uint64_t a, uint64_t b) const
  {
    return ascending ? xyz[3 * a + axis] < xyz[3 * b + axis]
                     : xyz[3 * a + axis] > xyz[3 * b + axis];
  }
};
BRIO_FN inline size_t
split(const double* xyz, uint64_t* order, size_t a, size_t b, int axis, bool up)
{
  size_t mid = a + (b - a) / 2;
  brio_stl::nth_element(order + a, order + mid, order + b, VertexLess{xyz, axis, up});
  return mid;
}
BRIO_FN inline void sortRegion(const double* xyz, uint64_t* order, size_t a, size_t b)
{
  Region pending[160];
  int count = 0;
  pending[count++] = {a, b, 0, false, false, false};
  while (count) {
    Region r = pending[--count];
    if (r.b - r.a <= 1)
      continue;
    int x = r.x, y = (x + 1) % 3, z = (x + 2) % 3;
    bool u = r.upX, v = r.upY, w = r.upZ;
    size_t m[9];
    m[0] = r.a;
    m[8] = r.b;
    m[4] = split(xyz, order, m[0], m[8], x, u);
    m[2] = split(xyz, order, m[0], m[4], y, v);
    m[1] = split(xyz, order, m[0], m[2], z, w);
    m[3] = split(xyz, order, m[2], m[4], z, !w);
    m[6] = split(xyz, order, m[4], m[8], y, !v);
    m[5] = split(xyz, order, m[4], m[6], z, w);
    m[7] = split(xyz, order, m[6], m[8], z, !w);
    for (int i = 7; i >= 0; --i)
      if (m[i + 1] - m[i] > 1) {
        Region t{m[i], m[i + 1], z, w, u, v};
        if (i == 1 || i == 2)
          t = {t.a, t.b, y, v, w, u};
        if (i == 3 || i == 4)
          t = {t.a, t.b, x, u, !v, !w};
        if (i == 5 || i == 6)
          t = {t.a, t.b, y, !v, w, !u};
        if (i == 7)
          t = {t.a, t.b, z, !w, !u, v};
        pending[count++] = t;
      }
  }
}
BRIO_FN inline void orderVertices(const double* xyz, size_t n, uint64_t* order)
{
  Mt19937 gen;
  gen.seed(1);
  for (size_t i = 0; i < n; ++i)
    order[i] = i;
  for (size_t i = 1; i < n; ++i) {
    uint64_t bound = i + 1, draw;
    if (bound <= 0x100000000ULL) {
      uint64_t limit = (0x100000000ULL / bound) * bound;
      do {
        draw = gen.next();
      } while (draw >= limit);
    } else {
      uint64_t limit = UINT64_MAX - ((UINT64_MAX % bound + 1) % bound);
      do {
        uint64_t high = gen.next();
        draw = (high << 32) | gen.next();
      } while (draw > limit);
    }
    auto j = draw % bound;
    uint64_t tmp = order[i];
    order[i] = order[j];
    order[j] = tmp;
  }
  // Prefix recursion partitions disjoint intervals. Processing outer
  // intervals first preserves each interval's exact reference permutation.
  while (n > 64) {
    size_t m = n / 8;
    sortRegion(xyz, order, m, n);
    n = m;
  }
  sortRegion(xyz, order, 0, n);
}
} // namespace dxa_geometry

#undef BRIO_FN

// SPDX-License-Identifier: MIT
// Copyright 2009-2019 Alexander Stukowski and Technische Universitaet Darmstadt.

namespace dxa_geometry
{
namespace
{
void check(cudaError_t err, const char* where)
{
  if (err != cudaSuccess)
    PRINT_INPUT_ERROR(
      (std::string("DXA CUDA geometry ") + where + ": " + cudaGetErrorString(err)).c_str());
}

unsigned blocks(size_t n)
{
  return static_cast<unsigned>(std::min<size_t>((n + 127) / 128, 65535));
}
__global__ void cell_planes(Cell raw, Cell* derived)
{
  if (!prepare_cell(raw))
    raw.stencil[0] = -1;
  *derived = raw;
}
__global__ void identity_ids(size_t* ids, size_t n)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    ids[i] = i;
}
__global__ void owner_indices(int64_t* offset, const int64_t* owner, size_t n, size_t* count)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    if (i == n - 1)
      *count = static_cast<size_t>(offset[i] + owner[i]);
    if (!owner[i])
      offset[i] = -1;
  }
}
__global__ void random_values(uint32_t* values, size_t n)
{
  // Keep the same MT stream across all atom components, including twist boundaries.
  Mt19937 rng;
  rng.seed(4);
  for (size_t i = 0; i < n; ++i)
    values[i] = rng.next();
}
__global__ void primaries(
  Cell cell, const double* xyz, const size_t* ids, const uint32_t* random, Point* output, size_t n)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    output[i] = primary(cell, xyz + 3 * (ids ? ids[i] : i), random + 3 * i);
}
__global__ void
images(Cell cell, const Point* src, int x, int y, int z, unsigned char* flags, Point* xyz, size_t n)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    flags[i] = image(cell, src[i], shift(cell, x, y, z), xyz[i]);
}
__global__ void compact_images(
  const int* kept, const Point* xyz, const size_t* ids, Point* output, size_t* output_ids, size_t n)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int j = kept[i];
    output[i] = xyz[j];
    output_ids[i] = ids ? ids[j] : static_cast<size_t>(j);
  }
}
__global__ void tetrahedra(
  const double* p,
  const size_t* ids,
  size_t nprimary,
  const int64_t* tetra,
  int64_t* local,
  double* radius2,
  size_t n)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int64_t* v = tetra + 4 * i;
    local[i] = local_cell(v, ids, nprimary);
    radius2[i] = radius_squared(p + 3 * v[0], p + 3 * v[1], p + 3 * v[2], p + 3 * v[3]);
  }
}
} // namespace
void make_points(
  const Cell& raw,
  const double* xyz,
  size_t n,
  const int* selected,
  std::vector<double>& points,
  std::vector<size_t>& ids,
  size_t& nprimary)
{
  points.clear();
  ids.clear();
  nprimary = 0;
  if (!n)
    return;
  if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
    PRINT_INPUT_ERROR("DXA CUDA periodic image batch exceeds CUB int item limit");
  compact_dxa::DeviceArray<Cell> derived(1);
  cell_planes<<<1, 1>>>(raw, derived.data());
  check(cudaGetLastError(), "clipping planes");
  Cell cell{};
  derived.download(&cell, 1);
  if (cell.stencil[0] < 0)
    PRINT_INPUT_ERROR("DXA invalid periodic stencil");
  compact_dxa::DeviceArray<size_t> source_ids(n);
  if (selected) {
    compact_dxa::DeviceArray<int> mask(n), count(1);
    mask.upload(selected, n);
    cub::CountingInputIterator<size_t> indices(0);
    size_t bytes = 0;
    check(
      cub::DeviceSelect::Flagged(
        nullptr, bytes, indices, mask.data(), source_ids.data(), count.data(), int(n)),
      "query primary selection");
    compact_dxa::DeviceArray<unsigned char> selection(bytes);
    check(
      cub::DeviceSelect::Flagged(
        selection.data(), bytes, indices, mask.data(), source_ids.data(), count.data(), int(n)),
      "primary selection");
    int np = 0;
    count.download(&np, 1);
    nprimary = static_cast<size_t>(np);
  } else {
    nprimary = n;
    identity_ids<<<blocks(n), 128>>>(source_ids.data(), n);
    check(cudaGetLastError(), "primary particle IDs");
  }
  if (!nprimary)
    return;
  ids.resize(nprimary);
  source_ids.download(ids.data(), nprimary);
  int np = static_cast<int>(nprimary);
  compact_dxa::DeviceArray<double> input(3 * n);
  compact_dxa::DeviceArray<Point> source(nprimary);
  {
    compact_dxa::DeviceArray<uint32_t> random(3 * nprimary);
    input.upload(xyz, 3 * n);
    random_values<<<1, 1>>>(random.data(), 3 * nprimary);
    check(cudaGetLastError(), "MT generation");
    primaries<<<blocks(nprimary), 128>>>(
      cell, input.data(), source_ids.data(), random.data(), source.data(), nprimary);
    check(cudaGetLastError(), "periodic wrapping");
    points.resize(3 * nprimary);
    static_assert(sizeof(Point) == 3 * sizeof(double), "point layout");
    check(
      cudaMemcpy(
        points.data(), source.data(), points.size() * sizeof(double), cudaMemcpyDeviceToHost),
      "primary coordinates");
  }
  if (!(cell.stencil[0] || cell.stencil[1] || cell.stencil[2]))
    return;
  compact_dxa::DeviceArray<Point> candidate(nprimary), packed(nprimary);
  compact_dxa::DeviceArray<size_t> packed_ids(nprimary);
  compact_dxa::DeviceArray<int> kept(nprimary), count(1);
  compact_dxa::DeviceArray<unsigned char> flags(nprimary);
  cub::CountingInputIterator<int> indices(0);
  size_t bytes = 0;
  check(
    cub::DeviceSelect::Flagged(
      nullptr, bytes, indices, flags.data(), kept.data(), count.data(), np),
    "query image compaction");
  compact_dxa::DeviceArray<unsigned char> scratch(bytes);
  for (int x = -cell.stencil[0]; x <= cell.stencil[0]; ++x)
    for (int y = -cell.stencil[1]; y <= cell.stencil[1]; ++y)
      for (int z = -cell.stencil[2]; z <= cell.stencil[2]; ++z) {
        if (x == 0 && y == 0 && z == 0)
          continue;
        images<<<blocks(nprimary), 128>>>(
          cell, source.data(), x, y, z, flags.data(), candidate.data(), nprimary);
        check(cudaGetLastError(), "periodic image clipping");
        check(
          cub::DeviceSelect::Flagged(
            scratch.data(), bytes, indices, flags.data(), kept.data(), count.data(), np),
          "image compaction");
        int length = 0;
        count.download(&length, 1);
        if (!length)
          continue;
        compact_images<<<blocks(length), 128>>>(
          kept.data(),
          candidate.data(),
          source_ids.data(),
          packed.data(),
          packed_ids.data(),
          length);
        check(cudaGetLastError(), "image packing");
        size_t first = ids.size();
        ids.resize(first + length);
        points.resize(3 * ids.size());
        packed_ids.download(ids.data() + first, length);
        check(
          cudaMemcpy(
            points.data() + 3 * first,
            packed.data(),
            length * sizeof(Point),
            cudaMemcpyDeviceToHost),
          "ghost coordinates");
      }
}
void measure_cells(
  const std::vector<double>& points,
  const std::vector<size_t>& ids,
  size_t nprimary,
  const int64_t* verts,
  size_t nfinite,
  std::vector<int64_t>& local,
  std::vector<double>& radius2,
  size_t& nlocal)
{
  nlocal = 0;
  local.resize(nfinite);
  radius2.resize(nfinite);
  if (!nfinite)
    return;
  compact_dxa::DeviceArray<double> p(points.size()), radius(nfinite);
  compact_dxa::DeviceArray<size_t> atom_ids(ids.size());
  compact_dxa::DeviceArray<int64_t> t(4 * nfinite);
  compact_dxa::DeviceArray<int64_t> owner(nfinite), offsets(nfinite);
  compact_dxa::DeviceArray<size_t> count(1);
  p.upload(points.data(), points.size());
  atom_ids.upload(ids.data(), ids.size());
  t.upload(verts, 4 * nfinite);
  tetrahedra<<<blocks(nfinite), 128>>>(
    p.data(), atom_ids.data(), nprimary, t.data(), owner.data(), radius.data(), nfinite);
  check(cudaGetLastError(), "tetrahedron ownership and circumsphere");
  size_t bytes = 0;
  check(
    cub::DeviceScan::ExclusiveSum(nullptr, bytes, owner.data(), offsets.data(), int(nfinite)),
    "query tetrahedron numbering");
  compact_dxa::DeviceArray<unsigned char> scratch(bytes);
  check(
    cub::DeviceScan::ExclusiveSum(
      scratch.data(), bytes, owner.data(), offsets.data(), int(nfinite)),
    "tetrahedron numbering");
  owner_indices<<<blocks(nfinite), 128>>>(offsets.data(), owner.data(), nfinite, count.data());
  check(cudaGetLastError(), "local tetrahedron indices");
  offsets.download(local.data(), nfinite);
  count.download(&nlocal, 1);
  radius.download(radius2.data(), nfinite);
}
} // namespace dxa_geometry

namespace dxa_geometry
{
namespace
{
__global__ void resident_order(const double* p, size_t n, uint64_t* order)
{
  orderVertices(p, n, order);
}
__global__ void insert_vertices(dxa_bdel::Builder* b, size_t end) { b->run(end); }
struct MeshStatus {
  MeshCounts sizes;
  int error;
};
__global__ void
topology_maps(dxa_bdel::Builder* b, uint64_t* n2o, uint64_t* o2n, MeshStatus* status)
{
  status->error = b->error;
  if (!b->error)
    status->sizes = build_cell_maps(b->cell_to_v_store_, b->cell_next_, b->used, n2o, o2n);
}
__global__ void rebuild_cell_arrays(
  const int64_t* v,
  const int64_t* a,
  const uint64_t* n2o,
  const uint64_t* o2n,
  int64_t* new_v,
  int64_t* new_a,
  size_t n)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    compact_one(i, v, a, n2o, o2n, new_v, new_a);
}
} // namespace
MeshCounts
build_topology(const double* xyz, size_t n, std::vector<int64_t>& v, std::vector<int64_t>& a)
{
  v.clear();
  a.clear();
  if (n < 4)
    return {0, 0};
  if (n >= size_t(INT32_MAX))
    PRINT_INPUT_ERROR("DXA BDEL point count exceeds index limit");
  compact_dxa::DeviceArray<double> points(3 * n);
  compact_dxa::DeviceArray<uint64_t> order(n);
  points.upload(xyz, 3 * n);
  resident_order<<<1, 1>>>(points.data(), n, order.data());
  check(cudaGetLastError(), "resident BRIO ordering");
  for (size_t cap = std::max<size_t>(32, 7 * n); cap < (uint64_t(1) << 31); cap *= 2) {
    compact_dxa::DeviceArray<int64_t> vertices(4 * cap), adjacent(4 * cap);
    compact_dxa::DeviceArray<uint64_t> next(cap), stack(cap), n2o(cap), o2n(cap);
    compact_dxa::DeviceArray<dxa_bdel::WalkFrame> walk(cap);
    compact_dxa::DeviceArray<dxa_bdel::Builder> device_builder(1);
    compact_dxa::DeviceArray<MeshStatus> device_status(1);
    compact_dxa::DeviceArray<double> exact(dxa_predicates::workspace_doubles);
    dxa_bdel::Builder b{};
    b.exact_workspace = exact.data();
    b.positions = points.data();
    b.order = order.data();
    b.n = n;
    b.capacity = cap;
    b.cell_to_v_store_ = vertices.data();
    b.cell_to_cell_store_ = adjacent.data();
    b.cell_next_ = next.data();
    b.S_.storage = stack.data();
    b.S2_.storage = walk.data();
    device_builder.upload(&b, 1);
    // The writer retains its hole list, random stream and walk hint in global memory.
    // Chunking avoids an indefinitely long desktop GPU kernel. No device-to-host
    // synchronization or scientific decisions take place between insertion chunks.
    constexpr size_t chunk = 256;
    for (size_t start = 0; start < n; start += chunk) {
      insert_vertices<<<1, 1>>>(device_builder.data(), std::min(n, start + chunk));
      check(cudaGetLastError(), "resident BDEL insertion");
    }
    topology_maps<<<1, 1>>>(device_builder.data(), n2o.data(), o2n.data(), device_status.data());
    check(cudaGetLastError(), "BDEL historical cell permutation");
    MeshStatus status{};
    device_status.download(&status, 1);
    if (status.error == 1)
      continue;
    if (status.error)
      PRINT_INPUT_ERROR("DXA invalid native BDEL cavity");
    size_t cells = status.sizes.cells;
    if (cells) {
      compact_dxa::DeviceArray<int64_t> out_v(4 * cells), out_a(4 * cells);
      rebuild_cell_arrays<<<blocks(cells), 128>>>(
        vertices.data(),
        adjacent.data(),
        n2o.data(),
        o2n.data(),
        out_v.data(),
        out_a.data(),
        cells);
      check(cudaGetLastError(), "BDEL adjacency renumbering");
      v.resize(4 * cells);
      a.resize(4 * cells);
      out_v.download(v.data(), v.size());
      out_a.download(a.data(), a.size());
    }
    return status.sizes;
  }
  PRINT_INPUT_ERROR("DXA BDEL exhausted its 31-bit tetrahedron list address space");
}
} // namespace dxa_geometry
