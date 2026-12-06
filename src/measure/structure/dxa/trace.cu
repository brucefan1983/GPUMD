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
  Alexander Stukowski: OVITO Burgers circuit search and line tracing.
  OpenAI Codex: CUDA circuit tracing and device storage.
------------------------------------------------------------------------------*/

// Single-writer storage for the order-dependent Burgers circuit sweep.
#include "device.cuh"
#include "trace_math.cuh"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits.h>
#include <new>
#include <string>

namespace native_trace
{
#ifdef __CUDACC__
#define TRACE_SLOT __device__
#else
#define TRACE_SLOT thread_local
#endif
struct Arena {
  unsigned char* data;
  size_t size, used;
  int* status;
};
static TRACE_SLOT Arena active;
struct TraceFailure {
  int status;
};
TRACE_FN inline void fail(int status)
{
#ifdef __CUDA_ARCH__
  *active.status = status;
  __threadfence_system();
  asm volatile("exit;");
#elif defined(DXA_HOST_TRACE_FAILURE)
  DXA_HOST_TRACE_FAILURE(status);
#elif !defined(__CUDACC__)
  std::abort();
#endif
}
template <class T>
TRACE_FN T* allocate(size_t n = 1)
{
  if (!n)
    return nullptr;
  const size_t start = (active.used + alignof(T) - 1) & ~(alignof(T) - 1);
  if (start > active.size || n > (active.size - start) / sizeof(T)) {
    fail(1);
    return nullptr;
  }
  T* p = reinterpret_cast<T*>(active.data + start);
  active.used = start + n * sizeof(T);
  for (size_t i = 0; i < n; ++i)
    ::new (static_cast<void*>(p + i)) T{};
  return p;
}
template <class T>
struct Reverse {
  T* after;
  TRACE_FN T& operator*() const { return after[-1]; }
  TRACE_FN Reverse& operator++()
  {
    --after;
    return *this;
  }
  TRACE_FN Reverse operator+(int n) const { return {after - n}; }
  TRACE_FN Reverse operator-(int n) const { return {after + n}; }
  TRACE_FN int operator-(Reverse other) const { return int(other.after - after); }
};
template <class T>
struct Array {
  T* data = nullptr;
  int count = 0, capacity = 0;
  TRACE_FN int size() const { return count; }
  TRACE_FN bool empty() const { return count == 0; }
  TRACE_FN T* begin() const { return data; }
  TRACE_FN T* end() const { return count ? data + count : data; }
  TRACE_FN Reverse<T> rbegin() const { return {end()}; }
  TRACE_FN Reverse<T> rend() const { return {begin()}; }
  TRACE_FN T& operator[](int i) const { return data[i]; }
  TRACE_FN T& front() const { return data[0]; }
  TRACE_FN T& back() const { return data[count - 1]; }
  TRACE_FN void reserve(int n)
  {
    if (n <= capacity)
      return;
    int cap = capacity <= INT_MAX / 2 ? capacity * 2 : INT_MAX;
    if (cap < 8)
      cap = 8;
    if (cap < n)
      cap = n;
    T* p = allocate<T>(cap);
    for (int i = 0; i < count; ++i)
      p[i] = data[i];
    data = p;
    capacity = cap;
  }
  TRACE_FN void push_back(T value)
  {
    if (count == INT_MAX)
      fail(2);
    reserve(count + 1);
    data[count++] = value;
  }
  TRACE_FN void push_front(T value) { insert(begin(), &value, &value + 1); }
  template <class It>
  TRACE_FN void insert(T* pos, It first, It last)
  {
    int off = count ? int(pos - data) : 0;
    int n = int(last - first);
    if (n < 0 || n > INT_MAX - count)
      fail(2);
    reserve(count + n);
    for (int i = count; i > off; --i)
      data[i + n - 1] = data[i - 1];
    for (int i = 0; i < n; ++i, ++first)
      data[off + i] = *first;
    count += n;
  }
  TRACE_FN void erase(T* first, T* last)
  {
    if (first == last)
      return;
    int n = int(last - first);
    for (; last != end(); ++first, ++last)
      *first = *last;
    count -= n;
  }
  TRACE_FN void reverse()
  {
    for (int i = 0; i < count / 2; ++i) {
      T t = data[i];
      data[i] = data[count - 1 - i];
      data[count - 1 - i] = t;
    }
  }
};
// Boost uniform_int_distribution with mt19937(seed=1), output range [0, n-1].
struct Rand {
  unsigned state[624];
  int pos;
  TRACE_FN void seed()
  {
    state[0] = 1;
    for (unsigned i = 1; i < 624; ++i)
      state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + i;
    pos = 624;
  }
  TRACE_FN unsigned next()
  {
    if (pos == 624) {
      for (int i = 0; i < 624; ++i) {
        unsigned v = (state[i] & 0x80000000u) | (state[(i + 1) % 624] & 0x7fffffffu);
        state[i] = state[(i + 397) % 624] ^ (v >> 1) ^ ((v & 1) ? 0x9908b0dfu : 0u);
      }
      pos = 0;
    }
    unsigned v = state[pos++];
    v ^= v >> 11;
    v ^= (v << 7) & 0x9d2c5680u;
    v ^= (v << 15) & 0xefc60000u;
    return v ^ (v >> 18);
  }
  TRACE_FN int index(int n)
  {
    if (n == 1)
      return 0;
    unsigned bucket = static_cast<unsigned>((1ULL << 32) / static_cast<unsigned>(n));
    for (;;) {
      unsigned v = next() / bucket;
      if (v < static_cast<unsigned>(n))
        return int(v);
    }
  }
};
} // namespace native_trace

namespace native_trace
{
struct Cell {
  Matrix3 h, inv;
  int pbc[3];
  TRACE_FN Vector3 shift(Vector3 v) const
  {
    Vector3 d = inv * v;
    for (int i = 0; i < 3; ++i)
      d.v[i] = pbc[i] ? floor(d.v[i] + 0.5) : 0;
    return h * d;
  }
  TRACE_FN Vector3 wrapVector(Vector3 v) const
  {
    Vector3 out = v, reduced = inv * v;
    for (int i = 0; i < 3; ++i)
      if (pbc[i]) {
        double n = floor(reduced.v[i] + 0.5);
        if (n)
          for (int j = 0; j < 3; ++j)
            out.v[j] -= n * h.a[j][i];
      }
    return out;
  }
};
struct Cluster;
struct ClusterTransition {
  Matrix3 tm;
  Cluster *cluster1, *cluster2;
  ClusterTransition *reverse, *next;
  int distance;
  TRACE_FN bool isSelfTransition() const { return reverse == this; }
  TRACE_FN Vector3 transform(Vector3 v) const { return isSelfTransition() ? v : tm * v; }
};
struct Cluster {
  int id, structure;
  ClusterTransition* transitions;
};
struct ClusterVector {
  Vector3 b;
  Cluster* c;
  TRACE_FN ClusterVector() = default;
  TRACE_FN ClusterVector(Vector3 v, Cluster* cluster) : b(v), c(cluster) {}
  TRACE_FN Vector3 localVec() const { return b; }
  TRACE_FN Cluster* cluster() const { return c; }
  TRACE_FN ClusterVector operator-() const { return {-b, c}; }
};
} // namespace native_trace

// The sweep and its object methods derive from OVITO commit 5c2fa55c.
// Each frame has one writer to the mutable interface mesh. Running vertices
// concurrently would change which circuits claim facets first.

namespace native_trace
{
using FloatType = double;
constexpr double CA_ATOM_VECTOR_EPSILON = 1e-4, CA_LATTICE_VECTOR_EPSILON = 1e-3,
                 CA_TRANSITION_MATRIX_EPSILON = 1e-4;
#define OVITO_ASSERT(x) ((void)0)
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

struct BurgersCircuit;
struct BurgersCircuitSearchStruct;
struct DislocationNode;
struct DislocationSegment;
struct InterfaceMesh {
  struct Edge;

  struct Vertex {
    /// This pointer is used during Burgers circuit search on the mesh.
    /// This field is used by the DislocationTracer class.
    BurgersCircuitSearchStruct* burgersSearchStruct = nullptr;

    /// A bit flag used by various algorithms.
    bool visited = false;

    /// Returns the head of the vertex' linked-list of outgoing half-edges.
    TRACE_FN Edge* edges() const { return _edges; }

    /// Returns the coordinates of the vertex.
    TRACE_FN const Point3& pos() const { return _pos; }

    /// The coordinates of the vertex.
    Point3 _pos;

    /// The head of the linked-list of outgoing half-edges.
    Edge* _edges = nullptr;
  };

  struct Face {
    /// The Burgers circuit which has swept this facet.
    /// This field is used by the DislocationTracer class.
    BurgersCircuit* circuit = nullptr;

    /// Returns a pointer to the head of the linked-list of half-edges that bound this face.
    TRACE_FN Edge* edges() const { return _edges; }

    /// Replaces all bit flags for this face with new values.
    TRACE_FN void setFlags(unsigned int flags) { _flags = flags; }

    /// Tests if a flag is set for this face.
    TRACE_FN bool testFlag(unsigned int flag) const { return (_flags & flag); }

    /// Sets a bit flag for this face.
    TRACE_FN void setFlag(unsigned int flag) { _flags |= flag; }

    /// Clears a bit flag of this face.
    TRACE_FN void clearFlag(unsigned int flag) { _flags &= ~flag; }

    /// Head of the linked-list of half-edges that bound this face.
    Edge* _edges = nullptr;

    /// Bit flags of this face.
    unsigned int _flags = 0;
  };

  struct Edge {
    /// The (unwrapped) vector connecting the two vertices.
    Vector3 physicalVector;

    /// The ideal vector in the reference configuration assigned to this edge.
    Vector3 clusterVector;

    /// The cluster transition when going from the cluster of node 1 to the cluster of node 2.
    ClusterTransition* clusterTransition;

    /// The Burgers circuit going through this edge.
    /// This field is used by the DislocationTracer class.
    BurgersCircuit* circuit = nullptr;

    /// If this edge is part of a Burgers circuit, then this points to the next edge in the circuit.
    /// This field is used by the DislocationTracer class.
    Edge* nextCircuitEdge = nullptr;

    /// Returns the vertex this half-edge is coming from.
    TRACE_FN Vertex* vertex1() const { return prevFaceEdge()->vertex2(); }

    /// Returns the vertex this half-edge is pointing to.
    TRACE_FN Vertex* vertex2() const { return _vertex2; }

    /// Returns a pointer to the face that is adjacent to this half-edge.
    TRACE_FN Face* face() const { return _face; }

    /// Returns the next half-edge in the linked-list of half-edges that
    /// leave the same vertex as this edge.
    TRACE_FN Edge* nextVertexEdge() const { return _nextVertexEdge; }

    /// Returns the next half-edge in the linked-list of half-edges adjacent to the
    /// same face as this edge.
    TRACE_FN Edge* nextFaceEdge() const { return _nextFaceEdge; }

    /// Returns the previous half-edge in the linked-list of half-edges adjacent to the
    /// same face as this edge.
    TRACE_FN Edge* prevFaceEdge() const { return _prevFaceEdge; }

    /// Returns a pointer to this edge's opposite half-edge.
    TRACE_FN Edge* oppositeEdge() const { return _oppositeEdge; }

    /// The opposite half-edge.
    Edge* _oppositeEdge = nullptr;

    /// The vertex this half-edge is pointing to.
    Vertex* _vertex2;

    /// The face adjacent to this half-edge.
    Face* _face;

    /// The next half-edge in the linked-list of half-edges of the source vertex.
    Edge* _nextVertexEdge;

    /// The next half-edge in the linked-list of half-edges adjacent to the face.
    Edge* _nextFaceEdge;

    /// The previous half-edge in the linked-list of half-edges adjacent to the face.
    Edge* _prevFaceEdge;
  };

  Array<Vertex> verts;
  Array<Edge> halfEdges;
  Array<Face> facets;
  TRACE_FN Array<Vertex>& vertices() { return verts; }
};
struct BurgersCircuit {
  /// The first edge in the sequence of mesh edges.
  InterfaceMesh::Edge* firstEdge;

  /// The last edge in the sequence of mesh edges.
  InterfaceMesh::Edge* lastEdge;

  /// Saves the state of the Burgers circuit right after the primary part of dislocation segment has
  /// been traced. If the segment does not merge into a junction, then this tells us where it merges
  /// into the non-dislocation part of the interface mesh.
  Array<InterfaceMesh::Edge*> segmentMeshCap;

  /// Number of points in the segment's line array that are considered preliminary.
  size_t numPreliminaryPoints = 0;

  /// The dislocation node this circuit belongs to.
  DislocationNode* dislocationNode;

  /// The number of mesh edges the circuit consists of.
  int edgeCount;

  /// Flag that indicates that all mesh edges of this Burgers circuit are blocked by other circuits.
  bool isCompletelyBlocked;

  /// Flag that indicates that this end of a segment does not merge into a junction.
  bool isDangling = true;

  /// Calculates the Burgers vector of the dislocation enclosed by the circuit by summing up the
  /// ideal vectors of the interface mesh edges that make up the circuit.
  ///
  /// Note that this method is for debugging purposes only since the Burgers vector is
  /// already known and stored in the DislocationSegment this circuit belongs to.
  TRACE_FN ClusterVector calculateBurgersVector() const
  {
    Vector3 b = Vector3::Zero();
    Matrix3 tm = Matrix3::Identity();
    InterfaceMesh::Edge* edge = firstEdge;
    do {
      OVITO_ASSERT(edge != nullptr);
      b += tm * edge->clusterVector;
      if (!edge->clusterTransition->isSelfTransition()) {
        tm = tm * edge->clusterTransition->reverse->tm;
      }
      edge = edge->nextCircuitEdge;
    } while (edge != firstEdge);
    return ClusterVector(b, firstEdge->clusterTransition->cluster1);
  }

  /// Calculates the center of mass of the circuit.
  TRACE_FN Point3 calculateCenter() const
  {
    Vector3 currentPoint = Vector3::Zero();
    Vector3 center = Vector3::Zero();
    InterfaceMesh::Edge* edge = firstEdge;
    do {
      OVITO_ASSERT(edge != nullptr);
      center += currentPoint;
      currentPoint += edge->physicalVector;
      edge = edge->nextCircuitEdge;
    } while (edge != firstEdge);
    return firstEdge->vertex1()->pos() + (center / edgeCount);
  }

  /// Counts the edges that form the circuit.
  /// Note that this function is for debugging purposes only since we already keep track
  /// of the number of edges with the BurgersCircuit::edgeCount variable.
  TRACE_FN int countEdges() const
  {
    int count = 0;
    InterfaceMesh::Edge* edge = firstEdge;
    do {
      OVITO_ASSERT(edge != NULL);
      count++;
      edge = edge->nextCircuitEdge;
    } while (edge != firstEdge);
    return count;
  }

  /// Returns the i-th edge of the circuit.
  TRACE_FN InterfaceMesh::Edge* getEdge(int index) const
  {
    OVITO_ASSERT(index >= 0);
    InterfaceMesh::Edge* edge = firstEdge;
    for (; index != 0; index--) {
      edge = edge->nextCircuitEdge;
    }
    return edge;
  }

  /// Saves the current state of the circuit.
  TRACE_FN void storeCircuit()
  {
    OVITO_ASSERT(segmentMeshCap.empty());
    segmentMeshCap.reserve(edgeCount);
    InterfaceMesh::Edge* edge = firstEdge;
    do {
      segmentMeshCap.push_back(edge);
      edge = edge->nextCircuitEdge;
    } while (edge != firstEdge);
    OVITO_ASSERT(segmentMeshCap.size() >= 2);
  }
};

struct DislocationNode {
  /// The dislocation segment delimited by this node.
  DislocationSegment* segment;

  /// The opposite node of the dislocation segment.
  DislocationNode* oppositeNode;

  /// Pointer to the next node in linked list of nodes that form a junction.
  /// If this node is not part of a junction, then this pointer points to the node itself.
  DislocationNode* junctionRing;

  /// The Burgers circuit associated with this node.
  /// This field is only used during dislocation line tracing.
  BurgersCircuit* circuit = nullptr;

  /// Constructor.
  TRACE_FN DislocationNode() { junctionRing = this; }

  /// Returns the (signed) Burgers vector of the node.
  /// This is the Burgers vector of the segment if this node is a forward node,
  /// or the negative Burgers vector if this node is a backward node.
  TRACE_FN inline ClusterVector burgersVector() const;

  /// Returns the position of the node by looking up the coordinates of the
  /// start or end point of the dislocation segment to which the node belongs.
  TRACE_FN inline const Point3& position() const;

  /// Returns true if this node is the forward node of its segment, that is,
  /// when it is at the end of the associated dislocation segment.
  TRACE_FN inline bool isForwardNode() const;

  /// Returns true if this node is the backward node of its segment, that is,
  /// when it is at the beginning of the associated dislocation segment.
  TRACE_FN inline bool isBackwardNode() const;

  /// Determines whether the given node forms a junction with the given node.
  TRACE_FN bool formsJunctionWith(DislocationNode* other) const
  {
    DislocationNode* n = this->junctionRing;
    do {
      if (other == n)
        return true;
      n = n->junctionRing;
    } while (n != this->junctionRing);
    return false;
  }

  /// Makes two nodes part of a junction.
  /// If any of the two nodes were already part of a junction, then
  /// a single junction is created that encompasses all nodes.
  TRACE_FN void connectNodes(DislocationNode* other)
  {
    OVITO_ASSERT(!other->formsJunctionWith(this));
    OVITO_ASSERT(!this->formsJunctionWith(other));

    DislocationNode* tempStorage = junctionRing;
    junctionRing = other->junctionRing;
    other->junctionRing = tempStorage;

    OVITO_ASSERT(other->formsJunctionWith(this));
    OVITO_ASSERT(this->formsJunctionWith(other));
  }

  /// If this node is part of a junction, dissolves the junction.
  /// The nodes of all junction arms will become dangling nodes.
  TRACE_FN void dissolveJunction()
  {
    DislocationNode* n = this->junctionRing;
    while (n != this) {
      DislocationNode* next = n->junctionRing;
      n->junctionRing = n;
      n = next;
    }
    this->junctionRing = this;
  }

  /// Counts the number of arms belonging to the junction.
  TRACE_FN int countJunctionArms() const
  {
    int armCount = 1;
    for (DislocationNode* armNode = this->junctionRing; armNode != this;
         armNode = armNode->junctionRing)
      armCount++;
    return armCount;
  }

  /// Return whether the end of a segment, represented by this node, does not merge into a junction.
  TRACE_FN bool isDangling() const { return (junctionRing == this); }
};

/**
 * A dislocation segment.
 *
 * Each segment has a Burgers vector and consists of a piecewise-linear curve in space.
 *
 * Two dislocation nodes delimit the segment.
 */
struct DislocationSegment {
  /// The unique identifier of the dislocation segment.
  int id;

  /// The piecewise linear curve in space.
  Array<Point3> line;

  /// Stores the circumference of the dislocation core at every sampling point along the line.
  /// This information is used to coarsen the sampling point array adaptively since a large
  /// core size leads to a high sampling rate.
  Array<int> coreSize;

  /// The Burgers vector of the dislocation segment. It is expressed in the coordinate system of
  /// the crystal cluster which the segment is embedded in.
  ClusterVector burgersVector;

  /// The two nodes that delimit the segment.
  DislocationNode* nodes[2];

  /// The segment that replaces this discarded segment if the two have been merged into one segment.
  DislocationSegment* replacedWith = nullptr;

  /// Constructs a new dislocation segment with the given Burgers vector
  /// and connecting the two dislocation nodes.
  TRACE_FN DislocationSegment() = default;
  TRACE_FN DislocationSegment(
    const ClusterVector& b, DislocationNode* forwardNode, DislocationNode* backwardNode)
    : burgersVector(b)
  {
    OVITO_ASSERT(b.localVec() != Vector3::Zero());
    nodes[0] = forwardNode;
    nodes[1] = backwardNode;
    forwardNode->segment = this;
    backwardNode->segment = this;
    forwardNode->oppositeNode = backwardNode;
    backwardNode->oppositeNode = forwardNode;
  }

  /// Returns the forward-pointing node at the end of the dislocation segment.
  TRACE_FN DislocationNode& forwardNode() const { return *nodes[0]; }

  /// Returns the backward-pointing node at the start of the dislocation segment.
  TRACE_FN DislocationNode& backwardNode() const { return *nodes[1]; }

  /// Returns true if this segment forms a closed loop, that is, when its two nodes form a single
  /// 2-junction. Note that an infinite dislocation line, passing through a periodic boundary, is
  /// also considered a loop.
  TRACE_FN bool isClosedLoop() const
  {
    OVITO_ASSERT(nodes[0] && nodes[1]);
    return (nodes[0]->junctionRing == nodes[1]) && (nodes[1]->junctionRing == nodes[0]);
  }

  /// Returns true if this segment is an infinite dislocation line passing through a periodic
  /// boundary. A segment is considered infinite if it is a closed loop but its start and end points
  /// do not coincide.
  TRACE_FN bool isInfiniteLine() const
  {
    return isClosedLoop() && (line.back() - line.front()).isZero(CA_ATOM_VECTOR_EPSILON) == false;
  }

  /// Returns true if this segment's curve consists of less than two points.
  TRACE_FN bool isDegenerate() const { return line.size() <= 1; }

  /// Reverses the direction of the segment.
  /// This flips both the line sense and the segment's Burgers vector.
  TRACE_FN void flipOrientation()
  {
    burgersVector = -burgersVector;
    auto* old = nodes[0];
    nodes[0] = nodes[1];
    nodes[1] = old;
    line.reverse();
    coreSize.reverse();
  }

  /// Computes the location of a point along the segment line.
  TRACE_FN Point3 getPointOnLine(FloatType t) const;
};

/// Returns true if this node is the forward node of its segment, that is,
/// when it is at the end of the associated dislocation segment.
TRACE_FN inline bool DislocationNode::isForwardNode() const
{
  return &segment->forwardNode() == this;
}

/// Returns true if this node is the backward node of its segment, that is,
/// when it is at the beginning of the associated dislocation segment.
TRACE_FN inline bool DislocationNode::isBackwardNode() const
{
  return &segment->backwardNode() == this;
}

/// Returns the (signed) Burgers vector of the node.
/// This is the Burgers vector of the segment if this node is a forward node,
/// or the negative Burgers vector if this node is a backward node.
TRACE_FN inline ClusterVector DislocationNode::burgersVector() const
{
  if (isForwardNode())
    return segment->burgersVector;
  else
    return -segment->burgersVector;
}

/// Returns the position of the node by looking up the coordinates of the
/// start or end point of the dislocation segment to which the node belongs.
TRACE_FN inline const Point3& DislocationNode::position() const
{
  if (isForwardNode())
    return segment->line.back();
  else
    return segment->line.front();
}

struct BurgersCircuitSearchStruct {
  /// The current mesh node.
  InterfaceMesh::Vertex* node;

  /// The coordinates of this node in the unstrained reference crystal it was mapped to.
  Point3 latticeCoord;

  /// The matrix that transforms local lattice vectors to the reference frame of the start node.
  Matrix3 tm;

  /// Number of steps between this node and the start node of the recursive walk.
  int recursiveDepth;

  /// The previous edge in the path to this node.
  InterfaceMesh::Edge* predecessorEdge;

  /// Linked list pointer.
  BurgersCircuitSearchStruct* nextToProcess;
};
struct SearchPool {
  BurgersCircuitSearchStruct* buffer;
  int count;
  TRACE_FN BurgersCircuitSearchStruct* construct() { return buffer + count++; }
  TRACE_FN void clear(bool) { count = 0; }
};
struct Network {
  Array<DislocationSegment*> items;
  TRACE_FN Array<DislocationSegment*>& segments() { return items; }
  TRACE_FN DislocationSegment* createSegment(ClusterVector b)
  {
    auto* f = allocate<DislocationNode>();
    auto* r = allocate<DislocationNode>();
    auto* s = allocate<DislocationSegment>();
    *s = DislocationSegment(b, f, r);
    f->segment = s;
    r->segment = s;
    s->id = items.size();
    items.push_back(s);
    return s;
  }
  TRACE_FN void discardSegment(DislocationSegment* s)
  {
    for (int i = 0; i < items.size(); ++i)
      if (items[i] == s) {
        items.erase(items.data + i, items.data + i + 1);
        return;
      }
    fail(2);
  }
};
struct DislocationTracer {
  InterfaceMesh data;
  Cell simcell;
  Network result;
  Rand _rng;
  int _maxBurgersCircuitSize, _maxExtendedBurgersCircuitSize;
  Array<DislocationNode*> _danglingNodes;
  BurgersCircuit* _unusedCircuit = nullptr;
  BurgersCircuitSearchStruct* searchBuffer;
  TRACE_FN Array<DislocationNode*>& danglingNodes() { return _danglingNodes; }
  TRACE_FN InterfaceMesh& mesh() { return data; }
  TRACE_FN Network* network() { return &result; }
  TRACE_FN Cell& cell() { return simcell; }
  TRACE_FN Vector3 calculateShiftVector(Point3 a, Point3 b) { return simcell.shift(b - a); }
  TRACE_FN BurgersCircuit* allocateCircuit();
  TRACE_FN void discardCircuit(BurgersCircuit* circuit);
  TRACE_FN bool traceDislocationSegments();
  TRACE_FN void finishDislocationSegments(int crystalStructure);
  TRACE_FN bool findPrimarySegments(int maxBurgersCircuitSize);
  TRACE_FN bool createBurgersCircuit(InterfaceMesh::Edge* edge, int maxBurgersCircuitSize);
  TRACE_FN void createAndTraceSegment(
    const ClusterVector& burgersVector, BurgersCircuit* forwardCircuit, int maxCircuitLength);
  TRACE_FN bool intersectsOtherCircuits(BurgersCircuit* circuit);
  TRACE_FN BurgersCircuit* buildReverseCircuit(BurgersCircuit* forwardCircuit);
  TRACE_FN void traceSegment(
    DislocationSegment& segment,
    DislocationNode& node,
    int maxCircuitLength,
    bool isPrimarySegment);
  TRACE_FN bool tryRemoveTwoCircuitEdges(
    InterfaceMesh::Edge*& edge0, InterfaceMesh::Edge*& edge1, InterfaceMesh::Edge*& edge2);
  TRACE_FN bool tryRemoveThreeCircuitEdges(
    InterfaceMesh::Edge*& edge0,
    InterfaceMesh::Edge*& edge1,
    InterfaceMesh::Edge*& edge2,
    bool isPrimarySegment);
  TRACE_FN bool tryRemoveOneCircuitEdge(
    InterfaceMesh::Edge*& edge0,
    InterfaceMesh::Edge*& edge1,
    InterfaceMesh::Edge*& edge2,
    bool isPrimarySegment);
  TRACE_FN bool trySweepTwoFacets(
    InterfaceMesh::Edge*& edge0,
    InterfaceMesh::Edge*& edge1,
    InterfaceMesh::Edge*& edge2,
    bool isPrimarySegment);
  TRACE_FN bool tryInsertOneCircuitEdge(
    InterfaceMesh::Edge*& edge0, InterfaceMesh::Edge*& edge1, bool isPrimarySegment);
  TRACE_FN void appendLinePoint(DislocationNode& node);
  TRACE_FN void circuitCircuitIntersection(
    InterfaceMesh::Edge* circuitAEdge1,
    InterfaceMesh::Edge* circuitAEdge2,
    InterfaceMesh::Edge* circuitBEdge1,
    InterfaceMesh::Edge* circuitBEdge2,
    int& goingOutside,
    int& goingInside);
  TRACE_FN size_t joinSegments(int maxCircuitLength);
  TRACE_FN void createSecondarySegment(
    InterfaceMesh::Edge* firstEdge, BurgersCircuit* outerCircuit, int maxCircuitLength);
};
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

TRACE_FN BurgersCircuit* DislocationTracer::allocateCircuit()
{
  if (_unusedCircuit == nullptr)
    return allocate<BurgersCircuit>();
  else {
    BurgersCircuit* circuit = _unusedCircuit;
    _unusedCircuit = nullptr;
    return circuit;
  }
}

/******************************************************************************
 * Discards a previously allocated BurgersCircuit instance.
 ******************************************************************************/
TRACE_FN void DislocationTracer::discardCircuit(BurgersCircuit* circuit)
{
  OVITO_ASSERT(_unusedCircuit == nullptr);
  _unusedCircuit = circuit;
}

/******************************************************************************
 * Performs a dislocation search on the interface mesh by generating
 * trial Burgers circuits. Identified dislocation segments are converted to
 * a continuous line representation.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::traceDislocationSegments()
{
  if (_maxBurgersCircuitSize < 3 || _maxBurgersCircuitSize > _maxExtendedBurgersCircuitSize)
    fail(2);

  // Incrementally extend search radius for new Burgers circuits and extend existing segments by
  // enlarging the maximum circuit size until segments meet at a junction.
  size_t numJunctions = 0;
  for (int circuitLength = 3; circuitLength <= _maxExtendedBurgersCircuitSize; circuitLength++) {

    // Extend existing segments with dangling ends.
    for (DislocationNode* node : danglingNodes()) {
      OVITO_ASSERT(node->circuit->isDangling);
      OVITO_ASSERT(node->circuit->countEdges() == node->circuit->edgeCount);

      // Trace segment a bit further.
      traceSegment(*node->segment, *node, circuitLength, circuitLength <= _maxBurgersCircuitSize);
    }

    // Find dislocation segments by generating trial Burgers circuits on the interface mesh
    // and then moving them in both directions along the dislocation segment.
    if (circuitLength <= _maxBurgersCircuitSize && (circuitLength % 2) != 0) {
      if (!findPrimarySegments(circuitLength))
        return false;
    }

    // Join segments forming dislocation junctions.
    numJunctions += joinSegments(circuitLength);

    // Store circuits of dangling ends.
    if (circuitLength >= _maxBurgersCircuitSize) {
      for (DislocationNode* node : danglingNodes()) {
        OVITO_ASSERT(node->circuit->isDangling);
        OVITO_ASSERT(node->isDangling());
        if (node->circuit->segmentMeshCap.empty()) {
          node->circuit->storeCircuit();
          node->circuit->numPreliminaryPoints = 0;
        }
      }
    }
  }

  // qDebug() << "Number of dislocation segments:" << network()->segments().size();
  // qDebug() << "Number of dislocation junctions:" << numJunctions;

  return true;
}

/******************************************************************************
 * After dislocation segments have been extracted, this method trims
 * dangling lines.
 ******************************************************************************/
TRACE_FN void DislocationTracer::finishDislocationSegments(int crystalStructure)
{
  // Remove extra line points from segments that do not end in a junction.
  // Also assign consecutive IDs to final segments.
  for (int segmentIndex = 0; segmentIndex < network()->segments().size(); segmentIndex++) {
    DislocationSegment* segment = network()->segments()[segmentIndex];
    Array<Point3>& line = segment->line;
    Array<int>& coreSize = segment->coreSize;
    segment->id = segmentIndex;
    OVITO_ASSERT(coreSize.size() == line.size());
    OVITO_ASSERT(
      segment->backwardNode().circuit->numPreliminaryPoints +
        segment->forwardNode().circuit->numPreliminaryPoints <=
      line.size());
    line.erase(line.begin(), line.begin() + segment->backwardNode().circuit->numPreliminaryPoints);
    line.erase(line.end() - segment->forwardNode().circuit->numPreliminaryPoints, line.end());
    coreSize.erase(
      coreSize.begin(), coreSize.begin() + segment->backwardNode().circuit->numPreliminaryPoints);
    coreSize.erase(
      coreSize.end() - segment->forwardNode().circuit->numPreliminaryPoints, coreSize.end());
  }

  // Express Burgers vectors of dislocations in a proper lattice frame whenever possible.
  for (DislocationSegment* segment : network()->segments()) {
    Cluster* originalCluster = segment->burgersVector.cluster();
    if (originalCluster->structure != crystalStructure) {
      for (ClusterTransition* t = originalCluster->transitions; t != nullptr && t->distance <= 1;
           t = t->next) {
        if (t->cluster2->structure == crystalStructure) {
          segment->burgersVector =
            ClusterVector(t->transform(segment->burgersVector.localVec()), t->cluster2);
          break;
        }
      }
    }
  }

  // Align dislocations.
  for (DislocationSegment* segment : network()->segments()) {
    Array<Point3>& line = segment->line;
    OVITO_ASSERT(line.size() >= 2);

    // Change sense of all dislocations for backward compatibility with OVITO 2.9.0:
    segment->burgersVector = -segment->burgersVector;

    Vector3 dir = line.back() - line.front();
    if (dir.isZero(CA_ATOM_VECTOR_EPSILON))
      continue;

    if (fabs(dir.x()) > fabs(dir.y())) {
      if (fabs(dir.x()) > fabs(dir.z())) {
        if (dir.x() >= 0.0)
          continue;
      } else {
        if (dir.z() >= 0.0)
          continue;
      }
    } else {
      if (fabs(dir.y()) > fabs(dir.z())) {
        if (dir.y() >= 0.0)
          continue;
      } else {
        if (dir.z() >= 0.0)
          continue;
      }
    }

    segment->flipOrientation();
  }
}

/**
 * This data structure is used for the recursive generation of
 * trial Burgers circuits on the interface mesh.
 */

/******************************************************************************
 * Generates all possible trial circuits on the interface mesh until it finds
 * one with a non-zero Burgers vector.
 * Then moves the Burgers circuit in both directions along the dislocation
 * segment until the maximum circuit size has been reached.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::findPrimarySegments(int maxBurgersCircuitSize)
{
  int searchDepth = (maxBurgersCircuitSize - 1) / 2;
  OVITO_ASSERT(searchDepth >= 1);

  SearchPool structPool{searchBuffer, 0};

  // Find an appropriate start node for the recursive search.
  for (InterfaceMesh::Vertex& startNode : mesh().vertices()) {
    OVITO_ASSERT(startNode.edges() != nullptr);
    OVITO_ASSERT(startNode.burgersSearchStruct == nullptr);

    // The first node is the seed of our recursive walk.
    // It is mapped to the origin of the reference lattice.
    BurgersCircuitSearchStruct* start = structPool.construct();
    start->latticeCoord = Point3::Origin();
    start->predecessorEdge = nullptr;
    start->recursiveDepth = 0;
    start->nextToProcess = nullptr;
    start->tm.setIdentity();
    start->node = &startNode;
    startNode.burgersSearchStruct = start;

    // This is the cluster we work in.
    OVITO_ASSERT(startNode.edges()->clusterTransition);
    Cluster* cluster = startNode.edges()->clusterTransition->cluster1;
    OVITO_ASSERT(cluster && cluster->id != 0);

    bool foundBurgersCircuit = false;
    BurgersCircuitSearchStruct* end_of_queue = start;

    // Process nodes from the queue until it becomes empty or until a valid Burgers circuit has been
    // found.
    for (BurgersCircuitSearchStruct* current = start;
         current != nullptr && foundBurgersCircuit == false;
         current = current->nextToProcess) {
      InterfaceMesh::Vertex* currentNode = current->node;
      for (InterfaceMesh::Edge* edge = currentNode->edges(); edge != nullptr;
           edge = edge->nextVertexEdge()) {

        OVITO_ASSERT((edge->circuit == nullptr) == (edge->nextCircuitEdge == nullptr));
        OVITO_ASSERT(
          (edge->oppositeEdge()->circuit == nullptr) ==
          (edge->oppositeEdge()->nextCircuitEdge == nullptr));
        OVITO_ASSERT(edge->face() != nullptr);

        // Skip edges which are, or have already been, part of a Burgers circuit.
        if (edge->nextCircuitEdge != nullptr || edge->oppositeEdge()->nextCircuitEdge != nullptr)
          continue;

        // Skip edges that border an existing Burgers circuit.
        if (edge->face()->circuit != nullptr)
          continue;

        // Get the neighbor node.
        InterfaceMesh::Vertex* neighbor = edge->vertex2();

        // Calculate reference lattice coordinates of the neighboring vertex.
        Point3 neighborCoord = current->latticeCoord;
        neighborCoord += current->tm * edge->clusterVector;

        // If this neighbor has been assigned reference lattice coordinates before,
        // then perform the Burgers circuit test now by comparing the previous to the new
        // coordinates.
        BurgersCircuitSearchStruct* neighborStruct = neighbor->burgersSearchStruct;
        if (neighborStruct != nullptr) {

          // Compute Burgers vector of the current circuit.
          Vector3 burgersVector = neighborStruct->latticeCoord - neighborCoord;
          if (burgersVector.isZero(CA_LATTICE_VECTOR_EPSILON) == false) {
            // Found circuit with non-zero Burgers vector.
            // Check if circuit encloses disclination.
            Matrix3 frankRotation = current->tm * edge->clusterTransition->reverse->tm;
            if (frankRotation.equals(neighborStruct->tm, CA_TRANSITION_MATRIX_EPSILON)) {
              // Stop as soon as a valid Burgers circuit has been found.
              if (createBurgersCircuit(edge, maxBurgersCircuitSize)) {
                foundBurgersCircuit = true;
                break;
              }
            }
          }
        } else if (current->recursiveDepth < searchDepth) {
          // This neighbor has not been visited before. Put it at the end of the queue.
          neighborStruct = structPool.construct();
          neighborStruct->node = neighbor;
          neighborStruct->latticeCoord = neighborCoord;
          neighborStruct->predecessorEdge = edge;
          neighborStruct->recursiveDepth = current->recursiveDepth + 1;
          if (edge->clusterTransition->isSelfTransition())
            neighborStruct->tm = current->tm;
          else
            neighborStruct->tm = current->tm * edge->clusterTransition->reverse->tm;
          neighborStruct->nextToProcess = nullptr;
          neighbor->burgersSearchStruct = neighborStruct;
          OVITO_ASSERT(end_of_queue->nextToProcess == nullptr);
          end_of_queue->nextToProcess = neighborStruct;
          end_of_queue = neighborStruct;
        }
      }
    }

    // Clear the pointers of the nodes that have been visited during the last pass.
    for (BurgersCircuitSearchStruct* s = start; s != nullptr; s = s->nextToProcess) {
      s->node->burgersSearchStruct = nullptr;
      s->node->visited = false;
    }
    structPool.clear(true);
  }

  return true;
}

/******************************************************************************
 * Creates a dislocation segment and a pair of Burgers circuits.
 ******************************************************************************/
TRACE_FN bool
DislocationTracer::createBurgersCircuit(InterfaceMesh::Edge* edge, int maxBurgersCircuitSize)
{
  OVITO_ASSERT(edge->circuit == nullptr);

  InterfaceMesh::Vertex* currentNode = edge->vertex1();
  InterfaceMesh::Vertex* neighborNode = edge->vertex2();
  BurgersCircuitSearchStruct* currentStruct = currentNode->burgersSearchStruct;
  BurgersCircuitSearchStruct* neighborStruct = neighborNode->burgersSearchStruct;
  OVITO_ASSERT(currentStruct != neighborStruct);

  // Reconstruct the Burgers circuit from the path we took along the mesh edges.
  BurgersCircuit* forwardCircuit = allocateCircuit();
  forwardCircuit->edgeCount = 1;
  forwardCircuit->firstEdge = forwardCircuit->lastEdge = edge->oppositeEdge();
  OVITO_ASSERT(forwardCircuit->firstEdge->circuit == nullptr);
  forwardCircuit->firstEdge->circuit = forwardCircuit;

  // Clear flags of nodes on the second branch of the recursive walk.
  for (BurgersCircuitSearchStruct* a = neighborStruct;;
       a = a->predecessorEdge->vertex1()->burgersSearchStruct) {
    a->node->visited = false;
    if (a->predecessorEdge == nullptr)
      break;
    OVITO_ASSERT(a->predecessorEdge->circuit == nullptr);
    OVITO_ASSERT(a->predecessorEdge->oppositeEdge()->circuit == nullptr);
  }

  // Mark all nodes on the first branch of the recursive walk.
  for (BurgersCircuitSearchStruct* a = currentStruct;;
       a = a->predecessorEdge->vertex1()->burgersSearchStruct) {
    a->node->visited = true;
    if (a->predecessorEdge == nullptr)
      break;
    OVITO_ASSERT(a->predecessorEdge->circuit == nullptr);
    OVITO_ASSERT(a->predecessorEdge->oppositeEdge()->circuit == nullptr);
  }

  // Then walk on the second branch again until we hit the first branch.
  for (BurgersCircuitSearchStruct* a = neighborStruct;;
       a = a->predecessorEdge->vertex1()->burgersSearchStruct) {
    if (a->node->visited) {
      a->node->visited = false;
      break;
    }
    OVITO_ASSERT(a->predecessorEdge != nullptr);
    OVITO_ASSERT(a->predecessorEdge->circuit == nullptr);
    OVITO_ASSERT(a->predecessorEdge->oppositeEdge()->circuit == nullptr);
    // Insert edge into the circuit.
    a->predecessorEdge->nextCircuitEdge = forwardCircuit->firstEdge;
    forwardCircuit->firstEdge = a->predecessorEdge;
    forwardCircuit->edgeCount++;
    forwardCircuit->firstEdge->circuit = forwardCircuit;
  }

  // Walk along the first branch again until the second branch is hit.
  for (BurgersCircuitSearchStruct* a = currentStruct; a->node->visited == true;
       a = a->predecessorEdge->vertex1()->burgersSearchStruct) {
    OVITO_ASSERT(a->predecessorEdge != nullptr);
    OVITO_ASSERT(a->predecessorEdge->circuit == nullptr);
    OVITO_ASSERT(a->predecessorEdge->oppositeEdge()->circuit == nullptr);
    // Insert edge into the circuit.
    forwardCircuit->lastEdge->nextCircuitEdge = a->predecessorEdge->oppositeEdge();
    forwardCircuit->lastEdge = forwardCircuit->lastEdge->nextCircuitEdge;
    forwardCircuit->edgeCount++;
    forwardCircuit->lastEdge->circuit = forwardCircuit;
    a->node->visited = false;
  }

  // Close circuit.
  forwardCircuit->lastEdge->nextCircuitEdge = forwardCircuit->firstEdge;
  OVITO_ASSERT(forwardCircuit->firstEdge != forwardCircuit->firstEdge->nextCircuitEdge);
  OVITO_ASSERT(forwardCircuit->countEdges() == forwardCircuit->edgeCount);
  OVITO_ASSERT(forwardCircuit->edgeCount >= 3);

  // Make sure the circuit is not infinite, spanning periodic boundaries.
  // This can be checked by summing up the atom-to-atom vectors of the circuit's edges.
  // The sum should be zero for valid closed circuits.
  InterfaceMesh::Edge* e = forwardCircuit->firstEdge;
  Vector3 edgeSum = Vector3::Zero();
  Matrix3 frankRotation = Matrix3::Identity();
  Vector3 b = Vector3::Zero();
  do {
    edgeSum += e->physicalVector;
    b += frankRotation * e->clusterVector;
    if (e->clusterTransition->isSelfTransition() == false)
      frankRotation = frankRotation * e->clusterTransition->reverse->tm;
    e = e->nextCircuitEdge;
  } while (e != forwardCircuit->firstEdge);
  OVITO_ASSERT(frankRotation.equals(Matrix3::Identity(), CA_TRANSITION_MATRIX_EPSILON));

  // Make sure new circuit does not intersect other circuits.
  bool intersects = intersectsOtherCircuits(forwardCircuit);
  if (
    b.isZero(CA_LATTICE_VECTOR_EPSILON) || edgeSum.isZero(CA_ATOM_VECTOR_EPSILON) == false ||
    intersects) {
    // Reset edges.
    InterfaceMesh::Edge* e = forwardCircuit->firstEdge;
    do {
      InterfaceMesh::Edge* nextEdge = e->nextCircuitEdge;
      OVITO_ASSERT(e->circuit == forwardCircuit);
      e->nextCircuitEdge = nullptr;
      e->circuit = nullptr;
      e = nextEdge;
    } while (e != forwardCircuit->firstEdge);

#ifdef OVITO_DEBUG
    for (BurgersCircuitSearchStruct* a = neighborStruct; a->predecessorEdge != nullptr;
         a = a->predecessorEdge->vertex1()->burgersSearchStruct) {
      OVITO_ASSERT(a->predecessorEdge->circuit == nullptr);
      OVITO_ASSERT(a->predecessorEdge->oppositeEdge()->circuit == nullptr);
    }
    for (BurgersCircuitSearchStruct* a = currentStruct; a->predecessorEdge != nullptr;
         a = a->predecessorEdge->vertex1()->burgersSearchStruct) {
      OVITO_ASSERT(a->predecessorEdge->circuit == nullptr);
      OVITO_ASSERT(a->predecessorEdge->oppositeEdge()->circuit == nullptr);
    }
    OVITO_ASSERT(edge->circuit == nullptr);
    OVITO_ASSERT(edge->oppositeEdge()->circuit == nullptr);
#endif

    discardCircuit(forwardCircuit);
    return intersects;
  }

  OVITO_ASSERT(
    !forwardCircuit->calculateBurgersVector().localVec().isZero(CA_LATTICE_VECTOR_EPSILON));
  OVITO_ASSERT(!b.isZero(CA_LATTICE_VECTOR_EPSILON));
  createAndTraceSegment(
    ClusterVector(b, forwardCircuit->firstEdge->clusterTransition->cluster1),
    forwardCircuit,
    maxBurgersCircuitSize);

  return true;
}

/******************************************************************************
 * Creates a reverse Burgers circuit, allocates a new DislocationSegment,
 * and traces it in both directions.
 ******************************************************************************/
TRACE_FN void DislocationTracer::createAndTraceSegment(
  const ClusterVector& burgersVector, BurgersCircuit* forwardCircuit, int maxCircuitLength)
{
  // Generate the reverse circuit.
  BurgersCircuit* backwardCircuit = buildReverseCircuit(forwardCircuit);

  // Create new dislocation segment.
  DislocationSegment* segment = network()->createSegment(burgersVector);
  segment->forwardNode().circuit = forwardCircuit;
  segment->backwardNode().circuit = backwardCircuit;
  forwardCircuit->dislocationNode = &segment->forwardNode();
  backwardCircuit->dislocationNode = &segment->backwardNode();
  _danglingNodes.push_back(&segment->forwardNode());
  _danglingNodes.push_back(&segment->backwardNode());

  // Add the first point to the line.
  segment->line.push_back(backwardCircuit->calculateCenter());
  segment->coreSize.push_back(backwardCircuit->countEdges());
  // Add a second point to the line.
  appendLinePoint(segment->forwardNode());

  // Trace the segment in the forward direction.
  traceSegment(*segment, segment->forwardNode(), maxCircuitLength, true);

  // Trace the segment in the backward direction.
  traceSegment(*segment, segment->backwardNode(), maxCircuitLength, true);
}

/******************************************************************************
 * Tests whether the given circuit intersection any other existing circuit.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::intersectsOtherCircuits(BurgersCircuit* circuit)
{
  InterfaceMesh::Edge* edge1 = circuit->firstEdge;
  do {
    InterfaceMesh::Edge* edge2 = edge1->nextCircuitEdge;
    if (edge1 != edge2->oppositeEdge()) {
      InterfaceMesh::Edge* currentEdge = edge1->oppositeEdge();
      do {
        InterfaceMesh::Edge* nextEdge = currentEdge->prevFaceEdge();
        OVITO_ASSERT(nextEdge != edge2);
        if (nextEdge != edge2 && nextEdge->circuit != nullptr) {
          OVITO_ASSERT(nextEdge->circuit == nextEdge->nextCircuitEdge->circuit);
          int goingOutside = 0, goingInside = 0;
          circuitCircuitIntersection(
            edge2->oppositeEdge(),
            edge1->oppositeEdge(),
            nextEdge,
            nextEdge->nextCircuitEdge,
            goingOutside,
            goingInside);
          OVITO_ASSERT(goingInside == 0);
          if (goingOutside)
            return true;
        }
        currentEdge = nextEdge->oppositeEdge();
      } while (currentEdge != edge2);
    }
    edge1 = edge2;
  } while (edge1 != circuit->firstEdge);
  return false;
}

/******************************************************************************
 * Given some Burgers circuit, this function generates a reverse circuit.
 ******************************************************************************/
TRACE_FN BurgersCircuit* DislocationTracer::buildReverseCircuit(BurgersCircuit* forwardCircuit)
{
  BurgersCircuit* backwardCircuit = allocateCircuit();

  // Build the backward circuit along inner outline.
  backwardCircuit->edgeCount = 0;
  backwardCircuit->firstEdge = nullptr;
  backwardCircuit->lastEdge = nullptr;
  InterfaceMesh::Edge* edge1 = forwardCircuit->firstEdge;
  do {
    InterfaceMesh::Edge* edge2 = edge1->nextCircuitEdge;
    InterfaceMesh::Edge* oppositeEdge1 = edge1->oppositeEdge();
    InterfaceMesh::Edge* oppositeEdge2 = edge2->oppositeEdge();
    InterfaceMesh::Face* facet1 = oppositeEdge1->face();
    InterfaceMesh::Face* facet2 = oppositeEdge2->face();
    OVITO_ASSERT(facet1 != nullptr && facet2 != nullptr);
    OVITO_ASSERT(facet1->circuit == nullptr || facet1->circuit == backwardCircuit);
    OVITO_ASSERT(facet2->circuit == nullptr || facet2->circuit == backwardCircuit);
    OVITO_ASSERT(edge1->vertex2() == edge2->vertex1());
    OVITO_ASSERT(
      (edge1->clusterVector + oppositeEdge1->clusterTransition->tm * oppositeEdge1->clusterVector)
        .isZero(CA_LATTICE_VECTOR_EPSILON));
    OVITO_ASSERT(
      (edge2->clusterVector + oppositeEdge2->clusterTransition->tm * oppositeEdge2->clusterVector)
        .isZero(CA_LATTICE_VECTOR_EPSILON));

    if (facet1 != facet2) {
      InterfaceMesh::Edge* outerEdge1 = oppositeEdge1->nextFaceEdge()->oppositeEdge();
      InterfaceMesh::Edge* innerEdge1 = oppositeEdge1->prevFaceEdge()->oppositeEdge();
      InterfaceMesh::Edge* outerEdge2 = oppositeEdge2->prevFaceEdge()->oppositeEdge();
      InterfaceMesh::Edge* innerEdge2 = oppositeEdge2->nextFaceEdge()->oppositeEdge();
      OVITO_ASSERT(innerEdge1 != nullptr && innerEdge2 != nullptr);
      OVITO_ASSERT(innerEdge1->vertex1() == edge1->vertex2());
      OVITO_ASSERT(innerEdge2->vertex2() == edge1->vertex2());
      OVITO_ASSERT(innerEdge1->vertex1() == innerEdge2->vertex2());
      OVITO_ASSERT(innerEdge1->circuit == nullptr || innerEdge1->circuit == backwardCircuit);
      OVITO_ASSERT(innerEdge2->circuit == nullptr || innerEdge2->circuit == backwardCircuit);
      facet1->setFlag(1);
      facet1->circuit = backwardCircuit;
      facet2->setFlag(1);
      facet2->circuit = backwardCircuit;
      innerEdge1->circuit = backwardCircuit;
      innerEdge2->circuit = backwardCircuit;
      innerEdge2->nextCircuitEdge = innerEdge1;
      if (backwardCircuit->lastEdge == nullptr) {
        OVITO_ASSERT(backwardCircuit->firstEdge == nullptr);
        OVITO_ASSERT(innerEdge1->nextCircuitEdge == nullptr);
        backwardCircuit->lastEdge = innerEdge1;
        backwardCircuit->firstEdge = innerEdge2;
        backwardCircuit->edgeCount += 2;
      } else if (backwardCircuit->lastEdge != innerEdge2) {
        if (innerEdge1 != backwardCircuit->firstEdge) {
          innerEdge1->nextCircuitEdge = backwardCircuit->firstEdge;
          backwardCircuit->edgeCount += 2;
        } else {
          backwardCircuit->edgeCount += 1;
        }
        backwardCircuit->firstEdge = innerEdge2;
      } else if (backwardCircuit->firstEdge != innerEdge1) {
        innerEdge1->nextCircuitEdge = backwardCircuit->firstEdge;
        backwardCircuit->firstEdge = innerEdge1;
        backwardCircuit->edgeCount += 1;
      }
      OVITO_ASSERT(innerEdge1->vertex1() != innerEdge1->vertex2());
      OVITO_ASSERT(innerEdge2->vertex1() != innerEdge2->vertex2());
    }

    edge1 = edge2;
  } while (edge1 != forwardCircuit->firstEdge);
  OVITO_ASSERT(backwardCircuit->lastEdge->vertex2() == backwardCircuit->firstEdge->vertex1());
  OVITO_ASSERT(
    backwardCircuit->lastEdge->nextCircuitEdge == nullptr ||
    backwardCircuit->lastEdge->nextCircuitEdge == backwardCircuit->firstEdge);

  // Close circuit.
  backwardCircuit->lastEdge->nextCircuitEdge = backwardCircuit->firstEdge;

  OVITO_ASSERT(backwardCircuit->firstEdge != backwardCircuit->firstEdge->nextCircuitEdge);
  OVITO_ASSERT(backwardCircuit->countEdges() == backwardCircuit->edgeCount);
  OVITO_ASSERT(backwardCircuit->edgeCount >= 3);
  OVITO_ASSERT(
    !backwardCircuit->calculateBurgersVector().localVec().isZero(CA_LATTICE_VECTOR_EPSILON));

  return backwardCircuit;
}

/******************************************************************************
 * Traces a dislocation segment in one direction by advancing the Burgers circuit.
 ******************************************************************************/
TRACE_FN void DislocationTracer::traceSegment(
  DislocationSegment& segment, DislocationNode& node, int maxCircuitLength, bool isPrimarySegment)
{
  BurgersCircuit& circuit = *node.circuit;
  OVITO_ASSERT(circuit.countEdges() == circuit.edgeCount);
  OVITO_ASSERT(circuit.isDangling);

  // Advance circuit as far as possible.
  for (;;) {

    // During each iteration, first shorten circuit as much as possible.
    // Pick a random start edge to distribute the removal of edges
    // over the whole circuit.
    int edgeIndex = _rng.index(circuit.edgeCount);
    InterfaceMesh::Edge* firstEdge = circuit.getEdge(edgeIndex);

    InterfaceMesh::Edge* edge0 = firstEdge;
    InterfaceMesh::Edge* edge1 = edge0->nextCircuitEdge;
    InterfaceMesh::Edge* edge2 = edge1->nextCircuitEdge;
    OVITO_ASSERT(edge1->circuit == &circuit);
    int counter = 0;
    do {
      // Check Burgers circuit.
      OVITO_ASSERT(circuit.edgeCount >= 3);
      OVITO_ASSERT(!circuit.calculateBurgersVector().localVec().isZero(CA_LATTICE_VECTOR_EPSILON));
      OVITO_ASSERT(circuit.countEdges() == circuit.edgeCount);
      OVITO_ASSERT(
        edge0->circuit == &circuit && edge1->circuit == &circuit && edge2->circuit == &circuit);

      bool wasShortened = false;
      if (tryRemoveTwoCircuitEdges(edge0, edge1, edge2))
        wasShortened = true;
      else if (tryRemoveThreeCircuitEdges(edge0, edge1, edge2, isPrimarySegment))
        wasShortened = true;
      else if (tryRemoveOneCircuitEdge(edge0, edge1, edge2, isPrimarySegment))
        wasShortened = true;
      else if (trySweepTwoFacets(edge0, edge1, edge2, isPrimarySegment))
        wasShortened = true;

      if (wasShortened) {
        appendLinePoint(node);
        counter = -1;
      }

      edge0 = edge1;
      edge1 = edge2;
      edge2 = edge2->nextCircuitEdge;
      counter++;
    } while (counter <= circuit.edgeCount);
    OVITO_ASSERT(circuit.edgeCount >= 3);
    OVITO_ASSERT(circuit.countEdges() == circuit.edgeCount);

    if (circuit.edgeCount >= maxCircuitLength)
      break;

    // In the second step, extend circuit by inserting an edge if possible.
    bool wasExtended = false;

    // Pick a random start edge to distribute the insertion of new edges
    // over the whole circuit.
    edgeIndex = _rng.index(circuit.edgeCount);
    firstEdge = circuit.getEdge(edgeIndex);

    edge0 = firstEdge;
    edge1 = firstEdge->nextCircuitEdge;
    do {
      if (tryInsertOneCircuitEdge(edge0, edge1, isPrimarySegment)) {
        wasExtended = true;
        appendLinePoint(node);
        break;
      }

      edge0 = edge1;
      edge1 = edge1->nextCircuitEdge;
    } while (edge0 != firstEdge);
    if (!wasExtended)
      break;
  }
}

/******************************************************************************
 * Eliminates two edges from a Burgers circuit if they are opposite halfedges.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::tryRemoveTwoCircuitEdges(
  InterfaceMesh::Edge*& edge0, InterfaceMesh::Edge*& edge1, InterfaceMesh::Edge*& edge2)
{
  if (edge1 != edge2->oppositeEdge())
    return false;

  BurgersCircuit* circuit = edge0->circuit;
  OVITO_ASSERT(circuit->edgeCount >= 4);
  edge0->nextCircuitEdge = edge2->nextCircuitEdge;
  if (edge0 == circuit->lastEdge) {
    circuit->firstEdge = circuit->lastEdge->nextCircuitEdge;
  } else if (edge1 == circuit->lastEdge) {
    circuit->lastEdge = edge0;
    circuit->firstEdge = edge0->nextCircuitEdge;
  } else if (edge2 == circuit->lastEdge) {
    circuit->lastEdge = edge0;
  }
  circuit->edgeCount -= 2;
  OVITO_ASSERT(circuit->edgeCount >= 0);

  edge1 = edge0->nextCircuitEdge;
  edge2 = edge1->nextCircuitEdge;
  return true;
}

/******************************************************************************
 * Eliminates three edges from a Burgers circuit if they border a triangle.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::tryRemoveThreeCircuitEdges(
  InterfaceMesh::Edge*& edge0,
  InterfaceMesh::Edge*& edge1,
  InterfaceMesh::Edge*& edge2,
  bool isPrimarySegment)
{
  InterfaceMesh::Face* facet1 = edge1->face();
  InterfaceMesh::Face* facet2 = edge2->face();

  if (facet2 != facet1 || facet1->circuit != nullptr)
    return false;

  BurgersCircuit* circuit = edge0->circuit;
  OVITO_ASSERT(circuit->edgeCount > 2);
  InterfaceMesh::Edge* edge3 = edge2->nextCircuitEdge;

  if (edge3->face() != facet1)
    return false;
  OVITO_ASSERT(circuit->edgeCount > 4);

  edge0->nextCircuitEdge = edge3->nextCircuitEdge;

  if (edge2 == circuit->firstEdge || edge3 == circuit->firstEdge) {
    circuit->firstEdge = edge3->nextCircuitEdge;
    circuit->lastEdge = edge0;
  } else if (edge1 == circuit->firstEdge) {
    circuit->firstEdge = edge3->nextCircuitEdge;
    OVITO_ASSERT(circuit->lastEdge == edge0);
  } else if (edge3 == circuit->lastEdge) {
    circuit->lastEdge = edge0;
  }
  circuit->edgeCount -= 3;
  edge1 = edge3->nextCircuitEdge;
  edge2 = edge1->nextCircuitEdge;

  facet1->circuit = circuit;
  if (isPrimarySegment)
    facet1->setFlag(1);

  return true;
}

/******************************************************************************
 * Eliminates one edge from a Burgers circuit by replacing two edges with one.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::tryRemoveOneCircuitEdge(
  InterfaceMesh::Edge*& edge0,
  InterfaceMesh::Edge*& edge1,
  InterfaceMesh::Edge*& edge2,
  bool isPrimarySegment)
{
  InterfaceMesh::Face* facet1 = edge1->face();
  InterfaceMesh::Face* facet2 = edge2->face();
  if (facet2 != facet1 || facet1->circuit != nullptr)
    return false;

  BurgersCircuit* circuit = edge0->circuit;
  OVITO_ASSERT(circuit->edgeCount > 2);

  if (edge0->face() == facet1)
    return false;

  InterfaceMesh::Edge* shortEdge = edge1->prevFaceEdge()->oppositeEdge();
  OVITO_ASSERT(shortEdge->vertex1() == edge1->vertex1());
  OVITO_ASSERT(shortEdge->vertex2() == edge2->vertex2());

  if (shortEdge->circuit != nullptr)
    return false;

  OVITO_ASSERT(shortEdge->nextCircuitEdge == nullptr);
  shortEdge->nextCircuitEdge = edge2->nextCircuitEdge;
  OVITO_ASSERT(shortEdge != edge2->nextCircuitEdge->oppositeEdge());
  OVITO_ASSERT(shortEdge != edge0->oppositeEdge());
  edge0->nextCircuitEdge = shortEdge;
  if (edge0 == circuit->lastEdge) {
    OVITO_ASSERT(circuit->lastEdge != edge2);
    OVITO_ASSERT(circuit->firstEdge == edge1);
    OVITO_ASSERT(shortEdge != circuit->lastEdge->oppositeEdge());
    circuit->firstEdge = shortEdge;
  }

  if (edge2 == circuit->lastEdge) {
    circuit->lastEdge = shortEdge;
  } else if (edge2 == circuit->firstEdge) {
    circuit->firstEdge = shortEdge->nextCircuitEdge;
    circuit->lastEdge = shortEdge;
  }
  circuit->edgeCount -= 1;
  edge1 = shortEdge;
  edge2 = shortEdge->nextCircuitEdge;
  shortEdge->circuit = circuit;

  facet1->circuit = circuit;
  if (isPrimarySegment)
    facet1->setFlag(1);

  return true;
}

/******************************************************************************
 * Advances a Burgers circuit by skipping two facets.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::trySweepTwoFacets(
  InterfaceMesh::Edge*& edge0,
  InterfaceMesh::Edge*& edge1,
  InterfaceMesh::Edge*& edge2,
  bool isPrimarySegment)
{
  InterfaceMesh::Face* facet1 = edge1->face();
  InterfaceMesh::Face* facet2 = edge2->face();

  if (facet1->circuit != nullptr || facet2->circuit != nullptr)
    return false;

  BurgersCircuit* circuit = edge0->circuit;
  if (facet1 == facet2 || circuit->edgeCount <= 2)
    return false;

  InterfaceMesh::Edge* outerEdge1 = edge1->prevFaceEdge()->oppositeEdge();
  InterfaceMesh::Edge* innerEdge1 = edge1->nextFaceEdge();
  InterfaceMesh::Edge* outerEdge2 = edge2->nextFaceEdge()->oppositeEdge();
  InterfaceMesh::Edge* innerEdge2 = edge2->prevFaceEdge();

  if (
    innerEdge1 != innerEdge2->oppositeEdge() || outerEdge1->circuit != nullptr ||
    outerEdge2->circuit != nullptr)
    return false;

  OVITO_ASSERT(outerEdge1->nextCircuitEdge == nullptr);
  OVITO_ASSERT(outerEdge2->nextCircuitEdge == nullptr);
  outerEdge1->nextCircuitEdge = outerEdge2;
  outerEdge2->nextCircuitEdge = edge2->nextCircuitEdge;
  edge0->nextCircuitEdge = outerEdge1;
  if (edge0 == circuit->lastEdge) {
    circuit->firstEdge = outerEdge1;
  } else if (edge1 == circuit->lastEdge) {
    circuit->lastEdge = outerEdge1;
    circuit->firstEdge = outerEdge2;
  } else if (edge2 == circuit->lastEdge) {
    circuit->lastEdge = outerEdge2;
  }
  outerEdge1->circuit = circuit;
  outerEdge2->circuit = circuit;

  facet1->circuit = circuit;
  facet2->circuit = circuit;
  if (isPrimarySegment) {
    facet1->setFlag(1);
    facet2->setFlag(1);
  }

  edge0 = outerEdge1;
  edge1 = outerEdge2;
  edge2 = edge1->nextCircuitEdge;

  return true;
}

/******************************************************************************
 * Advances a Burgers circuit by skipping one facet and inserting an
 * additional edge.
 ******************************************************************************/
TRACE_FN bool DislocationTracer::tryInsertOneCircuitEdge(
  InterfaceMesh::Edge*& edge0, InterfaceMesh::Edge*& edge1, bool isPrimarySegment)
{
  OVITO_ASSERT(edge0 != edge1->oppositeEdge());

  InterfaceMesh::Face* facet = edge1->face();
  if (facet->circuit != nullptr)
    return false;

  InterfaceMesh::Edge* insertEdge1 = edge1->prevFaceEdge()->oppositeEdge();
  if (insertEdge1->circuit != nullptr)
    return false;

  InterfaceMesh::Edge* insertEdge2 = edge1->nextFaceEdge()->oppositeEdge();
  if (insertEdge2->circuit != nullptr)
    return false;

  OVITO_ASSERT(insertEdge1->nextCircuitEdge == nullptr);
  OVITO_ASSERT(insertEdge2->nextCircuitEdge == nullptr);
  BurgersCircuit* circuit = edge0->circuit;
  insertEdge1->nextCircuitEdge = insertEdge2;
  insertEdge2->nextCircuitEdge = edge1->nextCircuitEdge;
  edge0->nextCircuitEdge = insertEdge1;
  if (edge0 == circuit->lastEdge) {
    circuit->firstEdge = insertEdge1;
  } else if (edge1 == circuit->lastEdge) {
    circuit->lastEdge = insertEdge2;
  }
  insertEdge1->circuit = circuit;
  insertEdge2->circuit = circuit;
  circuit->edgeCount++;

  // Check Burgers circuit.
  OVITO_ASSERT(circuit->countEdges() == circuit->edgeCount);

  facet->circuit = circuit;
  if (isPrimarySegment)
    facet->setFlag(1);

  return true;
}

/******************************************************************************
 * Appends another point to the curve at one end of a dislocation segment.
 ******************************************************************************/
TRACE_FN void DislocationTracer::appendLinePoint(DislocationNode& node)
{
  DislocationSegment& segment = *node.segment;
  OVITO_ASSERT(!segment.line.empty());

  // Get size of dislocation core.
  int coreSize = node.circuit->edgeCount;

  // Make sure the line is not wrapped at periodic boundaries.
  const Point3& lastPoint = node.isForwardNode() ? segment.line.back() : segment.line.front();
  Point3 newPoint = lastPoint + cell().wrapVector(node.circuit->calculateCenter() - lastPoint);

  if (node.isForwardNode()) {
    // Add a new point to end the line.
    segment.line.push_back(newPoint);
    segment.coreSize.push_back(coreSize);
  } else {
    // Add a new point to start the line.
    segment.line.push_front(newPoint);
    segment.coreSize.push_front(coreSize);
  }
  node.circuit->numPreliminaryPoints++;
}

/******************************************************************************
 * Determines whether two Burgers circuits intersect.
 ******************************************************************************/
TRACE_FN void DislocationTracer::circuitCircuitIntersection(
  InterfaceMesh::Edge* circuitAEdge1,
  InterfaceMesh::Edge* circuitAEdge2,
  InterfaceMesh::Edge* circuitBEdge1,
  InterfaceMesh::Edge* circuitBEdge2,
  int& goingOutside,
  int& goingInside)
{
  OVITO_ASSERT(circuitAEdge2->vertex1() == circuitBEdge2->vertex1());
  OVITO_ASSERT(circuitAEdge1->vertex2() == circuitBEdge2->vertex1());
  OVITO_ASSERT(circuitBEdge1->vertex2() == circuitBEdge2->vertex1());

  // Iterate over interior facet edges.
  InterfaceMesh::Edge* edge = circuitBEdge2;
  bool contour1inside = false;
  bool contour2inside = false;
  for (;;) {
    InterfaceMesh::Edge* oppositeEdge = edge->oppositeEdge();
    if (oppositeEdge == circuitBEdge1)
      break;
    if (edge != circuitBEdge2) {
      if (oppositeEdge == circuitAEdge1)
        contour1inside = true;
      if (edge == circuitAEdge2)
        contour2inside = true;
    }
    edge = oppositeEdge->nextFaceEdge();
    OVITO_ASSERT(edge->vertex1() == circuitBEdge2->vertex1());
    OVITO_ASSERT(edge != circuitBEdge2);
  }
  OVITO_ASSERT(circuitAEdge2 != circuitBEdge2 || contour2inside == false);

  // Iterate over exterior facet edges.
  bool contour1outside = false;
  bool contour2outside = false;
  edge = circuitBEdge1;
  for (;;) {
    InterfaceMesh::Edge* nextEdge = edge->nextFaceEdge();
    if (nextEdge == circuitBEdge2)
      break;
    InterfaceMesh::Edge* oppositeEdge = nextEdge->oppositeEdge();
    OVITO_ASSERT(oppositeEdge->vertex2() == circuitBEdge2->vertex1());
    edge = oppositeEdge;
    if (edge == circuitAEdge1)
      contour1outside = true;
    if (nextEdge == circuitAEdge2)
      contour2outside = true;
  }

  OVITO_ASSERT(contour1outside == false || contour1inside == false);
  OVITO_ASSERT(contour2outside == false || contour2inside == false);

  if (contour2outside == true && contour1outside == false) {
    goingOutside += 1;
  } else if (contour2inside == true && contour1inside == false) {
    goingInside += 1;
  }
}

/******************************************************************************
 * Look for dislocation segments whose circuits touch each other.
 ******************************************************************************/
TRACE_FN size_t DislocationTracer::joinSegments(int maxCircuitLength)
{
  // First iteration over all dangling circuits.
  // Try to create secondary dislocation segments in the adjacent regions of the
  // interface mesh.
  for (size_t nodeIndex = 0; nodeIndex < danglingNodes().size(); nodeIndex++) {
    DislocationNode* node = danglingNodes()[nodeIndex];
    BurgersCircuit* circuit = node->circuit;
    OVITO_ASSERT(circuit->isDangling);

    // Go around the circuit to find an unvisited region on the interface mesh.
    InterfaceMesh::Edge* edge = circuit->firstEdge;
    do {
      OVITO_ASSERT(edge->circuit == circuit);
      BurgersCircuit* oppositeCircuit = edge->oppositeEdge()->circuit;
      if (oppositeCircuit == nullptr) {
        OVITO_ASSERT(edge->oppositeEdge()->nextCircuitEdge == nullptr);

        // Try to create a new circuit inside the unvisited region.
        createSecondarySegment(edge, circuit, maxCircuitLength);

        // Skip edges to the end of the unvisited interval.
        while (edge->oppositeEdge()->circuit == nullptr && edge != circuit->firstEdge)
          edge = edge->nextCircuitEdge;
      } else
        edge = edge->nextCircuitEdge;
    } while (edge != circuit->firstEdge);
  }

  // Second pass over all dangling nodes.
  // Mark circuits that are completely blocked by other circuits.
  // They are candidates for the formation of junctions.
  for (DislocationNode* node : danglingNodes()) {
    BurgersCircuit* circuit = node->circuit;
    OVITO_ASSERT(circuit->isDangling);

    // Go around the circuit to see whether it is completely surrounded by other circuits.
    // Put it into one ring with the adjacent circuits.
    circuit->isCompletelyBlocked = true;
    InterfaceMesh::Edge* edge = circuit->firstEdge;
    do {
      OVITO_ASSERT(edge->circuit == circuit);
      BurgersCircuit* adjacentCircuit = edge->oppositeEdge()->circuit;
      if (adjacentCircuit == nullptr) {
        // Found a section of the circuit, which is not blocked
        // by some other circuit.
        circuit->isCompletelyBlocked = false;
        break;
      } else if (adjacentCircuit != circuit) {
        OVITO_ASSERT(adjacentCircuit->isDangling);
        DislocationNode* adjacentNode = adjacentCircuit->dislocationNode;
        if (node->formsJunctionWith(adjacentNode) == false) {
          node->connectNodes(adjacentNode);
        }
      }
      edge = edge->nextCircuitEdge;
    } while (edge != circuit->firstEdge);
  }

  // Count number of created dislocation junctions.
  size_t numJunctions = 0;

  // Actually create junctions for completely blocked circuits.
  for (DislocationNode* node : danglingNodes()) {
    BurgersCircuit* circuit = node->circuit;

    // Skip circuits which have already become part of a junction.
    if (circuit->isDangling == false)
      continue;
    // Skip dangling circuits, which are not completely blocked by other circuits;
    if (!circuit->isCompletelyBlocked) {
      node->dissolveJunction();
      continue;
    }
    // Junctions must consist of at least two dislocation segments.
    if (node->junctionRing == node)
      continue;

    OVITO_ASSERT(node->segment->replacedWith == nullptr);

    // Compute center of mass of junction node.
    Vector3 centerOfMassVector = Vector3::Zero();
    Point3 basePoint = node->position();
    int armCount = 1;
    bool allCircuitsCompletelyBlocked = true;
    DislocationNode* armNode = node->junctionRing;
    while (armNode != node) {
      OVITO_ASSERT(armNode->segment->replacedWith == nullptr);
      OVITO_ASSERT(armNode->circuit->isDangling);
      if (armNode->circuit->isCompletelyBlocked == false) {
        allCircuitsCompletelyBlocked = false;
        break;
      }
      armCount++;
      centerOfMassVector += cell().wrapVector(armNode->position() - basePoint);
      armNode = armNode->junctionRing;
    }

    // All circuits of the junction must be fully blocked by other circuits.
    if (!allCircuitsCompletelyBlocked) {
      node->dissolveJunction();
      continue;
    }

    // Junctions must consist of at least two dislocation segments.
    OVITO_ASSERT(armCount >= 2);

    // Only create a real junction for three or more segments.
    if (armCount >= 3) {
      Point3 centerOfMass = basePoint + centerOfMassVector / armCount;

      // Iterate over all arms of the new junction.
      armNode = node;
      do {
        // Mark this node as no longer dangling.
        armNode->circuit->isDangling = false;
        OVITO_ASSERT(armNode != armNode->junctionRing);

        // Extend arm to junction's exact center point.
        Array<Point3>& line = armNode->segment->line;
        if (armNode->isForwardNode()) {
          line.push_back(line.back() + cell().wrapVector(centerOfMass - line.back()));
          armNode->segment->coreSize.push_back(armNode->segment->coreSize.back());
        } else {
          line.push_front(line.front() + cell().wrapVector(centerOfMass - line.front()));
          armNode->segment->coreSize.push_front(armNode->segment->coreSize.front());
        }
        armNode->circuit->numPreliminaryPoints = 0;
        armNode = armNode->junctionRing;
      } while (armNode != node);
      numJunctions++;
    } else {
      // For a two-armed junction, just merge the two segments into one.
      DislocationNode* node1 = node;
      DislocationNode* node2 = node->junctionRing;
      OVITO_ASSERT(node1 != node2);
      OVITO_ASSERT(node2->junctionRing == node1);
      OVITO_ASSERT(node1->junctionRing == node2);

      BurgersCircuit* circuit1 = node1->circuit;
      BurgersCircuit* circuit2 = node2->circuit;
      circuit1->isDangling = false;
      circuit2->isDangling = false;
      circuit1->numPreliminaryPoints = 0;
      circuit2->numPreliminaryPoints = 0;

      // Check if this is a closed dislocation loop.
      if (node1->oppositeNode == node2) {
        OVITO_ASSERT(node1->segment == node2->segment);
        DislocationSegment* loop = node1->segment;
        OVITO_ASSERT(loop->isClosedLoop());

        // Make both ends of the segment coincide by adding an extra point if necessary.
        if (!cell()
               .wrapVector(node1->position() - node2->position())
               .isZero(CA_ATOM_VECTOR_EPSILON)) {
          loop->line.push_back(
            loop->line.back() + cell().wrapVector(loop->line.front() - loop->line.back()));
          OVITO_ASSERT(cell()
                         .wrapVector(node1->position() - node2->position())
                         .isZero(CA_ATOM_VECTOR_EPSILON));
          loop->coreSize.push_back(loop->coreSize.back());
        }

        // Loop segment should not be degenerate.
        OVITO_ASSERT(loop->line.size() >= 3);
      } else {
        // If not a closed loop, merge the two segments into a single line.

        OVITO_ASSERT(node1->segment != node2->segment);

        DislocationNode* farEnd1 = node1->oppositeNode;
        DislocationNode* farEnd2 = node2->oppositeNode;
        DislocationSegment* segment1 = node1->segment;
        DislocationSegment* segment2 = node2->segment;
        if (node1->isBackwardNode()) {
          segment1->nodes[1] = farEnd2;
          Vector3 shiftVector;
          if (node2->isBackwardNode()) {
            shiftVector = calculateShiftVector(segment1->line.front(), segment2->line.front());
            segment1->line.insert(
              segment1->line.begin(), segment2->line.rbegin(), segment2->line.rend() - 1);
            segment1->coreSize.insert(
              segment1->coreSize.begin(),
              segment2->coreSize.rbegin(),
              segment2->coreSize.rend() - 1);
          } else {
            shiftVector = calculateShiftVector(segment1->line.front(), segment2->line.back());
            segment1->line.insert(
              segment1->line.begin(), segment2->line.begin(), segment2->line.end() - 1);
            segment1->coreSize.insert(
              segment1->coreSize.begin(), segment2->coreSize.begin(), segment2->coreSize.end() - 1);
          }
          if (shiftVector != Vector3::Zero()) {
            for (auto p = segment1->line.begin();
                 p != segment1->line.begin() + segment2->line.size() - 1;
                 ++p)
              *p -= shiftVector;
          }
        } else {
          segment1->nodes[0] = farEnd2;
          Vector3 shiftVector;
          if (node2->isBackwardNode()) {
            shiftVector = calculateShiftVector(segment1->line.back(), segment2->line.front());
            segment1->line.insert(
              segment1->line.end(), segment2->line.begin() + 1, segment2->line.end());
            segment1->coreSize.insert(
              segment1->coreSize.end(), segment2->coreSize.begin() + 1, segment2->coreSize.end());
          } else {
            shiftVector = calculateShiftVector(segment1->line.back(), segment2->line.back());
            segment1->line.insert(
              segment1->line.end(), segment2->line.rbegin() + 1, segment2->line.rend());
            segment1->coreSize.insert(
              segment1->coreSize.end(), segment2->coreSize.rbegin() + 1, segment2->coreSize.rend());
          }
          if (shiftVector != Vector3::Zero()) {
            for (auto p = segment1->line.end() - segment2->line.size() + 1;
                 p != segment1->line.end();
                 ++p)
              *p -= shiftVector;
          }
        }
        farEnd2->segment = segment1;
        farEnd2->oppositeNode = farEnd1;
        farEnd1->oppositeNode = farEnd2;
        node1->oppositeNode = node2;
        node2->oppositeNode = node1;
        segment2->replacedWith = segment1;
        network()->discardSegment(segment2);
      }
    }
  }

  // Clean up list of dangling nodes. Remove joined nodes.
  int retained = 0;
  for (auto* node : _danglingNodes)
    if (node->isDangling())
      _danglingNodes[retained++] = node;
  _danglingNodes.count = retained;

  return numJunctions;
}

/******************************************************************************
 * Creates a new dislocation segment at an incomplete junction.
 ******************************************************************************/
TRACE_FN void DislocationTracer::createSecondarySegment(
  InterfaceMesh::Edge* firstEdge, BurgersCircuit* outerCircuit, int maxCircuitLength)
{
  OVITO_ASSERT(firstEdge->circuit == outerCircuit);

  // Create circuit along the border of the hole.
  int edgeCount = 1;
  Vector3 burgersVector = Vector3::Zero();
  Vector3 edgeSum = Vector3::Zero();
  Cluster* baseCluster = nullptr;
  Matrix3 frankRotation = Matrix3::Identity();
  int numCircuits = 1;
  InterfaceMesh::Edge* circuitStart = firstEdge->oppositeEdge();
  InterfaceMesh::Edge* circuitEnd = circuitStart;
  InterfaceMesh::Edge* edge = circuitStart;
  for (;;) {
    for (;;) {
      OVITO_ASSERT(edge->circuit == nullptr);
      InterfaceMesh::Edge* oppositeEdge = edge->oppositeEdge();
      InterfaceMesh::Face* oppositeFacet = oppositeEdge->face();
      InterfaceMesh::Edge* nextEdge = oppositeEdge->prevFaceEdge();
      OVITO_ASSERT(nextEdge->vertex2() == oppositeEdge->vertex1());
      OVITO_ASSERT(nextEdge->vertex2() == edge->vertex2());
      if (nextEdge->circuit != nullptr) {
        if (nextEdge->circuit != outerCircuit) {
          outerCircuit = nextEdge->circuit;
          numCircuits++;
        }
        edge = nextEdge->oppositeEdge();
        break;
      }
      edge = nextEdge;
    }

    circuitEnd->nextCircuitEdge = edge;
    edgeSum += edge->physicalVector;
    burgersVector += frankRotation * edge->clusterVector;
    if (!baseCluster)
      baseCluster = edge->clusterTransition->cluster1;
    if (!edge->clusterTransition->isSelfTransition())
      frankRotation = frankRotation * edge->clusterTransition->reverse->tm;
    if (edge == circuitStart)
      break;
    circuitEnd = edge;
    edgeCount++;

    if (edgeCount > maxCircuitLength)
      break;
  }

  // Create secondary segment only for dislocations (b != 0) and small enough dislocation cores.
  if (
    numCircuits == 1 || edgeCount > maxCircuitLength ||
    burgersVector.isZero(CA_LATTICE_VECTOR_EPSILON) ||
    edgeSum.isZero(CA_ATOM_VECTOR_EPSILON) == false ||
    !frankRotation.equals(Matrix3::Identity(), CA_TRANSITION_MATRIX_EPSILON)) {

    // Discard unused circuit.
    edge = circuitStart;
    for (;;) {
      OVITO_ASSERT(edge->circuit == nullptr);
      InterfaceMesh::Edge* nextEdge = edge->nextCircuitEdge;
      edge->nextCircuitEdge = nullptr;
      if (edge == circuitEnd)
        break;
      edge = nextEdge;
    }
    return;
  }
  OVITO_ASSERT(circuitStart != circuitEnd);

  // Create forward circuit.
  BurgersCircuit* forwardCircuit = allocateCircuit();
  forwardCircuit->firstEdge = circuitStart;
  forwardCircuit->lastEdge = circuitEnd;
  forwardCircuit->edgeCount = edgeCount;
  edge = circuitStart;
  do {
    OVITO_ASSERT(edge->circuit == nullptr);
    edge->circuit = forwardCircuit;
    edge = edge->nextCircuitEdge;
  } while (edge != circuitStart);
  OVITO_ASSERT(forwardCircuit->countEdges() == forwardCircuit->edgeCount);

  // Do all the rest.
  createAndTraceSegment(
    ClusterVector(burgersVector, baseCluster), forwardCircuit, maxCircuitLength);
}
#undef OVITO_ASSERT
struct InputView {
  const VertexIn* vertices;
  const EdgeIn* edges;
  const ClusterIn* clusters;
  const TransitionIn* transitions;
  Frame cell;
  int nv, ne, nf, nc, nt, trial, stretch, lattice;
};
struct OutputView {
  int status, nseg, npoints;
  SegmentOut* segments;
  LinePoint* points;
};
template <class T>
TRACE_FN Array<T> makeArray(int n)
{
  return {allocate<T>(n), n, n};
}
template <class T>
TRACE_FN T* lookup(const Array<T>& a, int i)
{
  return i < 0 ? nullptr : a.data + i;
}
TRACE_FN inline void sweepFrame(InputView in, unsigned char* mem, size_t bytes, OutputView* out)
{
  active = {mem, bytes, 0, &out->status};
  out->status = 2;
  auto* tr = allocate<DislocationTracer>();
  tr->_rng.seed();
  tr->_maxBurgersCircuitSize = in.trial;
  if (in.stretch > INT_MAX - in.trial - 1)
    fail(2);
  tr->_maxExtendedBurgersCircuitSize = in.trial + in.stretch;
  tr->simcell.h = mat(in.cell.h);
  tr->simcell.inv = mat(in.cell.inv);
  for (int i = 0; i < 3; ++i)
    tr->simcell.pbc[i] = in.cell.periodic[i];
  auto& mesh = tr->mesh();
  mesh.verts = makeArray<InterfaceMesh::Vertex>(in.nv);
  mesh.halfEdges = makeArray<InterfaceMesh::Edge>(in.ne);
  mesh.facets = makeArray<InterfaceMesh::Face>(in.nf);
  auto clusters = makeArray<Cluster>(in.nc);
  auto transitions = makeArray<ClusterTransition>(in.nt);
  for (int i = 0; i < in.nc; ++i) {
    auto& c = in.clusters[i];
    clusters[i] = {c.id, c.structure, lookup(transitions, c.first)};
  }
  for (int i = 0; i < in.nt; ++i) {
    auto& t = in.transitions[i];
    transitions[i] = {
      mat(t.tm),
      lookup(clusters, t.c1),
      lookup(clusters, t.c2),
      lookup(transitions, t.reverse),
      lookup(transitions, t.next),
      t.distance};
  }
  for (int i = 0; i < in.nv; ++i) {
    auto& v = mesh.verts[i];
    v._pos = vec(in.vertices[i].pos);
    v._edges = lookup(mesh.halfEdges, in.vertices[i].edge);
  }
  for (int i = 0; i < in.ne; ++i) {
    auto& e = mesh.halfEdges[i];
    const auto& s = in.edges[i];
    e.physicalVector = vec(s.physical);
    e.clusterVector = vec(s.ideal);
    e.clusterTransition = lookup(transitions, s.transition);
    e._vertex2 = lookup(mesh.verts, s.target);
    e._face = lookup(mesh.facets, s.face);
    e._oppositeEdge = lookup(mesh.halfEdges, s.opposite);
    e._nextFaceEdge = lookup(mesh.halfEdges, s.nextFace);
    e._prevFaceEdge = lookup(mesh.halfEdges, s.prevFace);
    e._nextVertexEdge = lookup(mesh.halfEdges, s.nextVertex);
  }
  tr->searchBuffer = allocate<BurgersCircuitSearchStruct>(in.nv);
  if (!tr->traceDislocationSegments())
    fail(2);
  tr->finishDislocationSegments(in.lattice);
  auto& segments = tr->result.items;
  out->nseg = segments.size();
  out->npoints = 0;
  out->segments = allocate<SegmentOut>(out->nseg);
  for (int i = 0; i < out->nseg; ++i) {
    auto* s = segments[i];
    auto& row = out->segments[i];
    row.cluster = int(s->burgersVector.cluster() - clusters.data);
    row.burgers = wire(s->burgersVector.localVec());
    row.begin = out->npoints;
    row.count = s->line.size();
    if (row.count < 2 || row.count > INT_MAX - out->npoints || row.count != s->coreSize.size())
      fail(2);
    out->npoints += row.count;
    for (int j = 0; j < 2; ++j) {
      auto* r = s->nodes[j]->junctionRing;
      row.ring[j] = 2 * r->segment->id + (r->isForwardNode() ? 0 : 1);
    }
  }
  out->points = allocate<LinePoint>(out->npoints);
  for (int i = 0; i < out->nseg; ++i) {
    auto* s = segments[i];
    for (int j = 0; j < s->line.size(); ++j)
      out->points[out->segments[i].begin + j] = {wire(s->line[j]), s->coreSize[j]};
  }
  out->status = 0;
}
inline InputView view(const HostInput& in)
{
  return {
    in.vertices.data(),
    in.edges.data(),
    in.clusters.data(),
    in.transitions.data(),
    in.cell,
    int(in.vertices.size()),
    int(in.edges.size()),
    in.faces,
    int(in.clusters.size()),
    int(in.transitions.size()),
    in.trial,
    in.stretch,
    in.lattice};
}
inline size_t initialBytes(const InputView& in)
{
  return (1u << 20) +
         size_t(in.nv) * (sizeof(InterfaceMesh::Vertex) + sizeof(BurgersCircuitSearchStruct)) +
         size_t(in.ne) * sizeof(InterfaceMesh::Edge) + size_t(in.nf) * sizeof(InterfaceMesh::Face) +
         size_t(in.nc) * sizeof(Cluster) + size_t(in.nt) * sizeof(ClusterTransition);
}
} // namespace native_trace

namespace native_trace
{
namespace
{

__global__ void traceBurgersCircuits(InputView in, unsigned char* arena, size_t n, OutputView* out)
{
  sweepFrame(in, arena, n, out);
}
} // namespace
Result trace(const HostInput& frame)
{
  compact_dxa::DeviceArray<VertexIn> verts(frame.vertices);
  compact_dxa::DeviceArray<EdgeIn> edges(frame.edges);
  compact_dxa::DeviceArray<ClusterIn> clusters(frame.clusters);
  compact_dxa::DeviceArray<TransitionIn> trans(frame.transitions);
  compact_dxa::DeviceArray<OutputView> output(1);
  auto in = view(frame);
  in.vertices = verts.data();
  in.edges = edges.data();
  in.clusters = clusters.data();
  in.transitions = trans.data();
  size_t bytes = initialBytes(in);
  for (;;) {
    compact_dxa::DeviceArray<unsigned char> arena(bytes);
    traceBurgersCircuits<<<1, 1>>>(in, arena.data(), bytes, output.data());
    CHECK(gpuGetLastError());
    OutputView out;
    CHECK(gpuMemcpy(&out, output.data(), sizeof(out), gpuMemcpyDeviceToHost));
    if (out.status == 1 && bytes <= SIZE_MAX / 2) {
      bytes *= 2;
      continue;
    }
    if (out.status)
      PRINT_INPUT_ERROR("DXA CUDA trace invalid circuit or line state");
    Result result;
    result.segments.resize(out.nseg);
    result.points.resize(out.npoints);
    if (out.nseg)
      CHECK(gpuMemcpy(
        result.segments.data(),
        out.segments,
        size_t(out.nseg) * sizeof(SegmentOut),
        gpuMemcpyDeviceToHost));
    if (out.npoints)
      CHECK(gpuMemcpy(
        result.points.data(),
        out.points,
        size_t(out.npoints) * sizeof(LinePoint),
        gpuMemcpyDeviceToHost));
    return result;
  }
}
} // namespace native_trace
