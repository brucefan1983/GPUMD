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
Nonbonded and bonded forces for fixed molecular topologies.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/ewald.cuh"
#include "force/ewald_partition.cuh"
#include "force/pppm_partition.cuh"
#include "input.cuh"
#include "model/atom.cuh"
#include "molecular.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace
{
template <typename T>
void upload(const std::vector<T>& source, GPU_Vector<T>& target)
{
  target.resize(source.size());
  target.copy_from_host(source.data());
}

template <typename T>
void reserve(GPU_Vector<T>& buffer, size_t count)
{
  if (count > buffer.size())
    buffer.resize(count + count / 10);
}

struct Special {
  int partner;
  float lj, coulomb;
};

struct Bond {
  int partner, type;
};

struct Range {
  int begin, end;
};

struct Row {
  Range special, bonds, angles, proper, improper;
};

struct Counts {
  int special, bonds, angles, proper, improper, extra;
};

struct Tables {
  Row* rows;
  Special* special;
  Bond* bonds;
  MolecularAngle* angles;
  MolecularDihedral *proper, *improper;
  int* types;
  float* charges;
};

struct Topology {
  GPU_Vector<Row> rows;
  GPU_Vector<Special> special;
  GPU_Vector<Bond> bonds;
  GPU_Vector<MolecularAngle> angles;
  GPU_Vector<MolecularDihedral> proper, improper;
  GPU_Vector<int> types;
  GPU_Vector<float> charges;
  Counts count{};

  Tables view()
  {
    return {
      rows.data(),
      special.data(),
      bonds.data(),
      angles.data(),
      proper.data(),
      improper.data(),
      types.data(),
      charges.data()};
  }

  void allocate(int owned, int total, Counts sizes, bool charged)
  {
    count = sizes;
    reserve(rows, owned);
    reserve(special, sizes.special);
    reserve(bonds, sizes.bonds);
    reserve(angles, sizes.angles);
    reserve(proper, sizes.proper);
    reserve(improper, sizes.improper);
    reserve(types, total);
    if (charged)
      reserve(charges, total);
  }
};

struct Parameters {
  GPU_Vector<float> c6, c12, bond_k, bond_r0, angle_k, theta0, pi_minus_theta0;
  GPU_Vector<MolecularDihedralType> proper;
  GPU_Vector<MolecularImproperType> improper;

  void initialize(const MolecularInput& input)
  {
    upload(input.c6_, c6);
    upload(input.c12_, c12);
    upload(input.bond_k_, bond_k);
    upload(input.bond_r0_, bond_r0);
    upload(input.angle_k_, angle_k);
    upload(input.angle_theta0_, theta0);
    upload(input.angle_pi_minus_theta0_, pi_minus_theta0);
    upload(input.dihedral_types_, proper);
    upload(input.improper_types_, improper);
  }
};

Range range(const std::vector<int>& offsets, size_t i)
{
  return offsets.empty() ? Range{} : Range{offsets[i], offsets[i + 1]};
}

template <typename T>
void expand(
  const std::vector<T>& terms, const std::vector<int>& indices, int divisor, GPU_Vector<T>& out)
{
  std::vector<T> entries;
  entries.reserve(indices.size());
  for (int index : indices)
    entries.push_back(terms[index / divisor]);
  upload(entries, out);
}

void initialize_topology(const MolecularInput& input, Topology& t, bool charged)
{
  upload(input.types_, t.types);
  if (charged)
    upload(input.charges_, t.charges);
  std::vector<Row> rows(input.types_.size());
  for (size_t i = 0; i < rows.size(); ++i)
    rows[i] = {
      range(input.offsets_, i),
      range(input.bond_offsets_, i),
      range(input.angle_offsets_, i),
      range(input.dihedral_offsets_, i),
      range(input.improper_offsets_, i)};
  upload(rows, t.rows);
  std::vector<Special> special(input.partners_.size());
  for (size_t i = 0; i < special.size(); ++i)
    special[i] = {input.partners_[i], input.lj_weights_[i], input.coulomb_weights_[i]};
  upload(special, t.special);
  std::vector<Bond> bonds(input.bond_partners_.size());
  for (size_t i = 0; i < bonds.size(); ++i)
    bonds[i] = {input.bond_partners_[i], input.bond_types_[i]};
  upload(bonds, t.bonds);
  expand(input.angles_, input.angle_indices_, 1, t.angles);
  expand(input.dihedrals_, input.dihedral_indices_, 4, t.proper);
  expand(input.impropers_, input.improper_indices_, 4, t.improper);
  t.count = {
    int(t.special.size()),
    int(t.bonds.size()),
    int(t.angles.size()),
    int(t.proper.size()),
    int(t.improper.size()),
    0};
}

__global__ void index_atoms(int local, PartitionLayout layout, const int* order, int* index)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < local)
    index[order[layout.source_index(i)]] = i;
}

struct Mapping {
  int local;
  int* index;
  int* extra;
  Counts* count;

  __device__ void require(int id) const
  {
    if (atomicCAS(index + id, -1, -2) == -1) {
      const int slot = atomicAdd(&count->extra, 1);
      extra[slot] = id;
      atomicExch(index + id, local + slot);
    }
  }
};

__device__ Range allocate_range(Range source, int* total)
{
  const int n = source.end - source.begin;
  const int start = n ? atomicAdd(total, n) : 0;
  return {start, start + n};
}

__device__ void require_dihedrals(Mapping map, Range r, const MolecularDihedral* terms)
{
  for (int j = r.begin; j < r.end; ++j)
    for (int k = 0; k < 4; ++k)
      map.require(terms[j].atoms_[k]);
}

__global__ void plan_topology(int owned, const int* ids, Tables src, Mapping map, Row* rows)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned)
    return;

  const Row r = src.rows[ids[i]];
  rows[i] = {
    allocate_range(r.special, &map.count->special),
    allocate_range(r.bonds, &map.count->bonds),
    allocate_range(r.angles, &map.count->angles),
    allocate_range(r.proper, &map.count->proper),
    allocate_range(r.improper, &map.count->improper)};
  for (int j = r.special.begin; j < r.special.end; ++j)
    map.require(src.special[j].partner);
  for (int j = r.bonds.begin; j < r.bonds.end; ++j)
    map.require(src.bonds[j].partner);
  for (int j = r.angles.begin; j < r.angles.end; ++j) {
    const auto a = src.angles[j];
    map.require(a.first_);
    map.require(a.center_);
    map.require(a.last_);
  }
  require_dihedrals(map, r.proper, src.proper);
  require_dihedrals(map, r.improper, src.improper);
}

__device__ void map_dihedrals(
  const int* index, Range from, const MolecularDihedral* src, Range to, MolecularDihedral* dst)
{
  for (int j = from.begin; j < from.end; ++j) {
    MolecularDihedral term = src[j];
    for (int k = 0; k < 4; ++k)
      term.atoms_[k] = index[term.atoms_[k]];
    dst[to.begin + (j - from.begin)] = term;
  }
}

__global__ void map_topology(
  int owned,
  int local,
  int total,
  PartitionLayout layout,
  const int* order,
  const int* extra,
  const int* index,
  Tables src,
  Tables dst)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  const int id = i < local ? order[layout.source_index(i)] : extra[i - local];
  dst.types[i] = src.types[id];
  if (src.charges)
    dst.charges[i] = src.charges[id];
  if (i >= owned)
    return;
  const Row r = src.rows[id], s = dst.rows[i];
  for (int j = r.special.begin; j < r.special.end; ++j) {
    const auto p = src.special[j];
    dst.special[s.special.begin + (j - r.special.begin)] = {index[p.partner], p.lj, p.coulomb};
  }
  for (int j = r.bonds.begin; j < r.bonds.end; ++j) {
    const auto b = src.bonds[j];
    dst.bonds[s.bonds.begin + (j - r.bonds.begin)] = {index[b.partner], b.type};
  }
  for (int j = r.angles.begin; j < r.angles.end; ++j) {
    const auto a = src.angles[j];
    dst.angles[s.angles.begin + (j - r.angles.begin)] = {
      index[a.first_], index[a.center_], index[a.last_], a.type_};
  }
  map_dihedrals(index, r.proper, src.proper, s.proper, dst.proper);
  map_dihedrals(index, r.improper, src.improper, s.improper, dst.improper);
}

template <typename T>
void send(int device, GPU_Vector<T>& target, const GPU_Vector<T>& source, int n)
{
  if (n)
    CHECK(gpuMemcpyPeerAsync(target.data(), device, source.data(), 0, sizeof(T) * n, 0));
}

__global__ void
gather_extra(size_t n, size_t count, const int* ids, const double* position, double* packed)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    for (size_t d = 0; d < 3; ++d)
      packed[i + count * d] = position[ids[i] + n * d];
}

__global__ void extend_positions(
  size_t local,
  size_t total,
  size_t stride,
  const double* position,
  const double* packed,
  double* extended)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total)
    for (size_t d = 0; d < 3; ++d)
      extended[i + total * d] =
        i < local ? position[i + stride * d] : packed[i - local + (total - local) * d];
}

int blocks(int n) { return (n - 1) / 128 + 1; }

struct LocalData {
  Topology topology;
  GPU_Vector<float> derivative;
  GPU_Vector<int> extra_ids;
  GPU_Vector<double> packed, received, extended;

  void gather(PartitionData& d, const AtomArrays& global)
  {
    const int count = topology.count.extra;
    if (!count)
      return;
    gather_extra<<<blocks(count), 128, 0, d.transfer>>>(
      global.type.size(), count, extra_ids.data(), global.position.data(), packed.data());
    GPU_CHECK_KERNEL
    if (d.device) {
      d.wait_local();
      d.send(received.data(), packed.data(), 3 * sizeof(double) * count);
    }
  }

  const double* positions(const LocalPartition& part, int device, size_t& stride)
  {
    const int count = topology.count.extra;
    const auto* position = part.atoms.position.data();
    if (!count)
      return position;
    const int local = part.layout.num_local();
    extend_positions<<<blocks(local + count), 128, 0, part.stream>>>(
      local,
      local + count,
      stride,
      position,
      device ? received.data() : packed.data(),
      extended.data());
    GPU_CHECK_KERNEL
    stride = local + count;
    return extended.data();
  }
};

struct Workspace {
  Topology staging;
  GPU_Vector<int> index, extra;
  GPU_Vector<Counts> counts;
  GPU_Vector<Row> planned;
  size_t generation = 0;
  bool extras = false;

  void plan(Topology& global, const PartitionLayout& layout, const int* order, int p, Row* rows)
  {
    index.fill(-1);
    index_atoms<<<blocks(layout.num_local()), 128>>>(
      layout.num_local(), layout, order, index.data());
    GPU_CHECK_KERNEL
    const Mapping map{layout.num_local(), index.data(), extra.data(), counts.data() + p};
    plan_topology<<<blocks(layout.num_owned()), 128>>>(
      layout.num_owned(), order + layout.owned.global_offset, global.view(), map, rows);
    GPU_CHECK_KERNEL
  }

  void rebuild(Topology& global, LocalData* data, Partition::Step& step)
  {
    CHECK(gpuSetDevice(0));
    const int n = global.types.size();
    if (!counts.size()) {
      index.resize(n);
      extra.resize(n);
      planned.resize(n);
      counts.resize(step.num_partitions());
    }
    counts.fill(Counts{});
    for (int p = 0; p < step.num_partitions(); ++p) {
      const auto& layout = step.layout(p);
      if (layout.num_owned())
        plan(global, layout, step.order(), p, planned.data() + layout.owned.global_offset);
    }
    Counts sizes[Partition::max_partitions];
    counts.copy_to_host(sizes);
    counts.fill(Counts{});
    extras = false;
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      extras |= sizes[p].extra > 0;
      build(global, data[p], step.local(p), step.device(p), step.order(), p, sizes[p]);
    }
    generation = step.generation();
  }

  void build(
    Topology& global,
    LocalData& data,
    const LocalPartition& part,
    int device,
    const int* order,
    int p,
    Counts c)
  {
    CHECK(gpuSetDevice(0));
    const int owned = part.layout.num_owned(), local = part.layout.num_local();
    const bool charged = global.charges.size() > 0;
    Topology& t = device ? staging : data.topology;
    const int total = local + c.extra;
    t.allocate(owned, total, c, charged);
    if (c.extra) {
      plan(global, part.layout, order, p, t.rows.data());
      reserve(data.extra_ids, c.extra);
      data.extra_ids.copy_from_device(extra.data(), c.extra);
      reserve(data.packed, size_t(c.extra) * 3);
    } else {
      index_atoms<<<blocks(local), 128>>>(local, part.layout, order, index.data());
      GPU_CHECK_KERNEL
      t.rows.copy_from_device(planned.data() + part.layout.owned.global_offset, owned);
    }
    map_topology<<<blocks(total), 128>>>(
      owned, local, total, part.layout, order, extra.data(), index.data(), global.view(), t.view());
    GPU_CHECK_KERNEL
    if (device) {
      CHECK(gpuSetDevice(device));
      auto& dst = data.topology;
      dst.allocate(owned, total, c, charged);
      CHECK(gpuSetDevice(0));
      send(device, dst.rows, t.rows, owned);
      send(device, dst.special, t.special, c.special);
      send(device, dst.bonds, t.bonds, c.bonds);
      send(device, dst.angles, t.angles, c.angles);
      send(device, dst.proper, t.proper, c.proper);
      send(device, dst.improper, t.improper, c.improper);
      send(device, dst.types, t.types, total);
      if (charged)
        send(device, dst.charges, t.charges, total);
      CHECK(gpuSetDevice(device));
      reserve(data.received, size_t(c.extra) * 3);
    }
    if (c.extra)
      reserve(data.extended, size_t(total) * 3);
    if (charged)
      reserve(data.derivative, owned);
  }
};

struct PairSum {
  float energy_, fx_, fy_, fz_;
  float xx_, yy_, zz_, xy_, xz_, yz_;

  __device__ void add_force(const float dx, const float dy, const float dz, const float f)
  {
    fx_ += dx * f;
    fy_ += dy * f;
    fz_ += dz * f;
    const float v = -0.5f * f;
    xx_ += dx * dx * v;
    yy_ += dy * dy * v;
    zz_ += dz * dz * v;
    xy_ += dx * dy * v;
    xz_ += dx * dz * v;
    yz_ += dy * dz * v;
  }

  __device__ void
  write(const int i, const size_t N, double* potential, double* force, double* virial) const
  {
    potential[i] += energy_;
    force[i] += fx_;
    force[i + N] += fy_;
    force[i + 2 * N] += fz_;
    virial[i] += xx_;
    virial[i + N] += yy_;
    virial[i + 2 * N] += zz_;
    virial[i + 3 * N] += xy_;
    virial[i + 4 * N] += xz_;
    virial[i + 5 * N] += yz_;
    virial[i + 6 * N] += xy_;
    virial[i + 7 * N] += xz_;
    virial[i + 8 * N] += yz_;
  }
};

__device__ void add_pair(
  const float c6,
  const float c12,
  const float dx,
  const float dy,
  const float dz,
  const float r2,
  const float weight,
  PairSum& sum)
{
  if (c6 == 0.0f && c12 == 0.0f) {
    return;
  }
  const float inv2 = 1.0f / r2;
  const float inv6 = inv2 * inv2 * inv2;
  const float attraction = c6 * inv6;
  const float repulsion = c12 * inv6 * inv6;
  const float f = weight * 6.0f * (attraction - 2.0f * repulsion) * inv2;
  sum.energy_ += weight * 0.5f * (repulsion - attraction);
  sum.add_force(dx, dy, dz, f);
}

__device__ bool find_image(float a, float b, float c, float& image)
{
  const float s = a + b + c;
  image = nearbyintf(s);
  const float error = 8.0f * FLT_EPSILON * (fabsf(a) + fabsf(b) + fabsf(c));
  return fabsf(s - image) + error < 0.5f;
}

__device__ bool subtract_image(float& d, float a, float b, float c)
{
  const float scale = fmaxf(fmaxf(fabsf(d), fabsf(a)), fmaxf(fabsf(b), fabsf(c)));
  d -= a + b + c;
  return scale <= 16.0f * fabsf(d);
}

__device__ bool wrap_orthogonal(float& d, float length, float inverse_length)
{
  const float s = d * inverse_length;
  if (fabsf(s) < 0.5f - 4.0f * FLT_EPSILON) {
    return true;
  }
  float image;
  return find_image(s, 0.0f, 0.0f, image) && subtract_image(d, image * length, 0.0f, 0.0f);
}

__device__ bool apply_pair_mic(const Box& box, float& x, float& y, float& z)
{
  const float* h = box.float_h;
  if (box.is_orthogonal) {
    return wrap_orthogonal(x, h[0], h[9]) && wrap_orthogonal(y, h[4], h[13]) &&
           wrap_orthogonal(z, h[8], h[17]);
  }

  float ix, iy, iz;
  if (
    !find_image(x * h[9], y * h[10], z * h[11], ix) ||
    !find_image(x * h[12], y * h[13], z * h[14], iy) ||
    !find_image(x * h[15], y * h[16], z * h[17], iz)) {
    return false;
  }
  if (ix == 0.0f && iy == 0.0f && iz == 0.0f) {
    return true;
  }
  return subtract_image(x, h[0] * ix, h[1] * iy, h[2] * iz) &&
         subtract_image(y, h[3] * ix, h[4] * iy, h[5] * iz) &&
         subtract_image(z, h[6] * ix, h[7] * iy, h[8] * iz);
}

__device__ void apply_pair_mic(const Box& box, double& dx, double& dy, double& dz)
{
  if (box.is_orthogonal) {
    dx -= box.cpu_h[0] * nearbyint(dx * box.cpu_h[9]);
    dy -= box.cpu_h[4] * nearbyint(dy * box.cpu_h[13]);
    dz -= box.cpu_h[8] * nearbyint(dz * box.cpu_h[17]);
  } else {
    apply_mic(box, dx, dy, dz);
  }
}

__device__ void
get_pair_displacement(const Box& box, double dx, double dy, double dz, float& x, float& y, float& z)
{
  x = dx;
  y = dy;
  z = dz;
  if (!apply_pair_mic(box, x, y, z)) {
    apply_pair_mic(box, dx, dy, dz);
    x = dx;
    y = dy;
    z = dz;
  }
}

__device__ bool
inside_pair_cutoff(const Box& box, double dx, double dy, double dz, const double cutoff2)
{
  apply_pair_mic(box, dx, dy, dz);
  return dx * dx + dy * dy + dz * dz < cutoff2;
}

__device__ bool is_special(int partner, const Special* special, Range r)
{
  for (int j = r.begin; j < r.end; ++j)
    if (special[j].partner == partner)
      return true;
  return false;
}

__device__ void add_coulomb(
  float qq, float alpha, float dx, float dy, float dz, float r2, float weight, PairSum& sum)
{
  if (qq == 0.0f) {
    return;
  }
  constexpr float inv_sqrt_pi = 0.56418958355f;
  if (weight == 0.0f && r2 == 0.0f) {
    sum.energy_ -= qq * alpha * inv_sqrt_pi;
    return;
  }
  const float r = sqrtf(r2);
  const float ar = alpha * r;
  const float radial = weight == 1.0f ? erfcf(ar) : weight - erff(ar);
  const float prefactor = qq / r;
  sum.energy_ += 0.5f * prefactor * radial;
  if (weight == 0.0f && ar < 0.05f) {
    sum.add_force(
      dx, dy, dz, qq * alpha * alpha * alpha * inv_sqrt_pi * (4.0f / 3.0f - 0.8f * ar * ar));
  } else {
    sum.add_force(
      dx, dy, dz, -prefactor * (radial + 2.0f * inv_sqrt_pi * ar * expf(-ar * ar)) / r2);
  }
}

struct LocalAtoms {
  int owned;
  size_t stride, result_stride;
  const double* position;
  double *potential, *force, *virial;
};

__global__ void find_force(
  const Box box,
  LocalAtoms atoms,
  const int* NN,
  const int* NL,
  size_t neighbor_stride,
  double cutoff2,
  int num_types,
  const float* c6,
  const float* c12,
  Tables t,
  float alpha)
{
  const double* position = atoms.position;
  const size_t N = atoms.stride;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= atoms.owned)
    return;
  const int* types = t.types;
  const float* charges = t.charges;
  const Range special = t.rows[i].special;
  const double xi = position[i], yi = position[i + N], zi = position[i + 2 * N];
  const size_t row = static_cast<size_t>(types[i]) * num_types;
  const float cutoff2_float = cutoff2;
  const float inner_cutoff2 = cutoff2_float * (1.0f - 64.0f * FLT_EPSILON);
  const float outer_cutoff2 = cutoff2_float * (1.0f + 64.0f * FLT_EPSILON);
  PairSum sum = {};
  const float qi = charges ? K_C_SP * charges[i] : 0.0f;
  if (charges) {
    sum.energy_ -= qi * charges[i] * alpha * 0.56418958355f;
  }
  for (int k = 0; k < NN[i]; ++k) {
    const int j = NL[k * neighbor_stride + i];
    const double raw_x = position[j] - xi, raw_y = position[j + N] - yi,
                 raw_z = position[j + 2 * N] - zi;
    float dx, dy, dz;
    get_pair_displacement(box, raw_x, raw_y, raw_z, dx, dy, dz);
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (
      r2 <= outer_cutoff2 && !is_special(j, t.special, special) &&
      (r2 < inner_cutoff2 || inside_pair_cutoff(box, raw_x, raw_y, raw_z, cutoff2))) {
      if (charges) {
        add_coulomb(qi * charges[j], alpha, dx, dy, dz, r2, 1.0f, sum);
      }
      const size_t pair = row + types[j];
      add_pair(c6[pair], c12[pair], dx, dy, dz, r2, 1.0f, sum);
    }
  }
  for (int p = special.begin; p < special.end; ++p) {
    const Special pair_data = t.special[p];
    if (!charges && pair_data.lj == 0.0f) {
      continue;
    }
    const int j = pair_data.partner;
    float dx, dy, dz;
    get_pair_displacement(
      box, position[j] - xi, position[j + N] - yi, position[j + 2 * N] - zi, dx, dy, dz);
    const size_t pair = row + types[j];
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (charges) {
      add_coulomb(qi * charges[j], alpha, dx, dy, dz, r2, pair_data.coulomb, sum);
    }
    if (pair_data.lj != 0.0f) {
      add_pair(c6[pair], c12[pair], dx, dy, dz, r2, pair_data.lj, sum);
    }
  }

  sum.write(i, atoms.result_stride, atoms.potential, atoms.force, atoms.virial);
}

__global__ void find_bond_force(
  const Box box,
  LocalAtoms atoms,
  const Row* rows,
  const Bond* bonds,
  const float* spring_constants,
  const float* equilibrium_lengths)
{
  const double* position = atoms.position;
  const size_t N = atoms.stride;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= atoms.owned) {
    return;
  }
  const Range entries = rows[i].bonds;
  if (entries.begin == entries.end)
    return;
  const double xi = position[i], yi = position[i + N], zi = position[i + 2 * N];
  PairSum sum = {};
  for (int p = entries.begin; p < entries.end; ++p) {
    const int j = bonds[p].partner;
    const int type = bonds[p].type;
    float dx, dy, dz;
    get_pair_displacement(
      box, position[j] - xi, position[j + N] - yi, position[j + 2 * N] - zi, dx, dy, dz);
    const float r = sqrtf(dx * dx + dy * dy + dz * dz);
    const float extension = r - equilibrium_lengths[type];
    const float derivative = spring_constants[type] * extension;
    sum.energy_ += 0.25f * derivative * extension;
    if (r > 0.0f) {
      sum.add_force(dx, dy, dz, derivative / r);
    }
  }
  sum.write(i, atoms.result_stride, atoms.potential, atoms.force, atoms.virial);
}

template <typename T>
__device__ T dot(const T a[3], const T b[3])
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T>
__device__ T difference_of_products(T a, T b, T c, T d)
{
  const T cd = c * d;
  return ::fma(a, b, -cd) + ::fma(-c, d, cd);
}

__device__ void get_pair_displacement(
  const Box& box, double x, double y, double z, double& dx, double& dy, double& dz)
{
  apply_pair_mic(box, x, y, z);
  dx = x;
  dy = y;
  dz = z;
}

template <typename T>
__device__ void bond_vector(
  const Box& box, const size_t N, const double* position, int endpoint, int center, T arm[3])
{
  get_pair_displacement(
    box,
    position[endpoint] - position[center],
    position[endpoint + N] - position[center + N],
    position[endpoint + 2 * N] - position[center + 2 * N],
    arm[0],
    arm[1],
    arm[2]);
}

template <typename T>
__device__ void cross_product(const T a[3], const T b[3], T normal[3])
{
  normal[0] = difference_of_products(a[1], b[2], a[2], b[1]);
  normal[1] = difference_of_products(a[2], b[0], a[0], b[2]);
  normal[2] = difference_of_products(a[0], b[1], a[1], b[0]);
}

__device__ float recover_angle_normal(
  const Box& box,
  const size_t N,
  const double* position,
  const MolecularAngle& angle,
  float a[3],
  float b[3],
  float normal[3])
{
  double raw_a[3], raw_b[3], raw_normal[3];
  bond_vector(box, N, position, angle.first_, angle.center_, raw_a);
  bond_vector(box, N, position, angle.last_, angle.center_, raw_b);
  cross_product(raw_a, raw_b, raw_normal);
  const double scale = fmax(fabs(raw_normal[0]), fmax(fabs(raw_normal[1]), fabs(raw_normal[2])));
  for (int d = 0; d < 3; ++d) {
    a[d] = raw_a[d];
    b[d] = raw_b[d];
    normal[d] = scale == 0.0 ? 0.0f : static_cast<float>(raw_normal[d] / scale);
  }
  return static_cast<float>(scale);
}

__device__ void write_many_body(
  const int i,
  const size_t N,
  const float energy,
  const float force_sum[3],
  const float w[3][3],
  double* potential,
  double* force,
  double* virial)
{
  potential[i] += energy;
  for (int d = 0; d < 3; ++d) {
    force[i + d * N] += force_sum[d];
  }
  virial[i] += w[0][0];
  virial[i + N] += w[1][1];
  virial[i + 2 * N] += w[2][2];
  virial[i + 3 * N] += w[0][1];
  virial[i + 4 * N] += w[0][2];
  virial[i + 5 * N] += w[1][2];
  virial[i + 6 * N] += w[1][0];
  virial[i + 7 * N] += w[2][0];
  virial[i + 8 * N] += w[2][1];
}

__global__ void find_angle_force(
  const Box box,
  LocalAtoms atoms,
  const Row* rows,
  const MolecularAngle* angles,
  const float* spring_constants,
  const float* equilibrium_angles,
  const float* pi_minus_equilibrium_angles)
{
  const double* position = atoms.position;
  const size_t N = atoms.stride;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= atoms.owned) {
    return;
  }
  const Range entries = rows[i].angles;
  if (entries.begin == entries.end)
    return;
  float energy = 0.0f, force_sum[3] = {}, w[3][3] = {};
  for (int p = entries.begin; p < entries.end; ++p) {
    const MolecularAngle angle = angles[p];
    const float k = spring_constants[angle.type_];
    if (k == 0.0f) {
      continue;
    }
    const float theta0 = equilibrium_angles[angle.type_];
    const float pi_minus_theta0 = pi_minus_equilibrium_angles[angle.type_];
    float a[3], b[3], normal[3];
    bond_vector(box, N, position, angle.first_, angle.center_, a);
    bond_vector(box, N, position, angle.last_, angle.center_, b);
    cross_product(a, b, normal);
    float cross_norm = hypotf(hypotf(normal[0], normal[1]), normal[2]);
    float ab = dot(a, b);
    float scale = 1.0f;
    if (!(cross_norm > (1.0f / 128.0f) * fabsf(ab))) {
      scale = recover_angle_normal(box, N, position, angle, a, b, normal);
      cross_norm = hypotf(hypotf(normal[0], normal[1]), normal[2]);
      ab = dot(a, b);
    }
    const bool is_center = (i == angle.center_);
    if (cross_norm == 0.0f) {
      if (is_center && ab != 0.0f) {
        const float delta = ab > 0.0f ? -theta0 : pi_minus_theta0;
        energy += 0.5f * k * delta * delta;
      }
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      normal[d] /= cross_norm;
    }
    const float delta = ab >= 0.0f ? atan2f(cross_norm * scale, ab) - theta0
                                   : pi_minus_theta0 - atan2f(cross_norm * scale, -ab);
    const float derivative = k * delta;
    if (is_center) {
      energy += 0.5f * derivative * delta;
    }
    const float a2 = dot(a, a), b2 = dot(b, b);
    float local_force[3];
    for (int d = 0; d < 3; ++d) {
      const int m = (d + 1) % 3, n = (d + 2) % 3;
      const float f_first = derivative * (normal[m] * a[n] - normal[n] * a[m]) / a2;
      const float f_last = derivative * (b[m] * normal[n] - b[n] * normal[m]) / b2;
      local_force[d] = is_center ? -(f_first + f_last) : (i == angle.first_ ? f_first : f_last);
      force_sum[d] += local_force[d];
    }
    if (!is_center) {
      const float* arm = (i == angle.first_) ? a : b;
      for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
          w[row][col] += arm[row] * local_force[col];
        }
      }
    }
  }
  write_many_body(
    i, atoms.result_stride, energy, force_sum, w, atoms.potential, atoms.force, atoms.virial);
}

__device__ void half_phase_sincos(float arg, float& sine, float& cosine)
{
  sincospif(0.5f * arg, &sine, &cosine);
}

__device__ void half_phase_sincos(double arg, double& sine, double& cosine)
{
  sincospi(0.5 * arg, &sine, &cosine);
}

template <typename T>
__device__ bool dihedral_vectors(
  const Box& box,
  const size_t N,
  const double* position,
  const MolecularDihedral& term,
  const MolecularDihedralType& type,
  int role,
  T min_sine_squared,
  T a[3],
  T b[3],
  T c[3],
  T arm[3])
{
  if (min_sine_squared > 0 && type.multiplicity_ > 32) {
    return false;
  }
  bond_vector(box, N, position, term.atoms_[1], term.atoms_[0], a);
  bond_vector(box, N, position, term.atoms_[2], term.atoms_[1], b);
  bond_vector(box, N, position, term.atoms_[3], term.atoms_[2], c);
  for (int d = 0; d < 3; ++d) {
    arm[d] = (role < 2 ? T(-0.5) : T(0.5)) * b[d];
    if (role == 0) {
      arm[d] -= a[d];
    } else if (role == 3) {
      arm[d] += c[d];
    }
  }
  return true;
}

template <typename T>
__device__ bool dihedral_vectors(
  const Box& box,
  const size_t N,
  const double* position,
  const MolecularDihedral& term,
  const MolecularImproperType&,
  int role,
  T min_sine_squared,
  T a[3],
  T b[3],
  T c[3],
  T arm[3])
{
  bond_vector(box, N, position, term.atoms_[1], term.atoms_[0], a);
  T ik[3], il[3];
  bond_vector(box, N, position, term.atoms_[2], term.atoms_[0], ik);
  bond_vector(box, N, position, term.atoms_[3], term.atoms_[0], il);
  for (int d = 0; d < 3; ++d) {
    switch (role) {
      case 0:
        arm[d] = T(0);
        break;
      case 1:
        arm[d] = a[d];
        break;
      case 2:
        arm[d] = ik[d];
        break;
      default:
        arm[d] = il[d];
        break;
    }
    b[d] = ik[d] - a[d];
    c[d] = il[d] - ik[d];
  }
  if (dot(b, b) < min_sine_squared * dot(a, a) || dot(c, c) < min_sine_squared * dot(ik, ik)) {
    return false;
  }
  return true;
}

template <typename T>
__device__ bool dihedral_energy_torque(
  const MolecularDihedralType& type, int role, T phi_pi, float& energy, T& torque)
{
  T sine, cosine;
  half_phase_sincos(type.multiplicity_ * phi_pi - T(type.phase_pi_), sine, cosine);
  torque = (T(2) * sine * cosine) * type.k_ * type.multiplicity_;
  if (role == 1 || role == 2) {
    energy += type.k_ * cosine * cosine;
  }
  return true;
}

template <typename T>
__device__ bool dihedral_energy_torque(
  const MolecularImproperType& type, int role, T phi_pi, float& energy, T& torque)
{
  T delta = phi_pi - T(type.equilibrium_pi_);
  if (delta > T(1)) {
    delta -= T(2);
  } else if (delta < T(-1)) {
    delta += T(2);
  }
  if (sizeof(T) == sizeof(float) && ::fabs(delta) > T(1 - 128 * FLT_EPSILON)) {
    return false;
  }
  const T radians = delta * T(3.14159265358979323846);
  if (role == 0) {
    energy += T(0.5) * type.k_ * radians * radians;
  }
  torque = ::fabs(delta) == T(1) ? T(0) : -type.k_ * radians;
  return true;
}

template <typename T, typename Parameter>
__device__ bool add_dihedral(
  const Box& box,
  const size_t N,
  const double* position,
  const MolecularDihedral& term,
  const Parameter& type,
  int role,
  T min_sine_squared,
  float& energy,
  float force_sum[3],
  float w[3][3])
{
  T a[3], b[3], c[3], arm[3], left[3], right[3];
  if (!dihedral_vectors(box, N, position, term, type, role, min_sine_squared, a, b, c, arm)) {
    return false;
  }
  cross_product(a, b, left);
  cross_product(b, c, right);
  const T b2 = dot(b, b), l2 = dot(left, left), r2 = dot(right, right);
  if (!(l2 > min_sine_squared * dot(a, a) * b2 && r2 > min_sine_squared * dot(c, c) * b2)) {
    return false;
  }
  const T length = ::sqrt(b2), l = ::sqrt(l2), r = ::sqrt(r2);
  for (int d = 0; d < 3; ++d) {
    left[d] /= l;
    right[d] /= r;
  }
  T twist[3];
  cross_product(left, right, twist);
  const T phi_pi = ::atan2(dot(twist, b) / length, dot(left, right)) / T(3.14159265358979323846);
  T torque;
  if (!dihedral_energy_torque(type, role, phi_pi, energy, torque)) {
    return false;
  }

  const T p = dot(a, b) / b2, q = dot(c, b) / b2;
  T local_force[3];
  for (int d = 0; d < 3; ++d) {
    const T fa = -torque * (length / l) * left[d];
    const T fd = torque * (length / r) * right[d];
    const T transfer = q * fd - p * fa;
    switch (role) {
      case 0:
        local_force[d] = fa;
        break;
      case 1:
        local_force[d] = transfer - fa;
        break;
      case 2:
        local_force[d] = -transfer - fd;
        break;
      default:
        local_force[d] = fd;
        break;
    }
    force_sum[d] += local_force[d];
  }
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      w[row][col] += arm[row] * local_force[col];
    }
  }
  return true;
}

template <bool improper, typename Parameter>
__global__ void find_dihedral_force(
  const Box box,
  LocalAtoms atoms,
  const Row* rows,
  const MolecularDihedral* terms,
  const Parameter* types)
{
  const double* position = atoms.position;
  const size_t N = atoms.stride;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= atoms.owned) {
    return;
  }
  const Range entries = improper ? rows[i].improper : rows[i].proper;
  if (entries.begin == entries.end)
    return;
  float energy = 0.0f, force_sum[3] = {}, w[3][3] = {};
  for (int p = entries.begin; p < entries.end; ++p) {
    const MolecularDihedral& term = terms[p];
    const int role = i == term.atoms_[0]   ? 0
                     : i == term.atoms_[1] ? 1
                     : i == term.atoms_[2] ? 2
                                           : 3;
    const Parameter& type = types[term.type_];
    if (type.k_ == 0.0f) {
      continue;
    }
    if (!add_dihedral(
          box, N, position, term, type, role, 1.0f / (128 * 128), energy, force_sum, w)) {
      add_dihedral(box, N, position, term, type, role, 0.0, energy, force_sum, w);
    }
  }
  write_many_body(
    i, atoms.result_stride, energy, force_sum, w, atoms.potential, atoms.force, atoms.virial);
}

void check_box(const Box& box, double cutoff)
{
  const double volume = box.get_volume();
  const double heights[] = {
    volume / box.get_area(0), volume / box.get_area(1), volume / box.get_area(2)};
  if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    PRINT_INPUT_ERROR("The molecular potential requires periodic boundaries in three dimensions.");
  }
  for (const double h : heights) {
    if (!std::isfinite(h) || h <= 2.0 * cutoff) {
      PRINT_INPUT_ERROR(
        "The molecular potential requires box face heights greater than twice the cutoff.");
    }
  }
}

void compute_local(
  const LocalPartition& part,
  const Box& box,
  double cutoff,
  int num_types,
  float alpha,
  Topology& topology,
  const Parameters& par,
  const double* position,
  size_t stride)
{
  const auto& atoms = part.atoms;
  const auto& list = part.neighbors;
  const int grid = blocks(part.layout.num_owned());
  const LocalAtoms local{
    part.layout.num_owned(),
    stride,
    atoms.potential.size(),
    position,
    atoms.potential.data(),
    atoms.force.data(),
    atoms.virial.data()};
  const Tables t = topology.view();
  const Counts c = topology.count;
  find_force<<<grid, 128, 0, part.stream>>>(
    box,
    local,
    list.NN.data(),
    list.NL.data(),
    list.stride(),
    cutoff * cutoff,
    num_types,
    par.c6.data(),
    par.c12.data(),
    t,
    alpha);
  GPU_CHECK_KERNEL
  if (c.bonds) {
    find_bond_force<<<grid, 128, 0, part.stream>>>(
      box, local, t.rows, t.bonds, par.bond_k.data(), par.bond_r0.data());
    GPU_CHECK_KERNEL
  }
  if (c.angles) {
    find_angle_force<<<grid, 128, 0, part.stream>>>(
      box,
      local,
      t.rows,
      t.angles,
      par.angle_k.data(),
      par.theta0.data(),
      par.pi_minus_theta0.data());
    GPU_CHECK_KERNEL
  }
  if (c.proper) {
    find_dihedral_force<false>
      <<<grid, 128, 0, part.stream>>>(box, local, t.rows, t.proper, par.proper.data());
    GPU_CHECK_KERNEL
  }
  if (c.improper) {
    find_dihedral_force<true>
      <<<grid, 128, 0, part.stream>>>(box, local, t.rows, t.improper, par.improper.data());
    GPU_CHECK_KERNEL
  }
}
} // namespace

struct Molecular::Data {
  Topology global;
  Workspace workspace;
  std::unique_ptr<LocalData[]> local;
  Partition::Field local_charge, local_derivative;
  std::unique_ptr<Parameters[]> parameters;
  Ewald ewald;
  std::unique_ptr<PPPM> pppm;
  std::unique_ptr<PPPMPartition> pppm_partition;
  std::unique_ptr<EwaldPartition> ewald_partition;
  GPU_Vector<float> derivative;
  int num_types;
  float alpha = 0.0f;
};

Molecular::Molecular(
  const char* forcefield, const char* topology, Atom& atom, Partition& partition, int axis)
  : partition_(partition), axis_(axis), data_(std::make_unique<Data>())
{
  const MolecularInput input = read_molecular_input(forcefield, topology, atom);
  rc = input.cutoff_;
  const int n = atom.number_of_atoms;
  partition_.initialize(n);
  const int count = partition_.num_partitions();
  auto& data = *data_;
  data.num_types = input.num_types_;
  bool charged = false;
  for (int i = 0; i < n; ++i) {
    if (atom.cpu_charge[i] != 0.0f && atom.cpu_charge[i] != input.charges_[i]) {
      PRINT_INPUT_ERROR("The model.xyz charge conflicts with the molecular topology.");
    }
    charged = charged || input.charges_[i] != 0.0f;
  }
  initialize_topology(input, data.global, charged);
  if (charged) {
    data.alpha = 3.5 / rc;
    data.derivative.resize(n);
    atom.cpu_charge = input.charges_;
    atom.charge.copy_from_host(atom.cpu_charge.data());
    if (input.pppm_spacing_ > 0.0) {
      data.pppm = std::make_unique<PPPM>();
      data.pppm->initialize(data.alpha, true, input.pppm_spacing_);
      if (count > 1)
        data.pppm_partition = std::make_unique<PPPMPartition>();
    } else {
      data.ewald.initialize(data.alpha);
      if (count > 1)
        data.ewald_partition =
          std::make_unique<EwaldPartition>(data.alpha, count, partition_.is_emulated());
    }
  }
  data.local = std::make_unique<LocalData[]>(count);
  if (data.pppm_partition) {
    for (int p = 0; p < count; ++p) {
      data.local_charge.bind(p, data.local[p].topology.charges);
      data.local_derivative.bind(p, data.local[p].derivative);
    }
  }
  const int devices = partition_.is_emulated() ? 1 : count;
  data.parameters = std::make_unique<Parameters[]>(devices);
  for (int p = 0; p < devices; ++p) {
    partition_.set_device(p);
    data.parameters[p].initialize(input);
  }
  partition_.set_device(0);
}

Molecular::~Molecular() = default;

void Molecular::compute(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  const std::vector<Group>&,
  const float)
{
  auto& data = *data_;
  if (
    static_cast<size_t>(N) != data.global.types.size() || type.size() != data.global.types.size() ||
    position.size() != 3 * type.size())
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  check_box(box, rc);
  const AtomArrays atoms{type, position, potential, force, virial};
  const PartitionRequirements requirements{rc, 1};
  const bool multi = partition_.num_partitions() > 1;
  Partition::Step step(partition_, N, box, atoms, axis_, requirements);
  if (multi) {
    const bool rebuild = data.workspace.generation != step.generation();
    if (rebuild)
      data.workspace.rebuild(data.global, data.local.get(), step);
    if (rebuild || data.workspace.extras) {
      auto transfer = step.transfer();
      for (int p = transfer.first(); p >= 0; p = transfer.next(p))
        data.local[p].gather(transfer.data(p), atoms);
    }
  }
  for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
    const auto part = step.local(p);
    auto& local = data.local[p];
    size_t stride = part.atoms.type.size();
    const auto* xyz = multi ? local.positions(part, step.device(p), stride) : position.data();
    compute_local(
      part,
      box,
      rc,
      data.num_types,
      data.alpha,
      multi ? local.topology : data.global,
      data.parameters[step.device(p)],
      xyz,
      stride);
  }
  if (data.pppm_partition) {
    const auto& para = data.pppm->update_parameters(N, box);
    const int fields = data.pppm->field_count();
    data.pppm_partition->find_force(
      step, box, axis_, para, fields, data.local_charge, data.local_derivative, false);
    data.pppm->report_mesh_once(N, box, data.global.charges);
  }
  step.collect();

  auto& charges = data.global.charges;
  if (data.pppm) {
    if (!multi)
      data.pppm->find_force(N, box, charges, position, data.derivative, force, virial, potential);
  } else if (charges.size()) {
    if (multi)
      data.ewald_partition->find_force(
        N, box.cpu_h, charges, position, data.derivative, force, virial, potential);
    else
      data.ewald.find_force(
        N, box.cpu_h, charges, position, data.derivative, force, virial, potential);
  }
}
