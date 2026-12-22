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

#include "force/distributed_pppm.cuh"
#include "force/neighbor.cuh"
#include "force/pppm.cuh"
#include "input.cuh"
#include "model/atom.cuh"
#include "molecular.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <unordered_map>
#include <utility>

struct Molecular::Workspace {
  GPU_Vector<float> charges_, coulomb_weights_, charge_derivative_;
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_, cell_sum_, cell_contents_;
  int num_types_;
  GPU_Vector<int> types_;
  GPU_Vector<float> c6_, c12_;
  GPU_Vector<int> offsets_, partners_;
  GPU_Vector<float> lj_weights_;
  GPU_Vector<int> bond_offsets_, bond_partners_, bond_types_;
  GPU_Vector<float> bond_k_, bond_r0_;
  GPU_Vector<MolecularDihedral> dihedrals_;
  GPU_Vector<MolecularDihedralType> dihedral_types_;
  GPU_Vector<int> dihedral_offsets_, dihedral_indices_;
  GPU_Vector<MolecularDihedral> impropers_;
  GPU_Vector<MolecularImproperType> improper_types_;
  GPU_Vector<int> improper_offsets_, improper_indices_;
  GPU_Vector<MolecularAngle> angles_;
  GPU_Vector<int> angle_offsets_, angle_indices_;
  GPU_Vector<float> angle_k_, angle_theta0_, angle_pi_minus_theta0_;
  int owned_ = 0;
  std::vector<int> ids_;

  void upload(const MolecularInput& input, const MolecularInput& local);
  void
  update(const MolecularInput& input, int owned, GPU_Vector<int>& ids, std::vector<int>& index);
  void compute(
    Molecular& model,
    const int* ids,
    const NeighborManager* neighbors,
    Box& box,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);
};

template <typename T>
static void copy_to_gpu(const std::vector<T>& source, GPU_Vector<T>& target)
{
  if (target.size() != source.size())
    target.resize_reuse(source.size());
  target.copy_from_host(source.data());
}

Molecular::Molecular(const char* forcefield, const char* topology, Atom& atom, bool distributed)
  : work_(new Workspace[distributed ? MultiGPU::max_partitions : 1]),
    num_atoms_(atom.number_of_atoms)
{
  MolecularInput input = read_molecular_input(forcefield, topology, atom);
  rc = input.cutoff_;
  bool charged = false;
  for (int i = 0; i < num_atoms_; ++i) {
    if (atom.cpu_charge[i] != 0.0f && atom.cpu_charge[i] != input.charges_[i]) {
      PRINT_INPUT_ERROR("The model.xyz charge conflicts with the molecular topology.");
    }
    if (input.charges_[i] != 0.0f)
      charged = true;
  }
  if (charged) {
    alpha_ = 3.5 / rc;
    if (input.pppm_spacing_ > 0.0) {
      if (distributed) {
        distributed_pppm_ = std::make_unique<Distributed_PPPM>();
      } else {
        pppm_ = std::make_unique<PPPM>();
        pppm_->initialize(alpha_, true, input.pppm_spacing_);
      }
    } else {
      ewald_.initialize(alpha_);
    }
    atom.cpu_charge = input.charges_;
    if (!distributed)
      atom.charge.copy_from_host(atom.cpu_charge.data());
  } else {
    input.charges_.clear();
  }
  if (distributed) {
    index_.resize(num_atoms_, -1);
    input_ = std::make_unique<MolecularInput>(std::move(input));
  } else {
    work_[0].owned_ = num_atoms_;
    work_[0].upload(input, input);
  }
}

Molecular::~Molecular() = default;

void Molecular::Workspace::upload(const MolecularInput& input, const MolecularInput& local)
{
  if (!c6_.size()) {
    num_types_ = input.num_types_;
    copy_to_gpu(input.c6_, c6_);
    copy_to_gpu(input.c12_, c12_);
    copy_to_gpu(input.bond_k_, bond_k_);
    copy_to_gpu(input.bond_r0_, bond_r0_);
    copy_to_gpu(input.dihedral_types_, dihedral_types_);
    copy_to_gpu(input.improper_types_, improper_types_);
    copy_to_gpu(input.angle_k_, angle_k_);
    copy_to_gpu(input.angle_theta0_, angle_theta0_);
    copy_to_gpu(input.angle_pi_minus_theta0_, angle_pi_minus_theta0_);
  }
  if (!local.charges_.empty()) {
    copy_to_gpu(local.charges_, charges_);
    copy_to_gpu(local.coulomb_weights_, coulomb_weights_);
    if (charge_derivative_.size() != static_cast<size_t>(owned_))
      charge_derivative_.resize_reuse(owned_);
  }
  copy_to_gpu(local.types_, types_);
  copy_to_gpu(local.offsets_, offsets_);
  copy_to_gpu(local.partners_, partners_);
  copy_to_gpu(local.lj_weights_, lj_weights_);
  copy_to_gpu(local.bond_offsets_, bond_offsets_);
  copy_to_gpu(local.bond_partners_, bond_partners_);
  copy_to_gpu(local.bond_types_, bond_types_);
  copy_to_gpu(local.dihedrals_, dihedrals_);
  copy_to_gpu(local.dihedral_offsets_, dihedral_offsets_);
  copy_to_gpu(local.dihedral_indices_, dihedral_indices_);
  copy_to_gpu(local.impropers_, impropers_);
  copy_to_gpu(local.improper_offsets_, improper_offsets_);
  copy_to_gpu(local.improper_indices_, improper_indices_);
  copy_to_gpu(local.angles_, angles_);
  copy_to_gpu(local.angle_offsets_, angle_offsets_);
  copy_to_gpu(local.angle_indices_, angle_indices_);
}

static int local_atom(const std::vector<int>& index, int id)
{
  if (index[id] < 0)
    PRINT_INPUT_ERROR("A molecular topology atom is outside the partition ghost region.");
  return index[id];
}

static void remap_term(const std::vector<int>& index, MolecularAngle& angle)
{
  angle.first_ = local_atom(index, angle.first_);
  angle.center_ = local_atom(index, angle.center_);
  angle.last_ = local_atom(index, angle.last_);
}

static void remap_term(const std::vector<int>& index, MolecularDihedral& term)
{
  for (int& id : term.atoms_)
    id = local_atom(index, id);
}

template <int roles, typename T>
static void local_terms(
  int owned,
  const std::vector<int>& ids,
  const std::vector<int>& index,
  const std::vector<T>& terms,
  const std::vector<int>& offsets,
  const std::vector<int>& indices,
  std::vector<T>& local,
  std::vector<int>& local_offsets,
  std::vector<int>& local_indices)
{
  if (terms.empty())
    return;
  std::unordered_map<int, int> mapped;
  local_offsets.push_back(0);
  for (int i = 0; i < owned; ++i) {
    int id = ids[i];
    for (int j = offsets[id]; j < offsets[id + 1]; ++j) {
      const int t = indices[j] / roles;
      auto entry = mapped.emplace(t, static_cast<int>(local.size()));
      if (entry.second) {
        local.push_back(terms[t]);
        remap_term(index, local.back());
      }
      local_indices.push_back(roles * entry.first->second + indices[j] % roles);
    }
    local_offsets.push_back(static_cast<int>(local_indices.size()));
  }
}

void Molecular::Workspace::update(
  const MolecularInput& input, int owned, GPU_Vector<int>& ids, std::vector<int>& index)
{
  std::vector<int> current(ids.size());
  ids.copy_to_host(current.data());
  if (owned == owned_ && current == ids_)
    return;
  owned_ = owned;
  ids_.swap(current);
  MolecularInput local;
  for (size_t i = 0; i < ids_.size(); ++i) {
    int id = ids_[i];
    index[id] = static_cast<int>(i);
    local.types_.push_back(input.types_[id]);
    if (!input.charges_.empty())
      local.charges_.push_back(input.charges_[id]);
  }
  if (!input.partners_.empty()) {
    local.offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids_[i];
      for (int j = input.offsets_[id]; j < input.offsets_[id + 1]; ++j) {
        int partner = input.partners_[j];
        if (
          index[partner] < 0 && input.lj_weights_[j] == 0.0f &&
          (input.charges_.empty() || input.charges_[id] == 0.0f || input.charges_[partner] == 0.0f))
          continue;
        local.partners_.push_back(local_atom(index, partner));
        local.lj_weights_.push_back(input.lj_weights_[j]);
        local.coulomb_weights_.push_back(input.coulomb_weights_[j]);
      }
      local.offsets_.push_back(static_cast<int>(local.partners_.size()));
    }
  }
  if (!input.bond_partners_.empty()) {
    local.bond_offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids_[i];
      for (int j = input.bond_offsets_[id]; j < input.bond_offsets_[id + 1]; ++j) {
        local.bond_partners_.push_back(local_atom(index, input.bond_partners_[j]));
        local.bond_types_.push_back(input.bond_types_[j]);
      }
      local.bond_offsets_.push_back(static_cast<int>(local.bond_partners_.size()));
    }
  }
  local_terms<1>(
    owned,
    ids_,
    index,
    input.angles_,
    input.angle_offsets_,
    input.angle_indices_,
    local.angles_,
    local.angle_offsets_,
    local.angle_indices_);
  local_terms<4>(
    owned,
    ids_,
    index,
    input.dihedrals_,
    input.dihedral_offsets_,
    input.dihedral_indices_,
    local.dihedrals_,
    local.dihedral_offsets_,
    local.dihedral_indices_);
  local_terms<4>(
    owned,
    ids_,
    index,
    input.impropers_,
    input.improper_offsets_,
    input.improper_indices_,
    local.impropers_,
    local.improper_offsets_,
    local.improper_indices_);
  for (int id : ids_)
    index[id] = -1;
  upload(input, local);
}

namespace
{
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

__device__ int wrap_bin(int index, const int count)
{
  if (index < 0) {
    return index + count;
  }
  if (index >= count) {
    return index - count;
  }
  return index;
}

__device__ bool
is_special(const int partner, const int* partners, int begin, const int end, const int* ids)
{
  if (begin == end)
    return false;
  const int id = ids ? ids[partner] : partner;
  while (begin < end && (ids ? ids[partners[begin]] : partners[begin]) < id) {
    ++begin;
  }
  return begin < end && partners[begin] == partner;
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

struct RegularPair {
  size_t N;
  const double* position;
  double xi, yi, zi, cutoff2;
  int begin, end;
  const int* partners;
  const int* ids;
  float qi;
  const float* charges;
  float alpha;
  size_t row;
  const int* types;
  const float* c6;
  const float* c12;

  __device__ void add(const Box& box, int j, PairSum& sum) const
  {
    const float cutoff2_float = cutoff2;
    const float inner_cutoff2 = cutoff2_float * (1.0f - 64.0f * FLT_EPSILON);
    const float outer_cutoff2 = cutoff2_float * (1.0f + 64.0f * FLT_EPSILON);
    const double raw_x = position[j] - xi, raw_y = position[j + N] - yi,
                 raw_z = position[j + 2 * N] - zi;
    float dx, dy, dz;
    get_pair_displacement(box, raw_x, raw_y, raw_z, dx, dy, dz);
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (
      r2 <= outer_cutoff2 && !is_special(j, partners, begin, end, ids) &&
      (r2 < inner_cutoff2 || inside_pair_cutoff(box, raw_x, raw_y, raw_z, cutoff2))) {
      if (charges) {
        add_coulomb(qi * charges[j], alpha, dx, dy, dz, r2, 1.0f, sum);
      }
      const size_t pair = row + types[j];
      add_pair(c6[pair], c12[pair], dx, dy, dz, r2, 1.0f, sum);
    }
  }
};

__global__ void find_force(
  const Box box,
  const size_t N,
  const size_t owned,
  const int* ids,
  const int* NN,
  const int* NL,
  const size_t stride,
  const int nx,
  const int ny,
  const int nz,
  const int stencil_size,
  const double cutoff2,
  const int* cell_count,
  const int* cell_sum,
  const int* cell_contents,
  const int num_types,
  const int* types,
  const float* c6,
  const float* c12,
  const int* offsets,
  const int* partners,
  const float* lj_weights,
  const float* charges,
  const float* coulomb_weights,
  float alpha,
  const double* position,
  double* potential,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned) {
    return;
  }

  const double xi = position[i], yi = position[i + N], zi = position[i + 2 * N];
  const size_t row = static_cast<size_t>(types[i]) * num_types;
  const int begin = offsets ? offsets[i] : 0;
  const int end = offsets ? offsets[i + 1] : 0;
  PairSum sum = {};
  const float qi = charges ? K_C_SP * charges[i] : 0.0f;
  if (charges) {
    sum.energy_ -= qi * charges[i] * alpha * 0.56418958355f;
  }
  const RegularPair pair{
    N,
    position,
    xi,
    yi,
    zi,
    cutoff2,
    begin,
    end,
    partners,
    ids,
    qi,
    charges,
    alpha,
    row,
    types,
    c6,
    c12};
  if (NN) {
    for (int k = 0; k < NN[i]; ++k)
      pair.add(box, NL[k * stride + i], sum);
  } else {
    int ix, iy, iz, cell;
    find_cell_id(box, xi, yi, zi, 1.0, nx, ny, nz, ix, iy, iz, cell);
    int x0, x1, y0, y1, z0, z1;
    get_neighbor_cell_offset_range(box.pbc_x, nx < stencil_size ? nx : stencil_size, x0, x1);
    get_neighbor_cell_offset_range(box.pbc_y, ny < stencil_size ? ny : stencil_size, y0, y1);
    get_neighbor_cell_offset_range(box.pbc_z, nz < stencil_size ? nz : stencil_size, z0, z1);
    for (int oz = z0; oz < z1; ++oz) {
      const int plane = wrap_bin(iz + oz, nz) * ny;
      for (int oy = y0; oy < y1; ++oy) {
        const int line = (plane + wrap_bin(iy + oy, ny)) * nx;
        for (int ox = x0; ox < x1; ++ox) {
          const int bin = line + wrap_bin(ix + ox, nx);
          const int first = cell_sum[bin];
          const int last = first + cell_count[bin];
          for (int p = first; p < last; ++p) {
            const int j = cell_contents[p];
            if (j == i) {
              continue;
            }
            pair.add(box, j, sum);
          }
        }
      }
    }
  }
  for (int p = begin; p < end; ++p) {
    if (!charges && lj_weights[p] == 0.0f) {
      continue;
    }
    const int j = partners[p];
    float dx, dy, dz;
    get_pair_displacement(
      box, position[j] - xi, position[j + N] - yi, position[j + 2 * N] - zi, dx, dy, dz);
    const size_t pair = row + types[j];
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (charges) {
      add_coulomb(qi * charges[j], alpha, dx, dy, dz, r2, coulomb_weights[p], sum);
    }
    if (lj_weights[p] != 0.0f) {
      add_pair(c6[pair], c12[pair], dx, dy, dz, r2, lj_weights[p], sum);
    }
  }

  sum.write(i, owned, potential, force, virial);
}

__global__ void find_bond_force(
  const Box box,
  const size_t N,
  const size_t owned,
  const int* offsets,
  const int* partners,
  const int* types,
  const float* spring_constants,
  const float* equilibrium_lengths,
  const double* position,
  double* potential,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned || offsets[i] == offsets[i + 1]) {
    return;
  }
  const double xi = position[i], yi = position[i + N], zi = position[i + 2 * N];
  PairSum sum = {};
  for (int p = offsets[i]; p < offsets[i + 1]; ++p) {
    const int j = partners[p];
    const int type = types[p];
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
  sum.write(i, owned, potential, force, virial);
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
  const size_t N,
  const size_t owned,
  const MolecularAngle* angles,
  const int* offsets,
  const int* indices,
  const float* spring_constants,
  const float* equilibrium_angles,
  const float* pi_minus_equilibrium_angles,
  const double* position,
  double* potential,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned || offsets[i] == offsets[i + 1]) {
    return;
  }
  float energy = 0.0f, force_sum[3] = {}, w[3][3] = {};
  for (int p = offsets[i]; p < offsets[i + 1]; ++p) {
    const MolecularAngle angle = angles[indices[p]];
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
  write_many_body(i, owned, energy, force_sum, w, potential, force, virial);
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

template <typename Parameter>
__global__ void find_dihedral_force(
  const Box box,
  const size_t N,
  const size_t owned,
  const MolecularDihedral* terms,
  const Parameter* types,
  const int* offsets,
  const int* indices,
  const double* position,
  double* potential,
  double* force,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned || offsets[i] == offsets[i + 1]) {
    return;
  }
  float energy = 0.0f, force_sum[3] = {}, w[3][3] = {};
  for (int p = offsets[i]; p < offsets[i + 1]; ++p) {
    const int entry = indices[p], role = entry % 4;
    const MolecularDihedral& term = terms[entry / 4];
    const Parameter& type = types[term.type_];
    if (type.k_ == 0.0f) {
      continue;
    }
    if (!add_dihedral(
          box, N, position, term, type, role, 1.0f / (128 * 128), energy, force_sum, w)) {
      add_dihedral(box, N, position, term, type, role, 0.0, energy, force_sum, w);
    }
  }
  write_many_body(i, owned, energy, force_sum, w, potential, force, virial);
}

int get_cell_stencil(const Box& box, const double cutoff, const int num_atoms, int bins[3])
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

  if (!bins)
    return 0;
  double width = 0.5 * cutoff;
  const int max_cells = std::max(num_atoms, 64);
  for (;;) {
    double counts[3];
    for (int d = 0; d < 3; ++d) {
      counts[d] = std::max(1.0, std::floor(heights[d] / width));
    }
    if (counts[0] * counts[1] * counts[2] <= max_cells) {
      for (int d = 0; d < 3; ++d) {
        bins[d] = static_cast<int>(counts[d]);
      }
      return width >= cutoff ? 3 : 5;
    }
    width *= 2.0;
  }
}
} // namespace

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
  if (
    N != num_atoms_ || type.size() != static_cast<size_t>(N) ||
    position.size() != 3 * type.size()) {
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  }
  work_[0].compute(*this, nullptr, nullptr, box, position, potential, force, virial);
}

bool Molecular::use_neighbor_list(const Box& box) const
{
  const double diameter = 2.0 * (rc + NEIGHBOR_SKIN);
  return box.get_volume() <= std::max(num_atoms_, 64) * diameter * diameter * diameter;
}

void Molecular::compute_partitions(MultiGPU& devices, Box& box, bool rebuilt, bool use_neighbors)
{
  if (devices.number_of_atoms() != num_atoms_)
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
  for (int p = 0; p < devices.number_of_partitions(); ++p) {
    auto& part = devices.partition(p);
    auto& atom = part.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    auto& work = work_[p];
    if (rebuilt)
      work.update(*input_, n, part.local_id, index_);
    work.compute(
      *this,
      part.local_id.data(),
      use_neighbors ? &part.neighbor_manager : nullptr,
      box,
      part.local_position,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom);
    atoms[p] = {
      n,
      atom.charge.data(),
      nullptr,
      work.charge_derivative_.data(),
      nullptr,
      atom.potential_per_atom.data(),
      atom.force_per_atom.data(),
      atom.virial_per_atom.data()};
  }
  if (!input_->charges_.empty()) {
    devices.synchronize();
    if (distributed_pppm_) {
      distributed_pppm_->compute(
        devices, box, atoms, alpha_, true, input_->pppm_spacing_, true, false);
    } else {
      ewald_.compute(devices, box, atoms);
    }
  }
}

void Molecular::Workspace::compute(
  Molecular& model,
  const int* ids,
  const NeighborManager* neighbors,
  Box& box,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  const int N = static_cast<int>(types_.size());
  const double rc = model.rc;
  int bins[3] = {};
  const int stencil = get_cell_stencil(box, rc, model.num_atoms_, neighbors ? nullptr : bins);
  Box grid = box;
  if (!neighbors) {
    grid.thickness_x = bins[0];
    grid.thickness_y = bins[1];
    grid.thickness_z = bins[2];
    find_cell_list(
      N, 1.0, bins, grid, position, cell_scan_, cell_count_, cell_sum_, cell_contents_);
  }
  const int block_size = 128;
  const int grid_size = (owned_ - 1) / block_size + 1;
  find_force<<<grid_size, block_size>>>(
    grid,
    N,
    owned_,
    ids,
    neighbors ? neighbors->get_candidate_NN().data() : nullptr,
    neighbors ? neighbors->get_candidate_NL().data() : nullptr,
    neighbors ? neighbors->get_candidate_stride() : 0,
    bins[0],
    bins[1],
    bins[2],
    stencil,
    rc * rc,
    cell_count_.data(),
    cell_sum_.data(),
    cell_contents_.data(),
    num_types_,
    types_.data(),
    c6_.data(),
    c12_.data(),
    offsets_.size() ? offsets_.data() : nullptr,
    partners_.size() ? partners_.data() : nullptr,
    lj_weights_.size() ? lj_weights_.data() : nullptr,
    charges_.size() ? charges_.data() : nullptr,
    coulomb_weights_.size() ? coulomb_weights_.data() : nullptr,
    model.alpha_,
    position.data(),
    potential.data(),
    force.data(),
    virial.data());
  GPU_CHECK_KERNEL
  if (!ids && charges_.size()) {
    const auto domain =
      make_force_domain(N, N, N, box, types_, position, potential, force, virial, nullptr);
    if (model.pppm_)
      model.pppm_->find_force(domain, charges_, charge_derivative_);
    else
      model.ewald_.find_force(domain, charges_, charge_derivative_);
  }
  if (bond_partners_.size() > 0) {
    find_bond_force<<<grid_size, block_size>>>(
      box,
      N,
      owned_,
      bond_offsets_.data(),
      bond_partners_.data(),
      bond_types_.data(),
      bond_k_.data(),
      bond_r0_.data(),
      position.data(),
      potential.data(),
      force.data(),
      virial.data());
    GPU_CHECK_KERNEL
  }
  if (angles_.size() > 0) {
    find_angle_force<<<grid_size, block_size>>>(
      box,
      N,
      owned_,
      angles_.data(),
      angle_offsets_.data(),
      angle_indices_.data(),
      angle_k_.data(),
      angle_theta0_.data(),
      angle_pi_minus_theta0_.data(),
      position.data(),
      potential.data(),
      force.data(),
      virial.data());
    GPU_CHECK_KERNEL
  }
  if (dihedrals_.size() > 0) {
    find_dihedral_force<<<grid_size, block_size>>>(
      box,
      N,
      owned_,
      dihedrals_.data(),
      dihedral_types_.data(),
      dihedral_offsets_.data(),
      dihedral_indices_.data(),
      position.data(),
      potential.data(),
      force.data(),
      virial.data());
    GPU_CHECK_KERNEL
  }
  if (impropers_.size() > 0) {
    find_dihedral_force<<<grid_size, block_size>>>(
      box,
      N,
      owned_,
      impropers_.data(),
      improper_types_.data(),
      improper_offsets_.data(),
      improper_indices_.data(),
      position.data(),
      potential.data(),
      force.data(),
      virial.data());
    GPU_CHECK_KERNEL
  }
}
