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

/*
Spin minimizer spin fire implementation.

Major contributors:
  Chengbing Chen: Initial implementation.
*/

#include "force/force.cuh"
#include "minimizer_spin_fire.cuh"
#include "model/atom.cuh"
#include "model/atom_state.cuh"
#include "model/local_atoms.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
constexpr int BLOCK = 256;
// E, angular g^2/v^2/g.v, physical residual^2, invalid, relative update,
// then radial g^2/v^2/g.v (zero for fixed magnitudes).
constexpr int NUM_STATS = 10;

static __global__ void collect_stats(
  bool fixed,
  int n,
  const double* spin,
  const double* force,
  const double* energy,
  const double* gradient,
  const double* velocity,
  const double* previous_spin,
  double* result)
{
  __shared__ double sums[NUM_STATS][BLOCK];
  const int t = threadIdx.x;
  double e = 0, g2 = 0, v2 = 0, power = 0, gmax2 = 0, invalid = 0, change = 0;
  double radial_g2 = 0, radial_v2 = 0, radial_power = 0;
  for (int i = blockIdx.x * BLOCK + t; i < n; i += gridDim.x * BLOCK) {
    e += energy[i];
    if (!isfinite(energy[i]))
      invalid = 1;
    double unit[3] = {1, 0, 0}, gr = 0, vr = 0;
    if (!fixed) {
      double s2 = 0, gradient2 = 0;
      for (int c = 0; c < 3; ++c) {
        s2 += spin[c * n + i] * spin[c * n + i];
        gradient2 += gradient[c * n + i] * gradient[c * n + i];
      }
      const double length = sqrt(s2 > 0 ? s2 : gradient2);
      for (int c = 0; c < 3; ++c) {
        const int j = c * n + i;
        if (length > 0)
          unit[c] = (s2 > 0 ? spin[j] : gradient[j]) / length;
        gr += unit[c] * gradient[j];
        vr += unit[c] * velocity[j];
      }
      radial_g2 += gr * gr;
      radial_v2 += vr * vr;
      radial_power += gr * vr;
    }
    double gi2 = 0, physical2 = 0;
    for (int c = 0; c < 3; ++c) {
      const int j = c * n + i;
      const double g = gradient[j] - gr * unit[c], v = velocity[j] - vr * unit[c];
      if (
        !isfinite(spin[j]) || !isfinite(force[j]) || !isfinite(gradient[j]) ||
        !isfinite(velocity[j]))
        invalid = 1;
      gi2 += g * g;
      physical2 += fixed ? gradient[j] * gradient[j] : force[j] * force[j];
      v2 += v * v;
      power += g * v;
      const double scale = fmax(1.0, fmax(fabs(spin[j]), fabs(previous_spin[j])));
      change = fmax(change, fabs(spin[j] - previous_spin[j]) / scale);
    }
    g2 += gi2;
    gmax2 = fmax(gmax2, physical2);
  }
  sums[0][t] = e;
  sums[1][t] = g2;
  sums[2][t] = v2;
  sums[3][t] = power;
  sums[4][t] = gmax2;
  sums[5][t] = invalid;
  sums[6][t] = change;
  sums[7][t] = radial_g2;
  sums[8][t] = radial_v2;
  sums[9][t] = radial_power;
  __syncthreads();
  for (int offset = BLOCK / 2; offset > 0; offset /= 2) {
    if (t < offset) {
      for (int k = 0; k < NUM_STATS; ++k)
        sums[k][t] = (k >= 4 && k < 7) ? fmax(sums[k][t], sums[k][t + offset])
                                       : sums[k][t] + sums[k][t + offset];
    }
    __syncthreads();
  }
  if (t == 0)
    for (int k = 0; k < NUM_STATS; ++k)
      result[k * gridDim.x + blockIdx.x] = sums[k][0];
}

// Atomic force/velocity statistics and the full (possibly nonsymmetric) virial.
static __global__ void collect_lattice_stats(
  int n,
  const double* position,
  const double* previous,
  const double* force,
  const double* velocity,
  const double* virial,
  double* result)
{
  __shared__ double sums[15][BLOCK];
  const int t = threadIdx.x;
  double values[15] = {};
  for (int i = blockIdx.x * BLOCK + t; i < n; i += gridDim.x * BLOCK) {
    for (int c = 0; c < 3; ++c) {
      const int j = c * n + i;
      const double f = force[j], v = velocity[j];
      values[0] += f * f;
      values[1] += v * v;
      values[2] += f * v;
      values[3] = fmax(values[3], fabs(f));
      if (!isfinite(f) || !isfinite(v) || !isfinite(position[j]))
        values[4] = 1;
      const double scale = fmax(1.0, fmax(fabs(position[j]), fabs(previous[j])));
      values[5] = fmax(values[5], fabs(position[j] - previous[j]) / scale);
    }
    for (int c = 0; c < 9; ++c) {
      const double w = virial[c * n + i];
      if (!isfinite(w))
        values[4] = 1;
      values[6 + c] += w;
    }
  }
  for (int k = 0; k < 15; ++k)
    sums[k][t] = values[k];
  __syncthreads();
  for (int offset = BLOCK / 2; offset > 0; offset /= 2) {
    if (t < offset)
      for (int k = 0; k < 15; ++k)
        sums[k][t] = (k >= 3 && k <= 5) ? fmax(sums[k][t], sums[k][t + offset])
                                        : sums[k][t] + sums[k][t + offset];
    __syncthreads();
  }
  if (t == 0)
    for (int k = 0; k < 15; ++k)
      result[k * gridDim.x + blockIdx.x] = sums[k][0];
}

// Partial statistics are field-major. Maxima/invalid flags retain their exact operation.
template <int Count, int FirstMax, int EndMax>
static __global__ void reduce_partials(int count, const double* partial, double* result)
{
  __shared__ double sums[Count][BLOCK];
  const int t = threadIdx.x;
  for (int k = 0; k < Count; ++k) {
    double value = 0;
    for (int i = t; i < count; i += BLOCK)
      value = (k >= FirstMax && k < EndMax) ? fmax(value, partial[k * count + i])
                                            : value + partial[k * count + i];
    sums[k][t] = value;
  }
  __syncthreads();
  for (int offset = BLOCK / 2; offset > 0; offset /= 2) {
    if (t < offset)
      for (int k = 0; k < Count; ++k)
        sums[k][t] = (k >= FirstMax && k < EndMax) ? fmax(sums[k][t], sums[k][t + offset])
                                                   : sums[k][t] + sums[k][t + offset];
    __syncthreads();
  }
  if (t == 0)
    for (int k = 0; k < Count; ++k)
      result[k] = sums[k][0];
}

__global__ void initialize_radius(int n, const double* spin, double* radius)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    radius[i] =
      sqrt(spin[i] * spin[i] + spin[n + i] * spin[n + i] + spin[2 * n + i] * spin[2 * n + i]);
}

__global__ void project_force(
  int n,
  bool fixed,
  const double* spin,
  const double* radius,
  const double* force,
  double* gradient,
  double* velocity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double sg = 0, sv = 0, s2 = 0;
  for (int c = 0; c < 3; ++c) {
    const int j = c * n + i;
    sg += spin[j] * force[j];
    sv += spin[j] * velocity[j];
    s2 += spin[j] * spin[j];
  }
  const double magnitude = sqrt(s2);
  double b2 = 0;
  if (!fixed && magnitude == 0)
    for (int c = 0; c < 3; ++c)
      b2 += force[c * n + i] * force[c * n + i];
  for (int c = 0; c < 3; ++c) {
    const int j = c * n + i;
    if (fixed) {
      gradient[j] = radius[i] > 0 ? force[j] - spin[j] * sg / s2 : 0.0;
      velocity[j] = radius[i] > 0 ? velocity[j] - spin[j] * sv / s2 : 0.0;
    } else {
      const double unit =
        magnitude > 0 ? spin[j] / magnitude : (b2 > 0 ? force[j] / sqrt(b2) : (c == 0 ? 1.0 : 0.0));
      const double radial = magnitude > 0 ? sg / magnitude : sqrt(b2);
      // Pack the unit-direction gradient rho*B_t and the magnitude gradient B_r.
      gradient[j] = magnitude * (force[j] - radial * unit) + radial * unit;
    }
  }
}

__global__ void kick(int n, double dt, const double* gradient, double* velocity)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < 3 * n)
    velocity[j] += dt * gradient[j];
}

__global__ void move_spins(
  int n,
  bool fixed,
  double dt,
  double alpha,
  double ratio,
  double radial_ratio,
  double max_angle,
  double max_magnitude_step,
  const double* radius,
  const double* gradient,
  double* velocity,
  double* spin)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (fixed && radius[i] == 0))
    return;
  double s2 = 0, g2 = 0;
  for (int c = 0; c < 3; ++c) {
    s2 += spin[c * n + i] * spin[c * n + i];
    g2 += gradient[c * n + i] * gradient[c * n + i];
  }
  const double magnitude = sqrt(s2), length = sqrt(s2 > 0 ? s2 : g2);
  double unit[3] = {1, 0, 0}, radial_gradient = 0, radial_velocity = 0;
  for (int c = 0; c < 3; ++c) {
    if (length > 0)
      unit[c] = (s2 > 0 ? spin[c * n + i] : gradient[c * n + i]) / length;
    if (!fixed) {
      radial_gradient += unit[c] * gradient[c * n + i];
      radial_velocity += unit[c] * velocity[c * n + i];
    }
  }
  double v[3], norm2 = 0;
  for (int c = 0; c < 3; ++c) {
    v[c] = (1 - alpha) * (velocity[c * n + i] - radial_velocity * unit[c]) +
           alpha * ratio * (gradient[c * n + i] - radial_gradient * unit[c]);
    norm2 += v[c] * v[c];
  }
  double next_radius = fixed ? radius[i] : magnitude;
  if (!fixed) {
    const double w = (1 - alpha) * radial_velocity + alpha * radial_ratio * radial_gradient;
    const double step = fmax(-max_magnitude_step, fmin(max_magnitude_step, dt * w));
    next_radius = magnitude + step;
    radial_velocity = step / dt;
  }
  // Sphere exponential map, with parallel transport of the fictitious velocity.
  const double norm = sqrt(norm2), angular_scale = fixed ? radius[i] : 1.0;
  const double theta = fmin(max_angle, dt * norm / angular_scale);
  const double co = cos(theta), si = sin(theta);
  double next[3], next_norm2 = 0;
  for (int c = 0; c < 3; ++c) {
    const double direction = norm > 0 ? v[c] / norm : 0.0;
    next[c] = co * unit[c] + si * direction;
    next_norm2 += next[c] * next[c];
    velocity[c * n + i] = theta * angular_scale / dt * (co * direction - si * unit[c]);
  }
  const double rescale = 1.0 / sqrt(next_norm2);
  for (int c = 0; c < 3; ++c) {
    next[c] *= rescale;
    spin[c * n + i] = next_radius * next[c];
    // A radial crossing reflects the polar chart instead of pinning a moment at zero.
    if (next_radius < 0)
      velocity[c * n + i] = -velocity[c * n + i];
    velocity[c * n + i] += radial_velocity * next[c];
    if (!fixed && next_radius == 0)
      velocity[c * n + i] = 0;
  }
}

__global__ void move_atoms(
  int n,
  double dt,
  double alpha,
  double ratio,
  double max_step,
  const double* force,
  FIRE_Strain strain,
  double* invalid,
  double* velocity,
  double* position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double r[3], v[3], norm2 = 0;
  for (int c = 0; c < 3; ++c) {
    r[c] = position[c * n + i];
    v[c] = (1 - alpha) * velocity[c * n + i] + alpha * ratio * force[c * n + i];
    norm2 += v[c] * v[c];
  }
  const double scale = norm2 > 0 ? fmin(1.0, max_step / (dt * sqrt(norm2))) : 1.0;
  for (int c = 0; c < 3; ++c) {
    velocity[c * n + i] = v[c] * scale;
    position[c * n + i] = r[c] + dt * v[c] * scale;
    for (int k = 0; k < 3; ++k)
      position[c * n + i] += strain.h[3 * c + k] * r[k];
    if (invalid && !isfinite(position[c * n + i]))
      atomicAdd(invalid, 1.0);
  }
}

constexpr double EV_A3_TO_GPA = 160.2176621;
} // namespace

Minimizer_Spin_FIRE::Minimizer_Spin_FIRE(
  const std::vector<std::string>& tokens, int fixed_group, const Atom& atom, const Box& box)
  : Minimizer(-1, 0, atom.number_of_atoms, 0, 0.0)
{
  const int num_param = tokens.size();
  double tolerance;
  int steps, variable_magnitude, box_change = 0, hydrostatic_strain = 0;
  // Omitting optional flags retains the spin-only shorthand.
  int fixed_atoms = 1;
  if (num_param < 5 || num_param > 8)
    PRINT_INPUT_ERROR("minimize spin_fire requires <tolerance> <max_steps> <variable_magnitude: "
                      "0|1> [fixed_atoms: 0|1 [box_change: 0|1 [hydrostatic_strain: 0|1]]].");
  if (!is_valid_real(tokens[2], &tolerance) || !std::isfinite(tolerance) || tolerance <= 0)
    PRINT_INPUT_ERROR("Spin FIRE tolerance must be finite and positive.");
  if (!is_valid_int(tokens[3], &steps) || steps <= 0)
    PRINT_INPUT_ERROR("Spin FIRE max_steps must be a positive integer.");
  if (
    !is_valid_int(tokens[4], &variable_magnitude) ||
    (variable_magnitude != 0 && variable_magnitude != 1))
    PRINT_INPUT_ERROR("Spin FIRE variable_magnitude must be 0 (fixed) or 1 (variable).");
  if (!atom.has_spin)
    PRINT_INPUT_ERROR("Spin FIRE requires a Spin potential and spin:R:3 on every atom.");
  if (
    num_param >= 6 &&
    (!is_valid_int(tokens[5], &fixed_atoms) || (fixed_atoms != 0 && fixed_atoms != 1)))
    PRINT_INPUT_ERROR("Spin FIRE fixed_atoms must be 0 or 1.");
  if (
    num_param >= 7 &&
    (!is_valid_int(tokens[6], &box_change) || (box_change != 0 && box_change != 1)))
    PRINT_INPUT_ERROR("Spin FIRE box_change must be 0 or 1.");
  if (
    num_param == 8 && (!is_valid_int(tokens[7], &hydrostatic_strain) ||
                       (hydrostatic_strain != 0 && hydrostatic_strain != 1)))
    PRINT_INPUT_ERROR("Spin FIRE hydrostatic_strain must be 0 or 1.");
  if (fixed_atoms && box_change)
    PRINT_INPUT_ERROR("Spin FIRE fixed_atoms = 1 requires box_change = 0.");
  if (hydrostatic_strain && !box_change)
    PRINT_INPUT_ERROR("Spin FIRE hydrostatic_strain requires box_change = 1.");
  if (box_change && !(box.pbc_x && box.pbc_y && box.pbc_z))
    PRINT_INPUT_ERROR("Spin FIRE box_change requires periodic boundaries in all directions.");
  if (!fixed_atoms && fixed_group >= 0)
    PRINT_INPUT_ERROR("Joint Spin FIRE does not support fix groups.");
  number_of_steps_ = steps;
  force_tolerance_ = tolerance;
  fixed_magnitude_ = variable_magnitude == 0;
  relax_atoms_ = !fixed_atoms;
  box_change_ = box_change;
  hydrostatic_strain_ = hydrostatic_strain;
}

struct Minimizer_Spin_FIRE::Workspace {
  struct Buffers {
    int max_blocks = 0;
    GPU_Vector<double> gradient, partial;
  };

  Minimizer_Spin_FIRE& fire;
  Force& force;
  Box& box;
  Atom& atom;
  std::vector<Group>& group;
  MultiGPU* multi;
  const int count;
  const double cell_scale;
  Box saved_box;
  Atom_State<double, true> state;
  Atom_State<int, true> images;
  std::vector<Buffers> buffers;
  double stats[NUM_STATS + 15] = {}, spin_stats[3] = {};
  double mechanical_g2 = 0, mechanical_v2 = 0, max_force = 0, max_stress = 0;
  double cell_force[9] = {}, cell_velocity[9] = {};

  struct Local : Local_Atoms {
    Buffers& buffer;
    int n, blocks;
    double *radius, *velocity, *saved, *position, *lattice_velocity = nullptr,
                                                  *saved_position = nullptr;

    Local(Workspace& w, int p)
      : Local_Atoms(w.multi, p, w.atom),
        buffer(w.buffers[p]),
        n(atom.number_of_atoms),
        blocks((n + BLOCK - 1) / BLOCK)
    {
      if (!n)
        return;
      radius = w.state.data(p);
      velocity = radius + n;
      saved = velocity + 3 * n;
      position = saved + 3 * n;
      if (w.fire.relax_atoms_) {
        lattice_velocity = position + 3 * n;
        saved_position = lattice_velocity + 3 * n;
      }
    }

    void copy(double* dst, const double* src) const
    {
      CHECK(gpuMemcpyAsync(dst, src, 3 * sizeof(double) * n, gpuMemcpyDeviceToDevice, stream));
    }
  };

  Workspace(
    Minimizer_Spin_FIRE& fire, Force& force, Box& box, Atom& atom, std::vector<Group>& group)
    : fire(fire),
      force(force),
      box(box),
      atom(atom),
      group(group),
      multi(fire.multi_),
      count(multi ? multi->number_of_partitions() : 1),
      cell_scale(std::cbrt(box.get_volume())),
      saved_box(box),
      buffers(count)
  {
    if (fire.box_change_ && (!(cell_scale > 0) || !std::isfinite(cell_scale)))
      PRINT_INPUT_ERROR("Spin FIRE requires a finite, nonsingular cell.");
    if (multi)
      multi->synchronize();
    if (fire.relax_atoms_) {
      atom.enable_unwrapped_position();
      if (multi) {
        multi->prepare_images();
        multi->update_unwrapped_position(box);
      } else {
        atom.update_unwrapped_position(box);
      }
    } else if (multi || atom.position_image.size()) {
      images.initialize(make_atom_range(multi, atom), 3);
    }
    fire.initialize_reduction(NUM_STATS + (fire.relax_atoms_ ? 15 : 0));
    state.initialize(make_atom_range(multi, atom), fire.relax_atoms_ ? 16 : 10);
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      auto& atom_data = local_atoms.atom;
      if (!local_atoms.n)
        continue;
      const size_t size = 3 * static_cast<size_t>(local_atoms.n);
      if (atom_data.spin_per_atom.size() != size || atom_data.mforce_per_atom.size() != size)
        PRINT_INPUT_ERROR("Spin FIRE requires complete spin and magnetic-force arrays.");
      state.field(local_atoms).fill_async(0.0, local_atoms.stream);
      if (fire.relax_atoms_) {
        local_atoms.copy(local_atoms.position, atom_data.unwrapped_position.data());
      } else {
        local_atoms.copy(local_atoms.position, atom_data.position_per_atom.data());
        if (atom_data.position_image.size())
          atom_data.position_image.copy_to_device_async(images.data(p), local_atoms.stream);
      }
      initialize_radius<<<local_atoms.blocks, BLOCK, 0, local_atoms.stream>>>(
        local_atoms.n, atom_data.spin_per_atom.data(), local_atoms.radius);
      GPU_CHECK_KERNEL
    }
  }

  void save_state()
  {
    saved_box = box;
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      if (!local_atoms.n)
        continue;
      local_atoms.copy(local_atoms.saved, local_atoms.atom.spin_per_atom.data());
      if (fire.relax_atoms_)
        local_atoms.copy(local_atoms.saved_position, local_atoms.position);
    }
  }

  void restore_state()
  {
    box = saved_box;
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      if (!local_atoms.n)
        continue;
      local_atoms.copy(local_atoms.atom.spin_per_atom.data(), local_atoms.saved);
      if (fire.relax_atoms_)
        local_atoms.copy(local_atoms.position, local_atoms.saved_position);
    }
  }

  bool evaluate(bool trial = false)
  {
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      if (!local_atoms.n)
        continue;
      if (fire.relax_atoms_)
        local_atoms.copy(local_atoms.atom.position_per_atom.data(), local_atoms.position);
      local_atoms.atom.position_image.fill_async(0, local_atoms.stream);
    }
    if (trial && multi && fire.relax_atoms_) {
      double invalid;
      fire.combine(atom, 1, &invalid, nullptr);
      if (invalid)
        return false;
      force.compute_on_partition_streams(box);
    } else {
      force.compute(box, atom, group);
    }
    state.update();
    if (!fire.relax_atoms_)
      images.update();
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      if (!local_atoms.n)
        continue;
      auto& gradient = local_atoms.buffer.gradient;
      const size_t size = 3 * static_cast<size_t>(local_atoms.n);
      if (gradient.size() < size)
        gradient.resize(size);
      project_force<<<local_atoms.blocks, BLOCK, 0, local_atoms.stream>>>(
        local_atoms.n,
        fire.fixed_magnitude_,
        local_atoms.atom.spin_per_atom.data(),
        local_atoms.radius,
        local_atoms.atom.mforce_per_atom.data(),
        gradient.data(),
        local_atoms.velocity);
      GPU_CHECK_KERNEL
    }
    return true;
  }

  void collect(Local& local_atoms)
  {
    auto& buffer = local_atoms.buffer;
    auto& atom_data = local_atoms.atom;
    const auto stream = local_atoms.stream;
    auto& output = fire.totals_[local_atoms.index];
    int blocks = 1;
    if (local_atoms.blocks >= 16) {
      if (!buffer.max_blocks) {
        gpuDeviceProp device;
        CHECK(gpuGetDeviceProperties(&device, output.device_id()));
        buffer.max_blocks = 4 * device.multiProcessorCount;
      }
      blocks = std::min(local_atoms.blocks, buffer.max_blocks);
      const size_t size = (fire.relax_atoms_ ? 15 : NUM_STATS) * blocks;
      if (buffer.partial.size() < size)
        buffer.partial.resize(size);
    }
    double* totals = output.data();
    double* partial = buffer.partial.data();
    collect_stats<<<blocks, BLOCK, 0, stream>>>(
      fire.fixed_magnitude_,
      local_atoms.n,
      atom_data.spin_per_atom.data(),
      atom_data.mforce_per_atom.data(),
      atom_data.potential_per_atom.data(),
      buffer.gradient.data(),
      local_atoms.velocity,
      local_atoms.saved,
      blocks > 1 ? partial : totals);
    GPU_CHECK_KERNEL
    if (blocks > 1) {
      reduce_partials<NUM_STATS, 4, 7><<<1, BLOCK, 0, stream>>>(blocks, partial, totals);
      GPU_CHECK_KERNEL
    }
    if (!fire.relax_atoms_)
      return;
    totals += NUM_STATS;
    collect_lattice_stats<<<blocks, BLOCK, 0, stream>>>(
      local_atoms.n,
      local_atoms.position,
      local_atoms.saved_position,
      atom_data.force_per_atom.data(),
      local_atoms.lattice_velocity,
      atom_data.virial_per_atom.data(),
      blocks > 1 ? partial : totals);
    GPU_CHECK_KERNEL
    if (blocks > 1) {
      reduce_partials<15, 3, 6><<<1, BLOCK, 0, stream>>>(blocks, partial, totals);
      GPU_CHECK_KERNEL
    }
  }

  void measure()
  {
    const int width = NUM_STATS + (fire.relax_atoms_ ? 15 : 0);
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      if (!local_atoms.n)
        continue;
      collect(local_atoms);
      fire.collect(p, width, local_atoms.stream);
    }
    fire.combine(
      atom, width, stats, nullptr, {4, 5, 6, NUM_STATS + 3, NUM_STATS + 4, NUM_STATS + 5});
    const double* lattice_stats = stats + NUM_STATS;
    for (int k = 0; k < 3; ++k) {
      spin_stats[k] = stats[k + 1];
      stats[k + 1] += stats[k + 7];
    }
    if (fire.relax_atoms_) {
      mechanical_g2 = lattice_stats[0];
      mechanical_v2 = lattice_stats[1];
      stats[1] += lattice_stats[0];
      stats[2] += lattice_stats[1];
      stats[3] += lattice_stats[2];
      stats[5] = std::max(stats[5], lattice_stats[4]);
      stats[6] = std::max(stats[6], lattice_stats[5]);
      max_force = lattice_stats[3];
      max_stress = 0;
      for (int k = 0; k < 9; ++k)
        max_stress =
          std::max(max_stress, std::abs(lattice_stats[6 + k]) / box.get_volume() * EV_A3_TO_GPA);
      if (fire.box_change_) {
        const int transpose_order[9] = {0, 6, 7, 3, 1, 8, 4, 5, 2};
        const double trace = (lattice_stats[6] + lattice_stats[7] + lattice_stats[8]) / 3;
        max_stress = 0;
        for (int k = 0; k < 9; ++k) {
          const double w = fire.hydrostatic_strain_ ? (k % 4 == 0 ? trace : 0)
                                                    : lattice_stats[6 + transpose_order[k]];
          max_stress = std::max(max_stress, std::abs(w) / box.get_volume() * EV_A3_TO_GPA);
          cell_force[k] = w / cell_scale;
          stats[1] += cell_force[k] * cell_force[k];
          stats[2] += cell_velocity[k] * cell_velocity[k];
          mechanical_g2 += cell_force[k] * cell_force[k];
          mechanical_v2 += cell_velocity[k] * cell_velocity[k];
          stats[3] += cell_force[k] * cell_velocity[k];
          stats[6] = std::max(
            stats[6],
            std::abs(box.cpu_h[k] - saved_box.cpu_h[k]) /
              std::max(1.0, std::max(std::abs(box.cpu_h[k]), std::abs(saved_box.cpu_h[k]))));
        }
      }
    }
    for (int k = 0; k < width; ++k)
      if (!std::isfinite(stats[k]))
        stats[5] = 1;
  }

  void report(int step, double dt) const
  {
    printf(
      "spin_fire step %d energy %.16e max_mforce %.9e dt %.6e", step, stats[0], sqrt(stats[4]), dt);
    if (fire.relax_atoms_)
      printf(" max_force %.9e max_stress_GPa %.9e", max_force, max_stress);
    printf("\n");
  }

  double residual() const
  {
    double result = sqrt(stats[4]) / fire.force_tolerance_;
    if (fire.relax_atoms_)
      result = std::max(result, max_force / fire.force_tolerance_);
    if (fire.box_change_)
      result = std::max(result, max_stress / stress_tolerance_gpa_);
    return result;
  }

  void reset_velocity()
  {
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      if (!local_atoms.n)
        continue;
      const size_t bytes = 3 * sizeof(double) * local_atoms.n;
      CHECK(gpuMemsetAsync(local_atoms.velocity, 0, bytes, local_atoms.stream));
      if (fire.relax_atoms_)
        CHECK(gpuMemsetAsync(local_atoms.lattice_velocity, 0, bytes, local_atoms.stream));
    }
    for (double& v : cell_velocity)
      v = 0;
  }

  void advance_velocity(double dt)
  {
    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      const int n = local_atoms.n;
      if (!n)
        continue;
      const int blocks = (3 * n + BLOCK - 1) / BLOCK;
      kick<<<blocks, BLOCK, 0, local_atoms.stream>>>(
        n, dt, local_atoms.buffer.gradient.data(), local_atoms.velocity);
      GPU_CHECK_KERNEL
      if (fire.relax_atoms_) {
        kick<<<blocks, BLOCK, 0, local_atoms.stream>>>(
          n, dt, local_atoms.atom.force_per_atom.data(), local_atoms.lattice_velocity);
        GPU_CHECK_KERNEL
      }
    }
    if (fire.box_change_)
      for (int k = 0; k < 9; ++k)
        cell_velocity[k] += dt * cell_force[k];
  }

  bool move(double dt, double alpha)
  {
    const double ratio = mechanical_g2 > 0 ? sqrt(mechanical_v2 / mechanical_g2) : 0.0;
    FIRE_Strain strain = {};
    if (fire.box_change_) {
      double strain2 = 0;
      for (int k = 0; k < 9; ++k) {
        cell_velocity[k] = (1 - alpha) * cell_velocity[k] + alpha * ratio * cell_force[k];
        strain.h[k] = dt * cell_velocity[k] / cell_scale;
        strain2 += strain.h[k] * strain.h[k];
      }
      const double scale = strain2 > 0 ? std::min(1.0, max_cell_strain_ / sqrt(strain2)) : 1.0;
      for (int k = 0; k < 9; ++k) {
        strain.h[k] *= scale;
        cell_velocity[k] *= scale;
      }
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          box.cpu_h[3 * i + j] = saved_box.cpu_h[3 * i + j];
          for (int k = 0; k < 3; ++k)
            box.cpu_h[3 * i + j] += strain.h[3 * i + k] * saved_box.cpu_h[3 * k + j];
        }
      if (multi && !multi->check_box(box, true))
        return false;
      box.get_inverse();
    }

    for (int p = 0; p < count; ++p) {
      Local local_atoms(*this, p);
      const int n = local_atoms.n;
      if (!n)
        continue;
      if (fire.relax_atoms_) {
        double* invalid = multi ? fire.totals_[p].data() : nullptr;
        if (invalid)
          CHECK(gpuMemsetAsync(invalid, 0, sizeof(double), local_atoms.stream));
        move_atoms<<<local_atoms.blocks, BLOCK, 0, local_atoms.stream>>>(
          n,
          dt,
          alpha,
          ratio,
          max_atom_displacement_,
          local_atoms.atom.force_per_atom.data(),
          strain,
          invalid,
          local_atoms.lattice_velocity,
          local_atoms.position);
        GPU_CHECK_KERNEL
        if (multi)
          fire.collect(p, 1, local_atoms.stream);
      }
      move_spins<<<local_atoms.blocks, BLOCK, 0, local_atoms.stream>>>(
        n,
        fire.fixed_magnitude_,
        dt,
        alpha,
        spin_stats[0] > 0 ? sqrt(spin_stats[1] / spin_stats[0]) : 0.0,
        stats[7] > 0 ? sqrt(stats[8] / stats[7]) : 0.0,
        max_spin_angle_,
        max_spin_displacement_,
        local_atoms.radius,
        local_atoms.buffer.gradient.data(),
        local_atoms.velocity,
        local_atoms.atom.spin_per_atom.data());
      GPU_CHECK_KERNEL
    }
    return true;
  }

  void finish()
  {
    if (!fire.relax_atoms_) {
      for (int p = 0; p < count; ++p) {
        Local local_atoms(*this, p);
        if (!local_atoms.n)
          continue;
        local_atoms.copy(local_atoms.atom.position_per_atom.data(), local_atoms.position);
        if (local_atoms.atom.position_image.size())
          local_atoms.atom.position_image.copy_from_device_async(
            images.data(p), local_atoms.stream);
      }
    }
    if (multi) {
      if (fire.relax_atoms_) {
        multi->update_unwrapped_position(box);
        multi->gather(&Atom::position_per_atom, atom.cpu_position_per_atom);
      }
      multi->gather(&Atom::spin_per_atom, atom.cpu_spin_per_atom);
    } else {
      if (fire.relax_atoms_) {
        atom.update_unwrapped_position(box);
        atom.position_per_atom.copy_to_host(atom.cpu_position_per_atom.data());
      }
      atom.cpu_spin_per_atom.resize(atom.spin_per_atom.size());
      atom.spin_per_atom.copy_to_host(atom.cpu_spin_per_atom.data());
    }
  }
};

void Minimizer_Spin_FIRE::compute(
  Force& force, Box& box, Atom& atom, GPU_Vector<double>&, std::vector<Group>& group)
{
  CHECK(gpuSetDevice(0));
  multi_ = force.multigpu();
  Workspace work(*this, force, box, atom, group);
  double dt = dt_0_, alpha = alpha_start_;
  const double dt_max = relax_atoms_ ? dt_max_joint_ : dt_max_spin_;
  int positive = 0, nonfinite_retries = 0, power_resets = 0, steps = 0, tiny_updates = 0;
  const int interval = std::max(1, number_of_steps_ / 20);
  work.save_state();
  work.evaluate();
  work.measure();
  const auto& stats = work.stats;
  if (stats[5])
    PRINT_INPUT_ERROR("Spin FIRE encountered a non-finite initial state.");
  printf(
    "\nSpin FIRE: %s magnitude; %s; tolerance %.9e eV/mu_B.\n",
    fixed_magnitude_ ? "fixed" : "variable",
    relax_atoms_ ? (box_change_ ? "joint atoms/spins/cell" : "joint atoms/spins; fixed cell")
                 : "fixed lattice",
    force_tolerance_);
  if (relax_atoms_)
    printf(
      "Atomic force tolerance %.9e eV/A; cell stress tolerance %.9e GPa; hydrostatic_strain %d.\n",
      force_tolerance_,
      stress_tolerance_gpa_,
      int(hydrostatic_strain_));
  work.report(0, dt);
  double progress_residual = work.residual();
  int last_progress = 0;
  const char* reason = "maximum_steps";
  const char* stagnation = "none";
  for (; steps < number_of_steps_;) {
    if (work.residual() <= 1) {
      reason = "converged";
      break;
    }
    if (dt < dt_min_) {
      reason = "stalled";
      stagnation = "time_step_floor";
      break;
    }
    work.save_state();
    ++steps;
    work.advance_velocity(dt);
    work.measure();
    if (stats[5])
      PRINT_INPUT_ERROR("Spin FIRE encountered non-finite fictitious velocities.");
    if (stats[3] <= 0) {
      work.reset_velocity();
      dt *= f_dec_;
      alpha = alpha_start_;
      positive = 0;
      ++power_resets;
    } else {
      const bool valid = work.move(dt, alpha) && work.evaluate(true);
      if (valid)
        work.measure();
      if (!valid || stats[5]) {
        work.restore_state();
        work.reset_velocity();
        dt *= f_dec_;
        alpha = alpha_start_;
        positive = 0;
        ++nonfinite_retries;
        tiny_updates = 0;
        work.evaluate();
        work.measure();
        if (stats[5])
          PRINT_INPUT_ERROR("Spin FIRE could not restore a finite state.");
      } else {
        tiny_updates =
          stats[6] <= tiny_update_epsilon_factor_ * std::numeric_limits<double>::epsilon()
            ? tiny_updates + 1
            : 0;
        if (++positive > N_min_) {
          dt = std::min(dt * f_inc_, dt_max);
          alpha *= f_alpha_;
        }
      }
    }
    const double current_residual = work.residual();
    if (current_residual < residual_progress_ratio_ * progress_residual) {
      progress_residual = current_residual;
      last_progress = steps;
    }
    if (steps % interval == 0)
      work.report(steps, dt);
    if (current_residual <= 1) {
      reason = "converged";
      break;
    }
    if (tiny_updates >= max_tiny_updates_ || steps - last_progress >= max_steps_without_progress_) {
      reason = "stalled";
      stagnation = tiny_updates >= max_tiny_updates_
                     ? (relax_atoms_ ? "unresolved_updates" : "unresolved_spin_updates")
                     : "no_residual_progress";
      break;
    }
  }
  if (work.residual() <= 1)
    reason = "converged";
  work.report(steps, dt);
  printf(
    "Spin FIRE finished: %s; steps %d; power_resets %d; nonfinite_retries %d; stagnation %s.\n",
    reason,
    steps,
    power_resets,
    nonfinite_retries,
    stagnation);
  work.finish();
}
