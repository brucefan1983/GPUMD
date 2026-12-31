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
References:
  Phys. Rev. Lett. 97, 170201 (2006).
  Comput. Mater. Sci. 175, 109584 (2020).

Major contributors:
  Shuning Pan: Initial implementation.
  Zheyong Fan: Fixed-cell relaxation with final virial for elastic constants.
------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "minimizer_fire.cuh"
#include "model/local_atoms.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>

static __global__ void reduce_products(
  int size,
  const double* force,
  const double* velocity,
  FIRE_Cell cell,
  bool include_cell,
  double* totals)
{
  const int t = threadIdx.x;
  const int column = blockIdx.x;
  __shared__ double sums[1024];
  double sum = 0;
  const int count = size + (include_cell ? 9 : 0);
  for (int i = t; i < count; i += 1024) {
    const double v = i < size ? velocity[i] : cell.velocity[i - size];
    const double f = i < size ? force[i] : cell.force[i - size];
    sum += __dmul_rn(column == 1 ? f : v, column == 2 ? v : f);
  }
  sums[t] = sum;
  __syncthreads();
  for (int offset = 512; offset; offset >>= 1) {
    if (t < offset)
      sums[t] += sums[t + offset];
    __syncthreads();
  }
  if (!t)
    totals[column] = sums[0];
}

template <bool VariableCell>
static __global__ void move_atoms(
  int n,
  double dt,
  double factor,
  double mix,
  bool reset,
  FIRE_Strain strain,
  const double* force,
  double* velocity,
  double* position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const double x = position[i], y = position[n + i], z = position[2 * n + i];
  for (int d = 0; d < 3; ++d) {
    const int j = d * n + i;
    const double v = velocity[j];
    const double f = force[j];
    const double kick = (reset ? 0.0 : v) + __dmul_rn(dt / 5.0, f);
    const double next = __dmul_rn(factor, kick) + __dmul_rn(mix, f);
    velocity[j] = next;
    double r = position[j];
    if (VariableCell) {
      const double* h = strain.h + 3 * d;
      const double dr = h[0] * x + h[1] * y + h[2] * z;
      position[j] = r + dt * next + dr;
    } else {
      if (reset)
        r += __dmul_rn(-0.5 * dt, v);
      position[j] = r + __dmul_rn(dt, next);
    }
  }
}

void Minimizer_FIRE::Step::adapt(bool reset, bool cell)
{
  const double dt_0 = 1.0 / TIME_UNIT_CONVERSION;
  const double dt_min = 0.02 * dt_0;
  const double dt_max = 10.0 * dt_0;
  if (reset) {
    const double next = dt * 0.5;
    dt = cell ? std::max(next, dt_min) : (next > dt_min ? next : dt);
    alpha = 0.25;
    positive = 0;
  } else {
    if (positive > 20) {
      const double next = dt * 1.1;
      dt = cell ? std::min(next, dt_max) : (next < dt_max ? next : dt);
      alpha *= 0.99;
    }
    ++positive;
  }
}

void Minimizer_FIRE::initialize_fire(bool replica, bool cell)
{
  initialize_reduction(cell ? 11 : 3, replica);
}

void Minimizer_FIRE::reset_velocity(Atom& atom, gpuStream_t stream)
{
  const auto atoms = get_local_atoms(atom, stream);
  velocity_.initialize(atoms, 3);
  for (auto local_atoms : atoms)
    velocity_.field(local_atoms).fill_async(0.0, local_atoms.stream);
}

bool Minimizer_FIRE::advance(
  Atom& atom, GPU_Vector<double>& position, Step& control, gpuStream_t stream, Cell* cell)
{
  bool include_cell = cell != nullptr;
  for (auto local_atoms : get_local_atoms(atom, stream)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    const int p = local_atoms.index;
    reduce_products<<<3, 1024, 0, local_atoms.stream>>>(
      3 * n,
      local_atoms.atom.force_per_atom.data(),
      velocity_.data(p),
      include_cell ? cell->state : FIRE_Cell{},
      include_cell,
      totals_[p].data());
    GPU_CHECK_KERNEL
    collect(p, 3, local_atoms.stream);
    include_cell = false;
  }
  double products[3];
  combine(atom, 3, products, stream);
  const bool reset = !(products[0] > 0);
  control.adapt(reset, cell != nullptr);
  const double force_norm = std::sqrt(products[1]);
  const double velocity_norm = reset ? 0.0 : std::sqrt(products[2]);
  const double dt = control.dt;
  const double factor = 1 - control.alpha;
  const double mix =
    force_norm > (cell ? 1e-12 : 0.0) ? control.alpha * velocity_norm / force_norm : 0.0;

  FIRE_Strain strain = {};
  if (cell) {
    strain = cell->move(reset, dt, factor, mix);
  }
  for (auto local_atoms : get_local_atoms(atom, stream)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    const int blocks = (n - 1) / 128 + 1;
    const double* f = local_atoms.atom.force_per_atom.data();
    double* v = velocity_.data(local_atoms.index);
    double* r = local_atoms.global_id ? local_atoms.atom.position_per_atom.data() : position.data();
    if (cell)
      move_atoms<true>
        <<<blocks, 128, 0, local_atoms.stream>>>(n, dt, factor, mix, reset, strain, f, v, r);
    else
      move_atoms<false>
        <<<blocks, 128, 0, local_atoms.stream>>>(n, dt, factor, mix, reset, strain, f, v, r);
    GPU_CHECK_KERNEL
  }
  return cell != nullptr || products[1] > 0.0;
}

bool Minimizer_FIRE::step_fixed(
  const Properties& values,
  int step,
  bool verbose,
  Atom& atom,
  GPU_Vector<double>& position,
  Step& control,
  gpuStream_t stream)
{
  const bool converged = values.force_max < force_tolerance_;
  if (verbose && (step == 0 || (step + 1) % output_interval() == 0 || converged))
    printf(
      "    step %d: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
      step == 0 ? 0 : step + 1,
      values.energy,
      values.force_max);
  return converged || !advance(atom, position, control, stream);
}

void Minimizer_FIRE::compute(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group)
{
  relax_fixed(force, box, atom, position_per_atom, group, false);
}

Minimizer::Properties Minimizer_FIRE::relax_fixed(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group,
  bool final_virial)
{
  initialize_fire(false, final_virial);
  reset_velocity(atom);
  Step control;
  Properties values = {};
  printf("\nEnergy minimization started.\n");
  int step = 0;
  for (; step < number_of_steps_; ++step) {
    values = evaluate(force, box, atom, position_per_atom, group);
    if (final_virial && (!std::isfinite(values.force_max) || !std::isfinite(values.energy)))
      break;
    if (step_fixed(values, step, true, atom, position_per_atom, control))
      break;
  }
  if (final_virial) {
    values = step == number_of_steps_ ? evaluate(force, box, atom, position_per_atom, group, true)
                                      : measure(atom, true);
  }
  printf("Energy minimization finished.\n");
  return values;
}
