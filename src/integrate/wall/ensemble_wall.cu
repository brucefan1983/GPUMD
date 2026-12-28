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
  Shuning Pan: Initial implementation.
  Zheyong Fan: Corrected harmonic wall forces and moving mirror reflections.
------------------------------------------------------------------------------*/

#include "ensemble_wall.cuh"
#include "integrate/verlet.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

static __global__ void gpu_find_wall(
  int n, bool piston, double left, double right, signed char* wall, const double* position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    wall[i] = position[i] > right ? 1 : (piston && position[i] < left ? -1 : 0);
}

static __global__ void gpu_wall_verlet(
  const bool is_step1,
  const int number_of_particles,
  EnsembleType type,
  double vp,
  double k,
  double wall_pos_left,
  const signed char* wall,
  const double time_step,
  const double* g_mass,
  double* g_x,
  double* g_y,
  double* g_z,
  double* g_vx,
  double* g_vy,
  double* g_vz,
  double* g_fx,
  const double* g_fy,
  const double* g_fz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    if (!is_step1 && type == EnsembleType::WALL_HARMONIC && g_x[i] < wall_pos_left)
      g_fx[i] += k * (wall_pos_left - g_x[i]);
    const double time_step_half = time_step * 0.5;
    double vx = g_vx[i];
    double vy = g_vy[i];
    double vz = g_vz[i];
    const double mass_inv = 1.0 / g_mass[i];
    if (wall[i] > 0) {
      vx = 0;
      vy = 0;
      vz = 0;
    } else if (wall[i] < 0) {
      vx = vp;
      vy = 0;
      vz = 0;
    } else {
      vx = verlet_velocity(vx, g_fx[i], mass_inv, time_step_half);
      vy = verlet_velocity(vy, g_fy[i], mass_inv, time_step_half);
      vz = verlet_velocity(vz, g_fz[i], mass_inv, time_step_half);
    }
    g_vx[i] = vx;
    g_vy[i] = vy;
    g_vz[i] = vz;

    if (is_step1) {
      g_x[i] += vx * time_step;
      g_y[i] += vy * time_step;
      g_z[i] += vz * time_step;
      if (type == EnsembleType::WALL_MIRROR && g_x[i] < wall_pos_left) {
        g_x[i] = 2 * wall_pos_left - g_x[i];
        g_vx[i] = 2 * vp - g_vx[i];
      }
    }
    if (type == EnsembleType::WALL_HARMONIC && g_x[i] < 0) {
      g_x[i] = -g_x[i];
      g_vx[i] = -g_vx[i];
    }
  }
}

Ensemble_Wall::Ensemble_Wall(EnsembleType wall_type, const std::vector<std::string>& tokens)
{
  type = wall_type;
  const int num_params = tokens.size();
  bool vp_given = false;
  int i = 2;
  while (i < num_params) {
    if (tokens[i] == "vp") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for vp keyword.");
      if (!is_valid_real(tokens[i + 1], &vp_))
        PRINT_INPUT_ERROR("Wrong inputs for vp keyword.");
      vp_given = true;
      i += 2;
    } else if (type == EnsembleType::WALL_HARMONIC && tokens[i] == "k") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for k keyword.");
      if (!is_valid_real(tokens[i + 1], &k_))
        PRINT_INPUT_ERROR("Wrong inputs for k keyword.");
      i += 2;
    } else if (type == EnsembleType::WALL_PISTON && tokens[i] == "thickness") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for thickness keyword.");
      if (!is_valid_real(tokens[i + 1], &thickness_))
        PRINT_INPUT_ERROR("Wrong inputs for thickness keyword.");
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Unknown keyword.");
    }
  }
  if (!vp_given) {
    PRINT_INPUT_ERROR("Missing piston velocity vp.");
  }
  printf("Piston velocity: %f km/s.\n", vp_);
  vp_ = vp_ / 100 * TIME_UNIT_CONVERSION;
  if (type == EnsembleType::WALL_PISTON)
    printf("The thickness of fixed wall: %f Ang.\n", thickness_);
}

void Ensemble_Wall::initialize_before_first_step(
  const double, const int, const std::vector<Group>&, Box& box, Atom& atom, GPU_Vector<double>&)
{
  wall_pos_left_ = 0.0;
  wall_.initialize(get_local_atoms(atom));
  for (auto local_atoms : get_local_atoms(atom)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_find_wall<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      n,
      type == EnsembleType::WALL_PISTON,
      thickness_,
      box.cpu_h[0] - thickness_,
      wall_.data(local_atoms.index),
      local_atoms.atom.position_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Ensemble_Wall::compute1(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>&,
  Box&,
  Atom& atoms,
  GPU_Vector<double>&)
{
  if (type != EnsembleType::WALL_PISTON)
    wall_pos_left_ += time_step * vp_;
  propagate(true, time_step, atoms);
}

void Ensemble_Wall::compute2(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>&,
  Box&,
  Atom& atoms,
  GPU_Vector<double>&,
  Force&)
{
  propagate(false, time_step, atoms);
}

void Ensemble_Wall::propagate(bool first_step, double time_step, Atom& atom)
{
  wall_.update();
  for (auto local_atoms : get_local_atoms(atom)) {
    auto& atoms = local_atoms.atom;
    const int n = atoms.number_of_atoms;
    if (!n)
      continue;
    gpu_wall_verlet<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      first_step,
      n,
      type,
      vp_,
      k_,
      wall_pos_left_,
      wall_.data(local_atoms.index),
      time_step,
      atoms.mass.data(),
      atoms.position_per_atom.data(),
      atoms.position_per_atom.data() + n,
      atoms.position_per_atom.data() + 2 * n,
      atoms.velocity_per_atom.data(),
      atoms.velocity_per_atom.data() + n,
      atoms.velocity_per_atom.data() + 2 * n,
      atoms.force_per_atom.data(),
      atoms.force_per_atom.data() + n,
      atoms.force_per_atom.data() + 2 * n);
    GPU_CHECK_KERNEL
  }
}
