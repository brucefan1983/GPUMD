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
------------------------------------------------------------------------------*/

#include "ensemble_wall_piston.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{
static __global__ void gpu_find_wall(
  int number_of_atoms,
  double wall_pos_left,
  double wall_pos_right,
  unsigned char* wall_list_left,
  unsigned char* wall_list_right,
  double* position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_atoms) {
    wall_list_left[i] = (position[i] < wall_pos_left);
    wall_list_right[i] = (position[i] > wall_pos_right);
  }
}

static __global__ void gpu_velocity_verlet(
  const bool is_step1,
  const int number_of_particles,
  const double vp,
  unsigned char* left_wall_list,
  unsigned char* right_wall_list,
  const double g_time_step,
  const double* g_mass,
  double* g_x,
  double* g_y,
  double* g_z,
  double* g_vx,
  double* g_vy,
  double* g_vz,
  const double* g_fx,
  const double* g_fy,
  const double* g_fz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    const double time_step = g_time_step;
    const double time_step_half = time_step * 0.5;
    double vx = g_vx[i];
    double vy = g_vy[i];
    double vz = g_vz[i];
    const double mass_inv = 1.0 / g_mass[i];
    const double ax = g_fx[i] * mass_inv;
    const double ay = g_fy[i] * mass_inv;
    const double az = g_fz[i] * mass_inv;

    if (right_wall_list[i]) {
      vx = 0;
      vy = 0;
      vz = 0;
    } else if (left_wall_list[i]) {
      vx = vp;
      vy = 0;
      vz = 0;
    } else {
      vx += ax * time_step_half;
      vy += ay * time_step_half;
      vz += az * time_step_half;
    }
    g_vx[i] = vx;
    g_vy[i] = vy;
    g_vz[i] = vz;

    if (is_step1) {
      g_x[i] += vx * time_step;
      g_y[i] += vy * time_step;
      g_z[i] += vz * time_step;
    }
  }
}
} // namespace

Ensemble_wall_piston::Ensemble_wall_piston(const std::vector<std::string>& tokens)
{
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
    } else if (tokens[i] == "thickness") {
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
  printf("The thickness of fixed wall: %f Ang.\n", thickness_);
}

void Ensemble_wall_piston::init(Box& box, Atom& atom)
{
  gpu_right_wall_list_.initialize(multigpu_, atom.number_of_atoms);
  gpu_left_wall_list_.initialize(multigpu_, atom.number_of_atoms);
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const int N = local.atom.number_of_atoms;
    if (!N)
      continue;
    gpu_find_wall<<<(N - 1) / 128 + 1, 128, 0, local.stream>>>(
      N,
      thickness_,
      box.cpu_h[0] - thickness_,
      gpu_left_wall_list_.data(p),
      gpu_right_wall_list_.data(p),
      local.atom.position_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Ensemble_wall_piston::initialize_before_first_step(
  const double, const int, const std::vector<Group>&, Box& box, Atom& atom, GPU_Vector<double>&)
{
  init(box, atom);
}

void Ensemble_wall_piston::compute1(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>&,
  Box&,
  Atom& atoms,
  GPU_Vector<double>&)
{
  propagate(true, time_step, atoms);
}

void Ensemble_wall_piston::compute2(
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

void Ensemble_wall_piston::propagate(bool first_step, double time_step, Atom& atom)
{
  gpu_right_wall_list_.update(multigpu_);
  gpu_left_wall_list_.update(multigpu_);
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    auto& atoms = local.atom;
    const int n = atoms.number_of_atoms;
    if (!n)
      continue;
    gpu_velocity_verlet<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
      first_step,
      n,
      vp_,
      gpu_left_wall_list_.data(p),
      gpu_right_wall_list_.data(p),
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
