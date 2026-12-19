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
The NVE ensemble integrator.

Major contributors:
  Shuning Pan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_msst.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{
static __global__ void gpu_get_vsum(const int N, const double* g_vector, double* g_scalar)
{
  //<<<1, 1024>>>
  int tid = threadIdx.x;
  int batch, n;
  int number_of_batches = (N - 1) / 1024 + 1;
  double vector1, vector2, vector3;
  __shared__ double s_data[1024];
  s_data[tid] = 0.0;

  for (batch = 0; batch < number_of_batches; batch++) {
    n = tid + batch * 1024;
    if (n < N) {
      vector1 = g_vector[n];
      vector2 = g_vector[n + N];
      vector3 = g_vector[n + 2 * N];
      s_data[tid] += vector1 * vector1 + vector2 * vector2 + vector3 * vector3;
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    g_scalar[0] = s_data[0];
  }
}

static __global__ void gpu_msst_v(
  const int N,
  const double* g_f,
  double* g_velocity,
  const double* g_mass,
  const double mu,
  const int shock_direction,
  const double omega,
  const double* g_vsum,
  const double volume,
  double dthalf)
{
  const int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < N) {
    const double vsum = g_vsum[0];
    double mass = g_mass[n];
    double mass_inv = 1.0 / mass;
    double C[3] = {g_f[n] * mass_inv, g_f[n + N] * mass_inv, g_f[n + 2 * N] * mass_inv};
    const double tmp = omega * omega * mu / (vsum * mass * volume);
    double D[3] = {tmp, tmp, tmp};
    D[shock_direction] -= 2.0 * omega / volume;
    for (int i = 0; i < 3; i++) {
      if (fabs(dthalf * D[i]) > 1.0e-06) {
        const double expd = exp(D[i] * dthalf);
        g_velocity[n + i * N] = expd * (C[i] + D[i] * g_velocity[n + i * N] - C[i] / expd) / D[i];
      } else {
        g_velocity[n + i * N] =
          g_velocity[n + i * N] + (C[i] + D[i] * g_velocity[n + i * N]) * dthalf +
          0.5 * (D[i] * D[i] * g_velocity[n + i * N] + C[i] * D[i]) * dthalf * dthalf;
      }
    }
  }
}

static __global__ void
gpu_remap(const int N, const double dilation, double* g_position, double* g_velocity)
{
  const int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < N) {
    g_position[n] = g_position[n] * dilation;
    g_velocity[n] = g_velocity[n] * dilation;
  }
}
} // namespace

Ensemble_MSST::Ensemble_MSST(const std::vector<std::string>& tokens)
{
  const int num_params = tokens.size();
  // the first 2 keywords must be <direction> <vs>
  if (num_params < 4) {
    PRINT_INPUT_ERROR("ensemble msst requires a direction and a shock velocity.");
  }
  if (tokens[2] == "x") {
    shock_direction = 0;
  } else if (tokens[2] == "y") {
    shock_direction = 1;
  } else if (tokens[2] == "z") {
    shock_direction = 2;
  } else {
    PRINT_INPUT_ERROR("Shock direction should be x or y or z.");
  }
  if (!is_valid_real(tokens[3], &vs))
    PRINT_INPUT_ERROR("Invalid shock velocity value.");

  bool qmass_given = false;
  bool mu_given = false;
  int i = 4;
  while (i < num_params) {
    if (tokens[i] == "qmass") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for qmass keyword.");
      if (!is_valid_real(tokens[i + 1], &qmass) || qmass <= 0.0)
        PRINT_INPUT_ERROR("Invalid qmass value.");
      qmass_given = true;
      i += 2;
    } else if (tokens[i] == "mu") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for mu keyword.");
      if (!is_valid_real(tokens[i + 1], &mu) || mu < 0.0)
        PRINT_INPUT_ERROR("Invalid mu value.");
      mu_given = true;
      i += 2;
    } else if (tokens[i] == "tscale") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tscale keyword.");
      if (!is_valid_real(tokens[i + 1], &tscale) || tscale < 0.0 || tscale >= 1.0)
        PRINT_INPUT_ERROR("Invalid tscale value.");
      i += 2;
    } else if (tokens[i] == "p0") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for p0 keyword.");
      if (!is_valid_real(tokens[i + 1], &p0))
        PRINT_INPUT_ERROR("Invalid p0 value.");
      p0 /= PRESSURE_UNIT_CONVERSION;
      p0_given = true;
      i += 2;
    } else if (tokens[i] == "v0") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for v0 keyword.");
      if (!is_valid_real(tokens[i + 1], &v0) || v0 <= 0.0)
        PRINT_INPUT_ERROR("Invalid v0 value.");
      v0_given = true;
      i += 2;
    } else if (tokens[i] == "e0") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for e0 keyword.");
      if (!is_valid_real(tokens[i + 1], &e0))
        PRINT_INPUT_ERROR("Invalid e0 value.");
      e0_given = true;
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Wrong input parameters.");
    }
  }

  if (!qmass_given || !mu_given) {
    PRINT_INPUT_ERROR("ensemble msst requires both qmass and mu.");
  }

  printf(
    "Performing MSST simulation in direction %d with shock velocity = %f, qmass = %f, mu = %f\n",
    shock_direction,
    vs,
    qmass,
    mu);
  vs *= 0.01;
  vs *= TIME_UNIT_CONVERSION;
}

void Ensemble_MSST::find_thermo(
  const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo)
{
  Ensemble::find_thermo(box.get_volume(), group, atom, thermo);
  thermo.copy_to_host(thermo_cpu.data());
  ke = 1.5 * kB * N * thermo_cpu[0];
  etotal = ke + thermo_cpu[1];
  vol = box.get_volume();
  p_current = thermo_cpu[shock_direction + 2];
}

void Ensemble_MSST::init(
  const Box& box, const std::vector<Group>& group, Atom& atom, GPU_Vector<double>& thermo)
{
  if (
    (shock_direction == 0 && !(box.cpu_h[3] == 0 && box.cpu_h[6] == 0)) ||
    (shock_direction == 1 && !(box.cpu_h[1] == 0 && box.cpu_h[7] == 0)) ||
    (shock_direction == 2 && !(box.cpu_h[2] == 0 && box.cpu_h[5] == 0)))
    PRINT_INPUT_ERROR("You are using a trilinic box. The axis in the shock direction must be "
                      "perpendicular to the plane.\n");

  N = atom.number_of_atoms;
  dthalf = initial_time_step / 2;
  thermo_cpu.resize(thermo.size());
  gpu_vsum.resize(partition_count());
  gpu_v_backup.resize(partition_count());
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    gpu_vsum[p].resize(1);
  }
  find_thermo(box, group, atom, thermo);
  if (!v0_given)
    v0 = vol;
  if (!e0_given)
    e0 = etotal;
  if (!p0_given)
    p0 = p_current;
  printf("    MSST V0: %g A^3, E0: %g eV, P0: %g GPa\n", v0, e0, p0 * PRESSURE_UNIT_CONVERSION);

  // compute total mass
  for (const double mass : atom.cpu_mass)
    total_mass += mass;

  omega = -sqrt(tscale * total_mass / qmass * ke);

  scale_velocity_global(sqrt(1.0 - tscale), atom.velocity_per_atom);

  printf("    Initial strain rate %f, reduce temperature by %f\n", omega / v0, tscale);
}

void Ensemble_MSST::get_vsum(const Atom& atom)
{
  if (!multigpu_) {
    gpu_get_vsum<<<1, 1024>>>(N, atom.velocity_per_atom.data(), gpu_vsum[0].data());
    GPU_CHECK_KERNEL
    return;
  }
  auto& multi = *multigpu_;
  double total = 0;
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    if (!part.atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    gpu_get_vsum<<<1, 1024, 0, part.stream.get()>>>(
      part.atom.number_of_atoms, part.atom.velocity_per_atom.data(), gpu_vsum[p].data());
    GPU_CHECK_KERNEL
    part.stream.synchronize();
    double local;
    gpu_vsum[p].copy_to_host(&local);
    total += local;
  }
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    gpu_detail::Device_Guard guard(multi.device_id(p));
    gpu_vsum[p].copy_from_host(&total);
    CHECK(gpuStreamSynchronize(nullptr));
  }
}

void Ensemble_MSST::remap(const double dilation, Box& box, Atom& atom)
{
  box.cpu_h[shock_direction * 4] *= dilation;
  box.get_inverse();

  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_remap<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
      n,
      dilation,
      local.atom.position_per_atom.data() + shock_direction * n,
      local.atom.velocity_per_atom.data() + shock_direction * n);
    GPU_CHECK_KERNEL
  }
}

void Ensemble_MSST::get_conserved(
  const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo)
{
  find_thermo(box, group, atom, thermo);

  // compute msst energy
  e_msst = 0.5 * qmass * omega * omega / total_mass;
  e_msst -= 0.5 * total_mass * vs * vs * (1.0 - vol / v0) * (1.0 - vol / v0);
  e_msst -= p0 * (v0 - vol);

  // conserved quantity
  e_conserved = etotal + e_msst;

  dhugo = (0.5 * (p_current + p0) * (v0 - vol)) + e0 - etotal;
  dray = p_current - p0 - total_mass * vs * vs * (1.0 - vol / v0) / v0;

  e_conserved /= N;
  dhugo /= 3 * N * kB;
  dray *= PRESSURE_UNIT_CONVERSION;
}

void Ensemble_MSST::get_omega()
{
  // propagate the time derivative of the volume 1/2 step at fixed vol, r, rdot
  double p_msst = vs * vs * total_mass * (v0 - vol) / (v0 * v0);
  double A = total_mass * (p_current - p0 - p_msst) / qmass;
  double B = total_mass * mu / (qmass * vol);

  // prevent blow-up of the volume
  if (vol > v0 && A > 0.0)
    A = -A;

  // use Taylor expansion to avoid singularity at B = 0
  if (B * dthalf > 1.0e-06)
    omega = (omega + A * (exp(B * dthalf) - 1.0) / B) * exp(-B * dthalf);
  else
    omega = omega + (A - B * omega) * dthalf + 0.5 * (B * B * omega - A * B) * dthalf * dthalf;
}

void Ensemble_MSST::msst_v(Atom& atom)
{
  // propagate particle velocities 1/2 step
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_msst_v<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
      n,
      local.atom.force_per_atom.data(),
      local.atom.velocity_per_atom.data(),
      local.atom.mass.data(),
      mu,
      shock_direction,
      omega,
      gpu_vsum[p].data(),
      vol,
      dthalf);
    GPU_CHECK_KERNEL
  }
}

void Ensemble_MSST::initialize_run(const double time_step, Atom&, Box&, const std::vector<Group>&)
{
  initial_time_step = time_step;
}

void Ensemble_MSST::initialize_before_first_step(
  const double,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  init(box, group, atom, thermo);
}

void Ensemble_MSST::save_velocity(Atom& atom, bool restore)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    auto& v = local.atom.velocity_per_atom;
    if (!v.size())
      continue;
    auto& backup = gpu_v_backup[p];
    if (backup.size() != v.size())
      backup.resize(v.size());
    if (restore) {
      v.copy_from_device_async(backup.data(), local.stream);
    } else {
      backup.copy_from_device_async(v.data(), local.stream);
    }
  }
}

void Ensemble_MSST::compute1(
  const double,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  get_conserved(box, group, atom, thermo);
  get_omega();

  get_vsum(atom);
  save_velocity(atom, false);

  // propagate velocity sum 1/2 step by temporarily propagating the velocities
  msst_v(atom);
  get_vsum(atom);

  // reset the velocities
  save_velocity(atom, true);

  // propagate velocities 1/2 step using the new velocity sum
  msst_v(atom);

  // propagate the volume 1/2 step
  double vol1 = vol + omega * dthalf;

  // rescale positions and change box size
  remap(vol1 / vol, box, atom);

  velocity_verlet_x(initial_time_step, group, atom);

  // propagate the volume 1/2 step
  double vol2 = vol1 + omega * dthalf;

  // rescale positions and change box size
  remap(vol2 / vol1, box, atom);

  int output_interval = number_of_steps / 10;
  if (output_interval < 1)
    output_interval = 1;
  if (step == 0 || step % output_interval == 0) {
    printf(
      "    MSST conserved energy: %f eV/atom, dHugoniot: %f K, dRayleigh: %f GPa\n",
      e_conserved,
      dhugo,
      dray);
  }
}

void Ensemble_MSST::compute2(
  const double,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  get_conserved(box, group, atom, thermo);
  msst_v(atom);
  find_thermo(box, group, atom, thermo);
  get_omega();
}
