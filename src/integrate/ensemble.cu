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
The abstract base class (ABC) for the ensemble classes.

Major contributors:
  Zheyong Fan: Initial implementation.
  Shuning Pan: Separate position and velocity updates for MTTK integration.
------------------------------------------------------------------------------*/

#include "ensemble.cuh"
#include "npt_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include <cstring>
#define DIM 3

Ensemble::Ensemble() : energy_transferred{} {}

Ensemble::~Ensemble(void) = default;

void Ensemble::initialize_group_kinetic_energy_workspace(const int number_of_groups)
{
  group_kinetic_energy_cpu_.resize(number_of_groups);
  group_kinetic_energy_.resize(number_of_groups);
}

void Ensemble::initialize_group_com_velocity_workspace(const int number_of_groups)
{
  group_com_velocity_x_.resize(number_of_groups);
  group_com_velocity_y_.resize(number_of_groups);
  group_com_velocity_z_.resize(number_of_groups);
}

#ifdef USE_NEPCG
static __global__ void gpu_velocity_verlet_cg(
  const bool is_step1,
  const int number_of_groups,
  const int* group_size,
  const int* group_size_sum,
  const int* group_contents,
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
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g < number_of_groups) {
    const double time_step = g_time_step;
    const double time_step_half = time_step * 0.5;

    double vcx = 0.0;
    double vcy = 0.0;
    double vcz = 0.0;
    double mc = 0.0;
    for (int n = 0; n < group_size[g]; ++n) {
      int i = group_contents[group_size_sum[g] + n];
      double vx = g_vx[i];
      double vy = g_vy[i];
      double vz = g_vz[i];
      const double mass_inv = 1.0 / g_mass[i];
      const double ax = g_fx[i] * mass_inv;
      const double ay = g_fy[i] * mass_inv;
      const double az = g_fz[i] * mass_inv;
      vx += ax * time_step_half;
      vy += ay * time_step_half;
      vz += az * time_step_half;
      vcx += vx * g_mass[i];
      vcy += vy * g_mass[i];
      vcz += vz * g_mass[i];
      mc += g_mass[i];
    }
    vcx /= mc;
    vcy /= mc;
    vcz /= mc;

    for (int n = 0; n < group_size[g]; ++n) {
      int i = group_contents[group_size_sum[g] + n];
      double vx = g_vx[i];
      double vy = g_vy[i];
      double vz = g_vz[i];
      const double mass_inv = 1.0 / g_mass[i];
      const double ax = g_fx[i] * mass_inv;
      const double ay = g_fy[i] * mass_inv;
      const double az = g_fz[i] * mass_inv;
      vx += ax * time_step_half;
      vy += ay * time_step_half;
      vz += az * time_step_half;
      vx -= vcx;
      vy -= vcy;
      vz -= vcz;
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
}
#endif

static __global__ void gpu_velocity_verlet(
  const bool is_step1,
  const int number_of_particles,
  const int fixed_group,
  const int move_group,
  const double move_velocity_x,
  const double move_velocity_y,
  const double move_velocity_z,
  const int* group_id,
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
    if (group_id[i] == fixed_group) {
      vx = 0.0;
      vy = 0.0;
      vz = 0.0;
      g_vx[i] = 0.0;
      g_vy[i] = 0.0;
      g_vz[i] = 0.0;
    } else if (group_id[i] == move_group) {
      vx = move_velocity_x;
      vy = move_velocity_y;
      vz = move_velocity_z;
      g_vx[i] = 0.0;
      g_vy[i] = 0.0;
      g_vz[i] = 0.0;
    } else {
      vx += ax * time_step_half;
      vy += ay * time_step_half;
      vz += az * time_step_half;
      g_vx[i] = vx;
      g_vy[i] = vy;
      g_vz[i] = vz;
    }

    if (is_step1) {
      g_x[i] += vx * time_step;
      g_y[i] += vy * time_step;
      g_z[i] += vz * time_step;
    }
  }
}

static __global__ void gpu_velocity_verlet(
  const bool is_step1,
  const int number_of_particles,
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
  int i = blockIdx.x * blockDim.x + threadIdx.x;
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
    vx += ax * time_step_half;
    vy += ay * time_step_half;
    vz += az * time_step_half;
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

static __global__ void gpu_velocity_verlet_x(
  const int number_of_particles,
  const bool has_group,
  const int* group_id,
  const int fixed_group,
  const int move_group,
  const double move_velocity_x,
  const double move_velocity_y,
  const double move_velocity_z,
  const double g_time_step,
  double* g_x,
  double* g_y,
  double* g_z,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    const double time_step = g_time_step;
    double vx = g_vx[i];
    double vy = g_vy[i];
    double vz = g_vz[i];
    if (has_group) {
      if (group_id[i] == fixed_group) {
        return;
      } else if (group_id[i] == move_group) {
        vx = move_velocity_x;
        vy = move_velocity_y;
        vz = move_velocity_z;
      }
    }
    g_x[i] += vx * time_step;
    g_y[i] += vy * time_step;
    g_z[i] += vz * time_step;
  }
}

static __global__ void gpu_velocity_verlet_v(
  const int number_of_particles,
  const bool has_group,
  const int* group_id,
  const int fixed_group,
  const int move_group,
  const double g_time_step,
  const double* g_mass,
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
    if (has_group) {
      if (group_id[i] == fixed_group || group_id[i] == move_group) {
        g_vx[i] = 0.0;
        g_vy[i] = 0.0;
        g_vz[i] = 0.0;
        return;
      }
    }
    vx += ax * time_step_half;
    vy += ay * time_step_half;
    vz += az * time_step_half;
    g_vx[i] = vx;
    g_vy[i] = vy;
    g_vz[i] = vz;
  }
}

void Ensemble::velocity_verlet_v(
  const double time_step, const std::vector<Group>& groups, Atom& global)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, global);
    Atom& atom = local.atom;
    if (atom.number_of_atoms == 0)
      continue;
    const auto& group = multigpu_ ? multigpu_->partition(p).group : groups;
    int n = atom.number_of_atoms;
    const int* group_pointer;
    if (group.size())
      group_pointer = group[fixed_grouping_method].label.data();
    else
      group_pointer = 0;

    gpu_velocity_verlet_v<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
      n,
      group.size(),
      group_pointer,
      fixed_group,
      move_group,
      time_step,
      atom.mass.data(),
      atom.velocity_per_atom.data(),
      atom.velocity_per_atom.data() + n,
      atom.velocity_per_atom.data() + 2 * n,
      atom.force_per_atom.data(),
      atom.force_per_atom.data() + n,
      atom.force_per_atom.data() + 2 * n);
    GPU_CHECK_KERNEL
  }
}

void Ensemble::velocity_verlet_x(
  const double time_step, const std::vector<Group>& groups, Atom& global)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, global);
    Atom& atom = local.atom;
    if (atom.number_of_atoms == 0)
      continue;
    const auto& group = multigpu_ ? multigpu_->partition(p).group : groups;
    int n = atom.number_of_atoms;
    const int* group_pointer;
    if (group.size())
      group_pointer = group[fixed_grouping_method].label.data();
    else
      group_pointer = 0;
    gpu_velocity_verlet_x<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
      n,
      group.size(),
      group_pointer,
      fixed_group,
      move_group,
      move_velocity[0],
      move_velocity[1],
      move_velocity[2],
      time_step,
      atom.position_per_atom.data(),
      atom.position_per_atom.data() + n,
      atom.position_per_atom.data() + 2 * n,
      atom.velocity_per_atom.data(),
      atom.velocity_per_atom.data() + n,
      atom.velocity_per_atom.data() + 2 * n);
    GPU_CHECK_KERNEL
  }
}

void Ensemble::velocity_verlet(
  const bool is_step1,
  const double time_step,
  const std::vector<Group>& groups,
  Atom& global,
  const gpuStream_t default_stream)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, global, default_stream);
    Atom& atom = local.atom;
    if (atom.number_of_atoms == 0)
      continue;
    const auto& group = multigpu_ ? multigpu_->partition(p).group : groups;
    const int number_of_atoms = atom.mass.size();

    if (fixed_group == -1) {
      gpu_velocity_verlet<<<(number_of_atoms - 1) / 128 + 1, 128, 0, local.stream>>>(
        is_step1,
        number_of_atoms,
        time_step,
        atom.mass.data(),
        atom.position_per_atom.data(),
        atom.position_per_atom.data() + number_of_atoms,
        atom.position_per_atom.data() + number_of_atoms * 2,
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + number_of_atoms,
        atom.velocity_per_atom.data() + 2 * number_of_atoms,
        atom.force_per_atom.data(),
        atom.force_per_atom.data() + number_of_atoms,
        atom.force_per_atom.data() + 2 * number_of_atoms);
    } else {
      gpu_velocity_verlet<<<(number_of_atoms - 1) / 128 + 1, 128, 0, local.stream>>>(
        is_step1,
        number_of_atoms,
        fixed_group,
        move_group,
        move_velocity[0],
        move_velocity[1],
        move_velocity[2],
        group[fixed_grouping_method].label.data(),
        time_step,
        atom.mass.data(),
        atom.position_per_atom.data(),
        atom.position_per_atom.data() + number_of_atoms,
        atom.position_per_atom.data() + number_of_atoms * 2,
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + number_of_atoms,
        atom.velocity_per_atom.data() + 2 * number_of_atoms,
        atom.force_per_atom.data(),
        atom.force_per_atom.data() + number_of_atoms,
        atom.force_per_atom.data() + 2 * number_of_atoms);
    }
    GPU_CHECK_KERNEL
  }
}

#ifdef USE_NEPCG
static __global__ void gpu_remove_group_velocity(
  int n,
  int groups,
  const int* label,
  const double* com_velocity,
  double dt,
  bool is_step1,
  double* velocity,
  double* position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    for (int d = 0; d < 3; ++d) {
      const int j = i + d * n;
      velocity[j] -= com_velocity[label[i] + d * groups];
      if (is_step1)
        position[j] += velocity[j] * dt;
    }
  }
}

void Ensemble::velocity_verlet_cg(
  const bool is_step1, const double time_step, const std::vector<Group>& group, Atom& atom)
{
  if (group.empty())
    PRINT_INPUT_ERROR("USE_NEPCG requires a grouping method.");
  if (multigpu_) {
    for (int p = 0; p < partition_count(); ++p) {
      Local local(multigpu_, p, atom);
      const int n = local.atom.number_of_atoms;
      if (!n)
        continue;
      auto* v = local.atom.velocity_per_atom.data();
      const auto* f = local.atom.force_per_atom.data();
      gpu_velocity_verlet_v<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
        n,
        false,
        nullptr,
        -1,
        -1,
        time_step,
        local.atom.mass.data(),
        v,
        v + n,
        v + 2 * n,
        f,
        f + n,
        f + 2 * n);
      GPU_CHECK_KERNEL
    }
    find_vc_and_ke(group, atom.mass, atom.velocity_per_atom, nullptr, nullptr, nullptr, nullptr);
    const int ng = group[0].number;
    for (int p = 0; p < partition_count(); ++p) {
      Local local(multigpu_, p, atom);
      const int n = local.atom.number_of_atoms;
      if (!n)
        continue;
      local_moments_[p].copy_from_host(group_moments_.data(), 3 * ng);
      CHECK(gpuStreamSynchronize(nullptr));
      gpu_remove_group_velocity<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
        n,
        ng,
        multigpu_->local_group(p)[0].label.data(),
        local_moments_[p].data(),
        time_step,
        is_step1,
        local.atom.velocity_per_atom.data(),
        local.atom.position_per_atom.data());
      GPU_CHECK_KERNEL
    }
    return;
  }
  const int number_of_atoms = atom.mass.size();

  gpu_velocity_verlet_cg<<<(group[0].number - 1) / 128 + 1, 128>>>(
    is_step1,
    group[0].number,
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    time_step,
    atom.mass.data(),
    atom.position_per_atom.data(),
    atom.position_per_atom.data() + number_of_atoms,
    atom.position_per_atom.data() + number_of_atoms * 2,
    atom.velocity_per_atom.data(),
    atom.velocity_per_atom.data() + number_of_atoms,
    atom.velocity_per_atom.data() + 2 * number_of_atoms,
    atom.force_per_atom.data(),
    atom.force_per_atom.data() + number_of_atoms,
    atom.force_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}
#endif

int Ensemble::get_number_of_atoms_for_temperature(
  const int number_of_atoms, const std::vector<Group>& group) const
{
  int number_of_atoms_for_temperature = number_of_atoms;
  if (fixed_group >= 0) {
    number_of_atoms_for_temperature -= group[fixed_grouping_method].cpu_size[fixed_group];
  }
  if (move_group >= 0) {
    number_of_atoms_for_temperature -= group[move_grouping_method].cpu_size[move_group];
  }
  return number_of_atoms_for_temperature;
}

// Find some thermodynamic properties.
void Ensemble::find_thermo(
  const double volume,
  const std::vector<Group>& group,
  const Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (multigpu_) {
    multigpu_->find_thermo(
      get_number_of_atoms_for_temperature(atom.number_of_atoms, group), volume, thermo);
    return;
  }
  find_thermo(
    volume,
    group,
    atom.mass,
    atom.potential_per_atom,
    atom.velocity_per_atom,
    atom.virial_per_atom,
    thermo);
}

void Ensemble::find_thermo(
  const double volume,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<double>& velocity_per_atom,
  const GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& thermo)
{
  thermo_.compute(
    get_number_of_atoms_for_temperature(mass.size(), group),
    volume,
    mass,
    potential_per_atom,
    velocity_per_atom,
    virial_per_atom,
    thermo);
}

// Scale the velocity of every particle in the systems by a factor
static void __global__
gpu_scale_velocity(const int N, const double factor, double* g_vx, double* g_vy, double* g_vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    g_vx[i] *= factor;
    g_vy[i] *= factor;
    g_vz[i] *= factor;
  }
}

void Ensemble::scale_velocity_global(const double factor, GPU_Vector<double>& velocity_per_atom)
{
  for (int p = 0; p < partition_count(); ++p) {
    MultiGPU::Partition* part = multigpu_ ? &multigpu_->partition(p) : nullptr;
    gpu_detail::Device_Guard guard(part ? part->device_id : 0, part != nullptr);
    auto& v = part ? part->atom.velocity_per_atom : velocity_per_atom;
    const int number_of_atoms = v.size() / 3;
    if (!number_of_atoms)
      continue;
    const auto stream = part ? part->stream.get() : nullptr;
    gpu_scale_velocity<<<(number_of_atoms - 1) / 128 + 1, 128, 0, stream>>>(
      number_of_atoms,
      factor,
      v.data(),
      v.data() + number_of_atoms,
      v.data() + 2 * number_of_atoms);
    GPU_CHECK_KERNEL
  }
}

static __global__ void gpu_find_vc_and_ke(
  const int* g_group_size,
  const int* g_group_size_sum,
  const int* g_group_contents,
  const double* g_mass,
  const double* g_vx,
  const double* g_vy,
  const double* g_vz,
  double* g_vcx,
  double* g_vcy,
  double* g_vcz,
  double* g_ke,
  double* g_mass_sum)
{
  //<<<number_of_groups, 512>>>

  int tid = threadIdx.x;
  int bid = blockIdx.x;

  int group_size = g_group_size[bid];
  int offset = g_group_size_sum[bid];
  int number_of_batches = (group_size - 1) / 512 + 1;

  __shared__ double s_mc[512]; // center of mass
  __shared__ double s_vx[512]; // center of mass velocity
  __shared__ double s_vy[512];
  __shared__ double s_vz[512];
  __shared__ double s_ke[512]; // relative kinetic energy

  s_mc[tid] = 0.0;
  s_vx[tid] = 0.0;
  s_vy[tid] = 0.0;
  s_vz[tid] = 0.0;
  s_ke[tid] = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 512;
    if (n < group_size) {
      int index = g_group_contents[offset + n];
      double mass = g_mass[index];
      double vx = g_vx[index];
      double vy = g_vy[index];
      double vz = g_vz[index];

      s_mc[tid] += mass;
      s_vx[tid] += mass * vx;
      s_vy[tid] += mass * vy;
      s_vz[tid] += mass * vz;
      s_ke[tid] += (vx * vx + vy * vy + vz * vz) * mass;
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_mc[tid] += s_mc[tid + offset];
      s_vx[tid] += s_vx[tid + offset];
      s_vy[tid] += s_vy[tid + offset];
      s_vz[tid] += s_vz[tid + offset];
      s_ke[tid] += s_ke[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    double mc = s_mc[0];
    if (g_mass_sum) {
      g_mass_sum[bid] = mc;
      g_vcx[bid] = s_vx[0];
      g_vcy[bid] = s_vy[0];
      g_vcz[bid] = s_vz[0];
      g_ke[bid] = s_ke[0];
      return;
    }
    double vx = s_vx[0] / mc;
    double vy = s_vy[0] / mc;
    double vz = s_vz[0] / mc;
    g_vcx[bid] = vx; // center of mass velocity
    g_vcy[bid] = vy;
    g_vcz[bid] = vz;

    // relative kinetic energy times 2
    g_ke[bid] = (s_ke[0] - mc * (vx * vx + vy * vy + vz * vz));
  }
}

void Ensemble::find_vc_and_ke(
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& velocity_per_atom,
  double* vcx,
  double* vcy,
  double* vcz,
  double* ke)
{
  const int ng = group[0].number;
  if (multigpu_) {
    local_moments_.resize(partition_count());
    group_moments_.assign(5 * ng, 0.0);
  }
  for (int p = 0; p < partition_count(); ++p) {
    MultiGPU::Partition* part = multigpu_ ? &multigpu_->partition(p) : nullptr;
    gpu_detail::Device_Guard guard(part ? part->device_id : 0, part != nullptr);
    const auto& g = part ? part->group[0] : group[0];
    const auto& m = part ? part->atom.mass : mass;
    const auto& v = part ? part->atom.velocity_per_atom : velocity_per_atom;
    const int n = m.size();
    if (!n)
      continue;
    const auto stream = part ? part->stream.get() : nullptr;
    double* out = nullptr;
    if (part) {
      auto& work = local_moments_[p];
      if (work.size() != group_moments_.size())
        work.resize(group_moments_.size());
      out = work.data();
    }
    gpu_find_vc_and_ke<<<ng, 512, 0, stream>>>(
      g.size.data(),
      g.size_sum.data(),
      g.contents.data(),
      m.data(),
      v.data(),
      v.data() + n,
      v.data() + 2 * n,
      out ? out : vcx,
      out ? out + ng : vcy,
      out ? out + 2 * ng : vcz,
      out ? out + 3 * ng : ke,
      out ? out + 4 * ng : nullptr);
    GPU_CHECK_KERNEL
  }
  if (!multigpu_)
    return;
  auto& multi = *multigpu_;
  std::vector<double> tmp(group_moments_.size());
  auto& totals = group_moments_;
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    if (!part.atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    part.stream.synchronize();
    local_moments_[p].copy_to_host(tmp.data());
    for (size_t i = 0; i < tmp.size(); ++i)
      totals[i] += tmp[i];
  }
  for (int i = 0; i < ng; ++i) {
    const double m = totals[4 * ng + i];
    if (m == 0.0)
      continue;
    double vx = totals[i] /= m;
    double vy = totals[ng + i] /= m;
    double vz = totals[2 * ng + i] /= m;
    totals[3 * ng + i] -= m * (vx * vx + vy * vy + vz * vz);
  }
  if (ke)
    CHECK(gpuMemcpy(ke, totals.data() + 3 * ng, ng * sizeof(double), gpuMemcpyHostToDevice));
}

static __global__ void gpu_scale_velocity(
  const int number_of_particles,
  const int label_1,
  const int label_2,
  const int* g_atom_label,
  const double factor_1,
  const double factor_2,
  const double* g_vcx,
  const double* g_vcy,
  const double* g_vcz,
  const double* g_ke,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  // <<<(N - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>

  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_particles) {
    int atom_label = g_atom_label[n];

    if (atom_label == label_1) {
      // center of mass velocity for the source
      double vcx = g_vcx[atom_label];
      double vcy = g_vcy[atom_label];
      double vcz = g_vcz[atom_label];

      // momentum is conserved
      g_vx[n] = vcx + factor_1 * (g_vx[n] - vcx);
      g_vy[n] = vcy + factor_1 * (g_vy[n] - vcy);
      g_vz[n] = vcz + factor_1 * (g_vz[n] - vcz);
    }
    if (atom_label == label_2) {
      // center of mass velocity for the sink
      double vcx = g_vcx[atom_label];
      double vcy = g_vcy[atom_label];
      double vcz = g_vcz[atom_label];

      // momentum is conserved
      g_vx[n] = vcx + factor_2 * (g_vx[n] - vcx);
      g_vy[n] = vcy + factor_2 * (g_vy[n] - vcy);
      g_vz[n] = vcz + factor_2 * (g_vz[n] - vcz);
    }
  }
}

void Ensemble::scale_velocity_local(
  const double factor_1,
  const double factor_2,
  const double* vcx,
  const double* vcy,
  const double* vcz,
  const double* ke,
  const std::vector<Group>& group,
  GPU_Vector<double>& velocity_per_atom)
{
  if (multigpu_) {
    scale_group(source, factor_1);
    scale_group(sink, factor_2);
    return;
  }
  const int number_of_atoms = velocity_per_atom.size() / 3;

  gpu_scale_velocity<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    source,
    sink,
    group[0].label.data(),
    factor_1,
    factor_2,
    vcx,
    vcy,
    vcz,
    ke,
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}

static __global__ void gpu_scale_group(
  int n, int size, const int* indices, double factor, double vx, double vy, double vz, double* v)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < size) {
    const int j = indices[i];
    v[j] = vx + factor * (v[j] - vx);
    v[j + n] = vy + factor * (v[j + n] - vy);
    v[j + 2 * n] = vz + factor * (v[j + 2 * n] - vz);
  }
}

void Ensemble::scale_group(int label, double factor)
{
  auto& multi = *multigpu_;
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    auto& group = part.group[0];
    int count = group.cpu_size[label];
    if (!count)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    gpu_scale_group<<<(count + 127) / 128, 128, 0, part.stream.get()>>>(
      part.atom.number_of_atoms,
      count,
      group.contents.data() + group.cpu_size_sum[label],
      factor,
      group_moments_[label],
      group_moments_[group.number + label],
      group_moments_[2 * group.number + label],
      part.atom.velocity_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Ensemble::scale_positions_npt(Atom& atom, const double* factors)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    double* x = local.atom.position_per_atom.data();
    const int blocks = (n + 127) / 128;
    if (num_target_pressure_components == 1) {
      gpu_pressure_isotropic<<<blocks, 128, 0, local.stream>>>(n, factors[0], x, x + n, x + 2 * n);
    } else if (num_target_pressure_components == 3) {
      gpu_pressure_orthogonal<<<blocks, 128, 0, local.stream>>>(
        n, factors[0], factors[1], factors[2], x, x + n, x + 2 * n);
    } else {
      gpu_pressure_triclinic<<<blocks, 128, 0, local.stream>>>(
        n,
        factors[0],
        factors[1],
        factors[2],
        factors[3],
        factors[4],
        factors[5],
        factors[6],
        factors[7],
        factors[8],
        x,
        x + n,
        x + 2 * n);
    }
    GPU_CHECK_KERNEL
  }
}
