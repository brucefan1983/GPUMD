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
Spin tspin implementation.

Major contributors:
  Chengbing Chen: Initial implementation.
*/

#include "integrate/ensemble_nhc.cuh"
#include "model/atom.cuh"
#include "tspin.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
std::uint64_t splitmix64(std::uint64_t value)
{
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

double uniform_01(std::uint64_t& state)
{
  state = splitmix64(state);
  return (state >> 11) * (1.0 / 9007199254740992.0);
}

double gaussian(std::uint64_t seed, std::uint64_t atom_index, int component)
{
  std::uint64_t state = seed;
  state ^= atom_index * 0xd1b54a32d192ed03ULL;
  state ^= static_cast<std::uint64_t>(component) * 0x9e3779b97f4a7c15ULL;
  double u1 = 0.0;
  do {
    u1 = uniform_01(state);
  } while (u1 <= 0.0);
  const double u2 = uniform_01(state);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
}
} // namespace

static __global__ void
gpu_scale_spin_velocity(const int number_of_atoms, const double factor, double* spin_velocity)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < number_of_atoms) {
    spin_velocity[atom] *= factor;
    spin_velocity[number_of_atoms + atom] *= factor;
    spin_velocity[2 * number_of_atoms + atom] *= factor;
  }
}

static __global__ void gpu_update_spin_velocity(
  const int number_of_atoms,
  const double half_time_step,
  const double* mass_factor,
  const int* type,
  const double* mass,
  const double* mforce,
  double* spin_velocity)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < number_of_atoms && mass_factor[type[atom]] > 0.0) {
    const double coefficient = half_time_step / (mass[atom] * mass_factor[type[atom]]);
    spin_velocity[atom] += coefficient * mforce[atom];
    spin_velocity[number_of_atoms + atom] += coefficient * mforce[number_of_atoms + atom];
    spin_velocity[2 * number_of_atoms + atom] += coefficient * mforce[2 * number_of_atoms + atom];
  }
}

static __global__ void gpu_update_spin(
  const int number_of_atoms,
  const double time_step,
  const double* spin_velocity,
  const double* mass_factor,
  const int* type,
  double* spin)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < number_of_atoms && mass_factor[type[atom]] > 0.0) {
    spin[atom] += time_step * spin_velocity[atom];
    spin[number_of_atoms + atom] += time_step * spin_velocity[number_of_atoms + atom];
    spin[2 * number_of_atoms + atom] += time_step * spin_velocity[2 * number_of_atoms + atom];
  }
}

static __global__ void gpu_find_spin_kinetic_energy(
  const int number_of_atoms,
  const int number_of_rounds,
  const double* mass_factor,
  const int* type,
  const double* mass,
  const double* spin_velocity,
  double* twice_kinetic_energy)
{
  const int thread = threadIdx.x;
  __shared__ double kinetic_energy[1024];
  kinetic_energy[thread] = 0.0;
  for (int round = 0; round < number_of_rounds; ++round) {
    const int atom = round * blockDim.x + thread;
    if (atom < number_of_atoms && mass_factor[type[atom]] > 0.0) {
      const double vx = spin_velocity[atom];
      const double vy = spin_velocity[number_of_atoms + atom];
      const double vz = spin_velocity[2 * number_of_atoms + atom];
      kinetic_energy[thread] +=
        mass[atom] * mass_factor[type[atom]] * (vx * vx + vy * vy + vz * vz);
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (thread < offset) {
      kinetic_energy[thread] += kinetic_energy[thread + offset];
    }
    __syncthreads();
  }
  if (thread == 0) {
    twice_kinetic_energy[0] = kinetic_energy[0];
  }
}

Spin_TSPIN::Spin_TSPIN(
  bool use_nhc,
  double initial_temperature,
  double temperature_coupling,
  double time_step,
  const std::vector<double>& mass_factor_by_type,
  int seed,
  const std::vector<int>& spin_types,
  Atom& atom,
  MultiGPU* multigpu)
  : Spin_Integrator(multigpu, atom, true), use_nhc_(use_nhc)
{
  const int number_of_atoms = atom.number_of_atoms;
  const auto atom_count = static_cast<size_t>(number_of_atoms);
  const size_t spin_size = 3 * atom_count;
  if (atom.cpu_mass.size() != atom_count || atom.cpu_type.size() != atom_count) {
    PRINT_INPUT_ERROR("TSPIN requires complete spin, mforce, mass, and type arrays.");
  }
  if (
    (initial_temperature < 0.0 || (use_nhc && initial_temperature == 0.0)) ||
    !std::isfinite(initial_temperature) || !(temperature_coupling >= 1.0) ||
    !std::isfinite(temperature_coupling) || !(time_step > 0.0) || !std::isfinite(time_step)) {
    PRINT_INPUT_ERROR("TSPIN requires finite positive integration parameters.");
  }
  if (atom.spin_velocity_initialized && atom.cpu_spin_velocity_per_atom.size() != spin_size) {
    PRINT_INPUT_ERROR("Initialized TSPIN velocities have an invalid size.");
  }
  if (mass_factor_by_type.size() != atom.type_symbols.size()) {
    PRINT_INPUT_ERROR("TSPIN mass factors do not match the atom types.");
  }
  cpu_mass_factor_per_atom_.resize(number_of_atoms);
  for (int atom_index = 0; atom_index < number_of_atoms; ++atom_index) {
    const double factor =
      spin_types[atom.cpu_type[atom_index]] ? mass_factor_by_type[atom.cpu_type[atom_index]] : 0.0;
    if (factor < 0.0 || !std::isfinite(factor)) {
      PRINT_INPUT_ERROR("TSPIN mass factors should be finite and >= 0.");
    }
    cpu_mass_factor_per_atom_[atom_index] = factor;
    number_of_active_atoms_ += factor > 0.0;
  }
  if (number_of_active_atoms_ == 0) {
    PRINT_INPUT_ERROR("TSPIN requires at least one positive mass factor.");
  }
  auto factors = mass_factor_by_type;
  for (size_t t = 0; t < factors.size(); ++t) {
    if (!spin_types[t])
      factors[t] = 0.0;
  }
  mass_factor_by_type_.resize(partition_count());
  twice_kinetic_energy_.resize(partition_count());
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    mass_factor_by_type_[p].resize(factors.size());
    mass_factor_by_type_[p].copy_from_host(factors.data());
    if (use_nhc_)
      twice_kinetic_energy_[p].resize(1);
    CHECK(gpuStreamSynchronize(nullptr));
  }
  initialize_spin_velocity(initial_temperature, seed, atom);
  if (multigpu_) {
    multigpu_->scatter(&Atom::spin_velocity_per_atom, atom.cpu_spin_velocity_per_atom);
    for (int p = 0; p < partition_count(); ++p)
      multigpu_->local_atom(p).spin_velocity_initialized = true;
  } else
    atom.spin_velocity_per_atom.copy_from_host(atom.cpu_spin_velocity_per_atom.data());
  if (!use_nhc_)
    return;
  initialize_nhc(
    4,
    pos_nhc_,
    vel_nhc_,
    mas_nhc_,
    K_B * initial_temperature,
    3.0 * number_of_active_atoms_,
    time_step * temperature_coupling);
}

void Spin_TSPIN::initialize_spin_velocity(double initial_temperature, int seed, Atom& atom)
{
  if (atom.spin_velocity_initialized) {
    // The device holds the current state; output may leave the host cache stale.
    if (multigpu_)
      multigpu_->gather(&Atom::spin_velocity_per_atom, atom.cpu_spin_velocity_per_atom);
    else
      atom.spin_velocity_per_atom.copy_to_host(atom.cpu_spin_velocity_per_atom.data());
    const int number_of_atoms = atom.number_of_atoms;
    for (int component = 0; component < 3; ++component) {
      for (int atom_index = 0; atom_index < number_of_atoms; ++atom_index) {
        double& value = atom.cpu_spin_velocity_per_atom[component * number_of_atoms + atom_index];
        if (!std::isfinite(value)) {
          PRINT_INPUT_ERROR("Initialized TSPIN velocities must be finite.");
        }
        if (cpu_mass_factor_per_atom_[atom_index] == 0.0) {
          value = 0.0;
        }
      }
    }
    if (use_nhc_)
      printf("Reuse initialized spin velocities; TSPIN seed is not used.\n");
    else
      printf("Reuse initialized spin velocities.\n");
    return;
  }

  const int number_of_atoms = atom.number_of_atoms;
  const int number_of_types = atom.type_symbols.size();
  atom.cpu_spin_velocity_per_atom.assign(3 * number_of_atoms, 0.0);
  if (initial_temperature == 0.0) {
    atom.spin_velocity_initialized = true;
    return;
  }
  for (int atom_index = 0; atom_index < number_of_atoms; ++atom_index) {
    if (cpu_mass_factor_per_atom_[atom_index] == 0.0) {
      continue;
    }
    for (int component = 0; component < 3; ++component) {
      atom.cpu_spin_velocity_per_atom[component * number_of_atoms + atom_index] =
        0.5 *
        gaussian(
          static_cast<std::uint64_t>(seed), static_cast<std::uint64_t>(atom_index + 1), component);
    }
  }

  std::vector<double> twice_kinetic_energy(number_of_types, 0.0);
  std::vector<int> type_count(number_of_types, 0);
  for (int atom_index = 0; atom_index < number_of_atoms; ++atom_index) {
    if (cpu_mass_factor_per_atom_[atom_index] == 0.0) {
      continue;
    }
    const int type = atom.cpu_type[atom_index];
    const double mass = atom.cpu_mass[atom_index] * cpu_mass_factor_per_atom_[atom_index];
    if (!(mass > 0.0) || !std::isfinite(mass)) {
      PRINT_INPUT_ERROR("TSPIN requires finite positive spin masses.");
    }
    double velocity_squared = 0.0;
    for (int component = 0; component < 3; ++component) {
      const double velocity =
        atom.cpu_spin_velocity_per_atom[component * number_of_atoms + atom_index];
      velocity_squared += velocity * velocity;
    }
    twice_kinetic_energy[type] += mass * velocity_squared;
    ++type_count[type];
  }

  for (int type = 0; type < number_of_types; ++type) {
    if (type_count[type] == 0) {
      continue;
    }
    if (!(twice_kinetic_energy[type] > 0.0) || !std::isfinite(twice_kinetic_energy[type])) {
      PRINT_INPUT_ERROR("Failed to initialize finite TSPIN velocities.");
    }
    const double target = 3.0 * type_count[type] * K_B * initial_temperature;
    const double factor = std::sqrt(target / twice_kinetic_energy[type]);
    for (int atom_index = 0; atom_index < number_of_atoms; ++atom_index) {
      if (atom.cpu_type[atom_index] != type) {
        continue;
      }
      for (int component = 0; component < 3; ++component) {
        atom.cpu_spin_velocity_per_atom[component * number_of_atoms + atom_index] *= factor;
      }
    }
  }

  atom.spin_velocity_initialized = true;
  printf("Initialized TSPIN velocities with seed %d.\n", seed);
}

double Spin_TSPIN::find_twice_kinetic_energy(Atom& atom)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const auto& a = local.atom;
    const int n = a.number_of_atoms;
    if (!n)
      continue;
    gpu_find_spin_kinetic_energy<<<1, 1024, 0, local.stream>>>(
      n,
      (n - 1) / 1024 + 1,
      mass_factors(p),
      a.type.data(),
      a.mass.data(),
      a.spin_velocity_per_atom.data(),
      twice_kinetic_energy_[p].data());
    GPU_CHECK_KERNEL
  }
  double total = 0.0;
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    if (!local.atom.number_of_atoms)
      continue;
    if (multigpu_)
      CHECK(gpuStreamSynchronize(local.stream));
    double energy;
    twice_kinetic_energy_[p].copy_to_host(&energy);
    total += energy;
  }
  return total;
}

double Spin_TSPIN::find_nhc_factor(const double time_step, Atom& atom)
{
  const double twice_kinetic_energy = find_twice_kinetic_energy(atom);
  const double thermal_energy = K_B * temperature;
  const double degrees_of_freedom = 3.0 * number_of_active_atoms_;
  return nhc(
    4,
    pos_nhc_,
    vel_nhc_,
    mas_nhc_,
    twice_kinetic_energy,
    thermal_energy,
    degrees_of_freedom,
    time_step * 0.5);
}

void Spin_TSPIN::scale_spin_velocity(double factor, Atom& atom)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_scale_spin_velocity<<<(n + 127) / 128, 128, 0, local.stream>>>(
      n, factor, local.atom.spin_velocity_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Spin_TSPIN::compute1(const double time_step, Atom& atom)
{
  if (use_nhc_)
    scale_spin_velocity(find_nhc_factor(time_step, atom), atom);
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    auto& a = local.atom;
    const int n = a.number_of_atoms;
    if (!n)
      continue;
    gpu_update_spin_velocity<<<(n + 127) / 128, 128, 0, local.stream>>>(
      n,
      time_step * 0.5,
      mass_factors(p),
      a.type.data(),
      a.mass.data(),
      a.mforce_per_atom.data(),
      a.spin_velocity_per_atom.data());
    gpu_update_spin<<<(n + 127) / 128, 128, 0, local.stream>>>(
      n,
      time_step,
      a.spin_velocity_per_atom.data(),
      mass_factors(p),
      a.type.data(),
      a.spin_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Spin_TSPIN::compute2(const double time_step, Atom& atom)
{
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    auto& a = local.atom;
    const int n = a.number_of_atoms;
    if (!n)
      continue;
    gpu_update_spin_velocity<<<(n + 127) / 128, 128, 0, local.stream>>>(
      n,
      time_step * 0.5,
      mass_factors(p),
      a.type.data(),
      a.mass.data(),
      a.mforce_per_atom.data(),
      a.spin_velocity_per_atom.data());
    GPU_CHECK_KERNEL
  }
  if (use_nhc_)
    scale_spin_velocity(find_nhc_factor(time_step, atom), atom);
}
