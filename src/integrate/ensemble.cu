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
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "verlet.cuh"
#include <cstring>
#define DIM 3

Ensemble::Ensemble() : energy_transferred{} {}

Ensemble::~Ensemble(void) = default;

void Ensemble::parse_temperature(
  const std::vector<std::string>& tokens, double& initial, double& final)
{
  if (!is_valid_real(tokens[2], &initial)) {
    PRINT_INPUT_ERROR("Initial temperature should be a number.");
  }
  if (initial <= 0.0) {
    PRINT_INPUT_ERROR("Initial temperature should > 0.");
  }
  if (!is_valid_real(tokens[3], &final)) {
    PRINT_INPUT_ERROR("Final temperature should be a number.");
  }
  if (final <= 0.0) {
    PRINT_INPUT_ERROR("Final temperature should > 0.");
  }
  temperature = initial;
  if (!is_valid_real(tokens[4], &temperature_coupling)) {
    PRINT_INPUT_ERROR("Temperature coupling should be a number.");
  }
  if (temperature_coupling < 1.0) {
    if (type == EnsembleType::NPT_BER || type == EnsembleType::NVT_BER) {
      PRINT_INPUT_ERROR(
        "Temperature coupling should >= 1. \n(We have changed the convention for this "
        "input starting from GPUMD-V3.0; See the manual for details.)");
    }
    PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
  }
}

void Ensemble::parse_heat_temperature(const std::vector<std::string>& tokens)
{
  if (!is_valid_real(tokens[2], &temperature)) {
    PRINT_INPUT_ERROR("Temperature should be a number.");
  }
  if (temperature <= 0.0) {
    PRINT_INPUT_ERROR("Temperature should > 0.");
  }
  if (!is_valid_real(tokens[3], &temperature_coupling)) {
    PRINT_INPUT_ERROR("Temperature coupling should be a number.");
  }
  if (temperature_coupling < 1.0) {
    PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
  }

  if (type != EnsembleType::HEAT_NHC_POWER) {
    if (!is_valid_real(tokens[4], &delta_temperature)) {
      PRINT_INPUT_ERROR("Temperature difference should be a number.");
    }
    if (delta_temperature >= temperature || delta_temperature <= -temperature) {
      PRINT_INPUT_ERROR("|Temperature difference| is too large.");
    }
  } else {
    if (!is_valid_real(tokens[4], &delta_temperature)) {
      PRINT_INPUT_ERROR("Heating power should be a number.");
    }
    if (delta_temperature <= 0.0) {
      PRINT_INPUT_ERROR("Heating power should > 0.");
    }
  }
}

void Ensemble::parse_heat_groups(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  if (!is_valid_int(tokens[5], &source)) {
    PRINT_INPUT_ERROR("Group ID for heat source should be an integer.");
  }
  if (!is_valid_int(tokens[6], &sink)) {
    PRINT_INPUT_ERROR("Group ID for heat sink should be an integer.");
  }
  if (group.size() < 1) {
    PRINT_INPUT_ERROR("Cannot heat/cold without grouping method.");
  }
  if (source == sink) {
    PRINT_INPUT_ERROR("Source and sink cannot be the same group.");
  }
  if (source < 0) {
    PRINT_INPUT_ERROR("Group ID for heat source should >= 0.");
  }
  if (source >= group[0].number) {
    PRINT_INPUT_ERROR("Group ID for heat source should < #groups.");
  }
  if (sink < 0) {
    PRINT_INPUT_ERROR("Group ID for heat sink should >= 0.");
  }
  if (sink >= group[0].number) {
    PRINT_INPUT_ERROR("Group ID for heat sink should < #groups.");
  }
}

void Ensemble::parse_pressure(const std::vector<std::string>& tokens, const Box& box, double final)
{
  const int count = (tokens.size() - 6) / 2;
  num_target_pressure_components = count;
  double elastic_modulus[6];
  for (int i = 0; i < count; ++i) {
    if (!is_valid_real(tokens[5 + i], &target_pressure[i])) {
      PRINT_INPUT_ERROR("Pressure should be a number.");
    }
  }
  for (int i = 0; i < count; ++i) {
    if (!is_valid_real(tokens[5 + count + i], &elastic_modulus[i])) {
      PRINT_INPUT_ERROR("elastic modulus should be a number.");
    }
    if (elastic_modulus[i] <= 0.0) {
      PRINT_INPUT_ERROR("elastic modulus should > 0.");
    }
  }
  const bool triclinic = box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 ||
                         box.cpu_h[5] != 0 || box.cpu_h[6] != 0 || box.cpu_h[7] != 0;
  if (count == 1 && triclinic) {
    PRINT_INPUT_ERROR("Cannot use triclinic box with only 1 target pressure component.");
  }
  if (count == 3 && triclinic) {
    PRINT_INPUT_ERROR("Cannot use triclinic box with only 3 target pressure components.");
  }
  if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    if (count == 1) {
      PRINT_INPUT_ERROR(
        "Cannot use isotropic pressure with non-periodic boundary in any direction.");
    }
    if (count == 6) {
      PRINT_INPUT_ERROR(
        "Cannot use 6 pressure components with non-periodic boundary in any direction.");
    }
  }
  double tau_pressure;
  if (!is_valid_real(tokens.back(), &tau_pressure)) {
    PRINT_INPUT_ERROR("Pressure coupling should be a number.");
  }
  if (tau_pressure < 1.0) {
    if (type == EnsembleType::NPT_BER) {
      PRINT_INPUT_ERROR("Pressure coupling should >= 1. \n(We have changed the convention for this "
                        "input starting from GPUMD-V3.0; See the manual for details.)");
    }
    PRINT_INPUT_ERROR("Pressure coupling should >= 1.");
  }
  if (type == EnsembleType::NPT_SCR) {
    printf("Use NPT ensemble for this run.\n");
    printf("    choose the SCR method.\n");
    printf("    initial temperature is %g K.\n", temperature);
    printf("    final temperature is %g K.\n", final);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
  } else if (temperature_coupling <= 100000) {
    printf("Use NPT ensemble for this run.\n");
    printf("    choose the Berendsen method.\n");
    printf("    initial temperature is %g K.\n", temperature);
    printf("    final temperature is %g K.\n", final);
    printf("    tau_T is %g time_step\n", temperature_coupling);
  } else {
    printf("Use NPH ensemble for this run.\n");
    printf("    choose the Berendsen method.\n");
    printf("    initial temperature is %g K but will not be used.\n", temperature);
    printf("    final temperature is %g K but will not be used.\n", final);
    printf("    tau_T is %g time_step but will not be used.\n", temperature_coupling);
  }
  if (count == 1) {
    printf("    isotropic pressure is %g GPa.\n", target_pressure[0]);
    printf("    bulk modulus is %g GPa.\n", elastic_modulus[0]);
  } else {
    const char* names[] = {"xx", "yy", "zz", "yz", "xz", "xy"};
    for (int i = 0; i < count; ++i)
      printf("    pressure_%s is %g GPa.\n", names[i], target_pressure[i]);
    for (int i = 0; i < count; ++i)
      printf("    modulus_%s is %g GPa.\n", names[i], elastic_modulus[i]);
  }
  printf("    tau_p is %g time_step.\n", tau_pressure);
  for (int i = 0; i < count; ++i) {
    pressure_coupling[i] = 1.0 / (tau_pressure * 3.0 * elastic_modulus[i]);
    if (elastic_modulus[i] > 2.0e3) {
      pressure_coupling[i] = 0.0;
    }
    target_pressure[i] /= PRESSURE_UNIT_CONVERSION;
    pressure_coupling[i] *= PRESSURE_UNIT_CONVERSION;
  }
}

void Ensemble::update_unwrapped_position(Atom& atom, const Box& box)
{
  if (multigpu_)
    multigpu_->update_unwrapped_position(box);
  else
    atom.update_unwrapped_position(box);
}

void Ensemble::initialize_group_kinetic_energy_workspace(const int number_of_groups)
{
  if (multigpu_)
    return;
  group_kinetic_energy_cpu_.resize(number_of_groups);
  group_kinetic_energy_.resize(number_of_groups);
}

void Ensemble::initialize_group_com_velocity_workspace(
  int number_of_groups, const std::vector<int>& labels)
{
  if (multigpu_) {
    if (labels.empty())
      bath_labels_ = {source, sink};
    else
      bath_labels_ = labels;
    group_kinetic_energy_cpu_.resize(number_of_groups);
    group_moments_.resize(5 * bath_labels_.size());
    local_moments_.resize(local_count());
    local_bath_labels_.resize(local_count());
    for (auto local_atoms : make_atom_range(multigpu_)) {
      auto& ids = local_bath_labels_[local_atoms.index];
      ids.resize(bath_labels_.size());
      ids.copy_from_host_async(bath_labels_.data(), local_atoms.stream);
    }
    return;
  }
  if (!labels.empty()) {
    group_labels_.resize(labels.size());
    group_factors_.resize(labels.size());
    group_labels_.copy_from_host(labels.data());
  }
  group_com_velocity_x_.resize(number_of_groups);
  group_com_velocity_y_.resize(number_of_groups);
  group_com_velocity_z_.resize(number_of_groups);
}

static __global__ void gpu_velocity_verlet(
  bool first_step,
  int n,
  double time_step,
  const double* mass,
  double* position,
  double* velocity,
  const double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const double mass_inv = 1.0 / mass[i];
    const double half_step = time_step * 0.5;
    const double vx = verlet_velocity(velocity[i], force[i], mass_inv, half_step);
    const double vy = verlet_velocity(velocity[i + n], force[i + n], mass_inv, half_step);
    const double vz = verlet_velocity(velocity[i + 2 * n], force[i + 2 * n], mass_inv, half_step);
    velocity[i] = vx;
    velocity[i + n] = vy;
    velocity[i + 2 * n] = vz;
    if (first_step) {
      position[i] += vx * time_step;
      position[i + n] += vy * time_step;
      position[i + 2 * n] += vz * time_step;
    }
  }
}

void velocity_verlet_free(
  bool first_step,
  int n,
  double time_step,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& position,
  GPU_Vector<double>& velocity,
  const GPU_Vector<double>& force,
  gpuStream_t stream)
{
  gpu_velocity_verlet<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
    first_step, n, time_step, mass.data(), position.data(), velocity.data(), force.data());
  GPU_CHECK_KERNEL
}

static __global__ void gpu_velocity_verlet_groups(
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
      vx = verlet_velocity(vx, g_fx[i], mass_inv, time_step_half);
      vy = verlet_velocity(vy, g_fy[i], mass_inv, time_step_half);
      vz = verlet_velocity(vz, g_fz[i], mass_inv, time_step_half);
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
    if (has_group) {
      if (group_id[i] == fixed_group || group_id[i] == move_group) {
        g_vx[i] = 0.0;
        g_vy[i] = 0.0;
        g_vz[i] = 0.0;
        return;
      }
    }
    vx = verlet_velocity(vx, g_fx[i], mass_inv, time_step_half);
    vy = verlet_velocity(vy, g_fy[i], mass_inv, time_step_half);
    vz = verlet_velocity(vz, g_fz[i], mass_inv, time_step_half);
    g_vx[i] = vx;
    g_vy[i] = vy;
    g_vz[i] = vz;
  }
}

void Ensemble::velocity_verlet_v(
  const double time_step, const std::vector<Group>& groups, Atom& global)
{
  for (auto local_atoms : get_local_atoms(global)) {
    Atom& atom = local_atoms.atom;
    if (atom.number_of_atoms == 0)
      continue;
    const auto& group = local_atoms.groups(groups);
    int n = atom.number_of_atoms;
    const int* group_pointer = group.empty() ? nullptr : group[fixed_grouping_method].label.data();

    gpu_velocity_verlet_v<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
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
  for (auto local_atoms : get_local_atoms(global)) {
    Atom& atom = local_atoms.atom;
    if (atom.number_of_atoms == 0)
      continue;
    const auto& group = local_atoms.groups(groups);
    int n = atom.number_of_atoms;
    const int* group_pointer = group.empty() ? nullptr : group[fixed_grouping_method].label.data();
    gpu_velocity_verlet_x<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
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
  for (auto local_atoms : make_atom_range(multigpu_, global, default_stream)) {
    Atom& atom = local_atoms.atom;
    if (atom.number_of_atoms == 0)
      continue;
    const auto& group = local_atoms.groups(groups);
    const int number_of_atoms = atom.mass.size();

    if (fixed_group == -1) {
      velocity_verlet_free(
        is_step1,
        number_of_atoms,
        time_step,
        atom.mass,
        atom.position_per_atom,
        atom.velocity_per_atom,
        atom.force_per_atom,
        local_atoms.stream);
      continue;
    }
    gpu_velocity_verlet_groups<<<(number_of_atoms - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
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
    GPU_CHECK_KERNEL
  }
}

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
  GPU_Vector<double>& thermo,
  double* host,
  int count,
  const GPU_Vector<double>* virial,
  bool feedback_only)
{
  if (multigpu_) {
    const bool publish = publish_thermo && !feedback_only;
    double* sample = feedback_only ? nullptr : thermo_sample;
    if (!publish && !sample && !host)
      return;
    const int n = get_number_of_atoms_for_temperature(atom.number_of_atoms, group);
    multigpu_->find_thermo(n, volume, thermo, virial, host, count, publish, sample);
    return;
  }
  find_thermo(
    volume,
    group,
    atom.mass,
    atom.potential_per_atom,
    atom.velocity_per_atom,
    virial ? *virial : atom.virial_per_atom,
    thermo,
    feedback_only ? count : 8);
  if (host)
    thermo.copy_to_host(host, count);
}

void Ensemble::find_thermo(
  const double volume,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<double>& velocity_per_atom,
  const GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& thermo,
  int properties)
{
  thermo_.compute(
    get_number_of_atoms_for_temperature(mass.size(), group),
    volume,
    mass,
    potential_per_atom,
    velocity_per_atom,
    virial_per_atom,
    thermo,
    nullptr,
    properties);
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

const double* Ensemble::temperature_for_scaling(
  double volume,
  const std::vector<Group>& group,
  const Atom& atom,
  GPU_Vector<double>& thermo,
  double* host,
  int count)
{
  if (multigpu_) {
    find_thermo(volume, group, atom, thermo, host, count);
    return nullptr;
  }
  find_thermo(volume, group, atom, thermo);
  if (count > 2)
    thermo.copy_to_host(host + 2, count - 2, 2);
  return thermo.data();
}

void Ensemble::scale_velocity_global(const double factor, Atom& atom)
{
  for (auto local_atoms : make_atom_range(multigpu_, atom)) {
    auto& v = local_atoms.atom.velocity_per_atom;
    const int number_of_atoms = local_atoms.atom.number_of_atoms;
    if (!number_of_atoms)
      continue;
    const auto stream = local_atoms.stream;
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
  double* g_mass_sum,
  const int* labels)
{
  //<<<number_of_groups, 512>>>

  int tid = threadIdx.x;
  int bid = blockIdx.x;

  const int label = labels ? labels[bid] : bid;
  int group_size = g_group_size[label];
  int offset = g_group_size_sum[label];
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

const double* Ensemble::group_kinetic_energies(const std::vector<Group>& group, Atom& atom)
{
  const int ng = multigpu_ ? static_cast<int>(bath_labels_.size()) : group[0].number;
  for (auto local_atoms : get_local_atoms(atom)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    const auto& g = local_atoms.group(group, 0);
    const auto& m = local_atoms.atom.mass;
    const auto& v = local_atoms.atom.velocity_per_atom;
    double* out = nullptr;
    if (multigpu_) {
      auto& work = local_moments_[local_atoms.index];
      if (work.size() < group_moments_.size())
        work.resize(group_moments_.size());
      out = work.data();
    }
    gpu_find_vc_and_ke<<<ng, 512, 0, local_atoms.stream>>>(
      g.size.data(),
      g.size_sum.data(),
      g.contents.data(),
      m.data(),
      v.data(),
      v.data() + n,
      v.data() + 2 * n,
      out ? out : group_com_velocity_x_.data(),
      out ? out + ng : group_com_velocity_y_.data(),
      out ? out + 2 * ng : group_com_velocity_z_.data(),
      out ? out + 3 * ng : group_kinetic_energy_.data(),
      out ? out + 4 * ng : nullptr,
      out ? local_bath_labels_[local_atoms.index].data() : nullptr);
    GPU_CHECK_KERNEL
  }
  if (!multigpu_) {
    group_kinetic_energy_.copy_to_host(group_kinetic_energy_cpu_.data(), ng);
    return group_kinetic_energy_cpu_.data();
  }
  auto& totals = group_moments_;
  multigpu_->reduce_sum(local_moments_.data(), totals.data(), totals.size());
  for (int i = 0; i < ng; ++i) {
    const double m = totals[4 * ng + i];
    if (m != 0.0) {
      double vx = totals[i] /= m;
      double vy = totals[ng + i] /= m;
      double vz = totals[2 * ng + i] /= m;
      totals[3 * ng + i] -= m * (vx * vx + vy * vy + vz * vz);
    }
    group_kinetic_energy_cpu_[bath_labels_[i]] = totals[3 * ng + i];
  }
  return group_kinetic_energy_cpu_.data();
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
  const std::vector<Group>& group,
  GPU_Vector<double>& velocity_per_atom)
{
  if (multigpu_) {
    const double factors[2] = {factor_1, factor_2};
    scale_bath_groups(factors);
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
    group_com_velocity_x_.data(),
    group_com_velocity_y_.data(),
    group_com_velocity_z_.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}

struct Bath_Scale {
  Group_Selection group;
  double factor, vx, vy, vz;
};

static __global__ void gpu_scale_baths(int n, Bath_Scale first, Bath_Scale second, double* v)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < first.group.count + second.group.count) {
    const bool left = i < first.group.count;
    const auto& bath = left ? first : second;
    const int j = bath.group.ids[left ? i : i - first.group.count];
    v[j] = bath.vx + bath.factor * (v[j] - bath.vx);
    v[j + n] = bath.vy + bath.factor * (v[j + n] - bath.vy);
    v[j + 2 * n] = bath.vz + bath.factor * (v[j + 2 * n] - bath.vz);
  }
}

void Ensemble::scale_bath_groups(const double* factors)
{
  const int ng = bath_labels_.size();
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    for (int start = 0; start < ng; start += 2) {
      Bath_Scale pair[2] = {};
      for (int i = start; i < ng && i < start + 2; ++i) {
        pair[i - start] = {
          select_group(n, local_atoms.groups(), 0, bath_labels_[i]),
          factors[i],
          group_moments_[i],
          group_moments_[ng + i],
          group_moments_[2 * ng + i]};
      }
      const int count = pair[0].group.count + pair[1].group.count;
      if (!count)
        continue;
      gpu_scale_baths<<<(count + 127) / 128, 128, 0, local_atoms.stream>>>(
        n, pair[0], pair[1], local_atoms.atom.velocity_per_atom.data());
      GPU_CHECK_KERNEL
    }
  }
}

static __global__ void gpu_scale_velocity_n_groups(
  const int number_of_particles,
  const int num_groups,
  const int* g_group_labels,
  const double* g_factors,
  const int* g_atom_label,
  const double* g_vcx,
  const double* g_vcy,
  const double* g_vcz,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_particles) {
    int atom_label = g_atom_label[n];
    double factor = 1.0;

    for (int i = 0; i < num_groups; i++) {
      if (atom_label == g_group_labels[i]) {
        factor = g_factors[i];
        break;
      }
    }

    if (factor != 1.0) {
      double vcx = g_vcx[atom_label];
      double vcy = g_vcy[atom_label];
      double vcz = g_vcz[atom_label];

      g_vx[n] = vcx + factor * (g_vx[n] - vcx);
      g_vy[n] = vcy + factor * (g_vy[n] - vcy);
      g_vz[n] = vcz + factor * (g_vz[n] - vcz);
    }
  }
}

void Ensemble::scale_velocity_groups(
  const Group& group,
  Atom& atom,
  const std::vector<int>& labels,
  const std::vector<double>& factors)
{
  if (multigpu_) {
    scale_bath_groups(factors.data());
    return;
  }
  group_factors_.copy_from_host(factors.data());
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  gpu_scale_velocity_n_groups<<<(n + 127) / 128, 128>>>(
    n,
    labels.size(),
    group_labels_.data(),
    group_factors_.data(),
    group.label.data(),
    group_com_velocity_x_.data(),
    group_com_velocity_y_.data(),
    group_com_velocity_z_.data(),
    v,
    v + n,
    v + 2 * n);
  GPU_CHECK_KERNEL
}

void Ensemble::scale_positions_npt(Atom& atom, const double* factors)
{
  for (auto local_atoms : make_atom_range(multigpu_, atom)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    double* x = local_atoms.atom.position_per_atom.data();
    const int blocks = (n + 127) / 128;
    if (num_target_pressure_components == 1) {
      gpu_pressure_isotropic<<<blocks, 128, 0, local_atoms.stream>>>(
        n, factors[0], x, x + n, x + 2 * n);
    } else if (num_target_pressure_components == 3) {
      gpu_pressure_orthogonal<<<blocks, 128, 0, local_atoms.stream>>>(
        n, factors[0], factors[1], factors[2], x, x + n, x + 2 * n);
    } else {
      gpu_pressure_triclinic<<<blocks, 128, 0, local_atoms.stream>>>(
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
