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
The Langevin thermostat with the BAOAB splitting:
[1] Leimkuhler, Benedict, and Charles Matthews. Applied Mathematics Research
    eXpress 2013.1 (2013): 34-56.
[2] Fass, Josh, et al. Entropy 20.5 (2018): 318.

Major contributors:
  Jintu Zhang: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_bao.cuh"
#include "langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>

Ensemble_BAO::Ensemble_BAO(const std::vector<std::string>& tokens) { parse(tokens); }

void Ensemble_BAO::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (tokens[1] != "nvt_bao") {
    PRINT_INPUT_ERROR("Invalid BAOAB Langevin ensemble type.");
  }
  type = EnsembleType::NVT_BAO;
  if (num_param != 5) {
    PRINT_INPUT_ERROR("ensemble nvt_bao should have 3 parameters.");
  }

  if (!is_valid_real(tokens[2], &temperature1_)) {
    PRINT_INPUT_ERROR("Initial temperature should be a number.");
  }
  if (temperature1_ <= 0.0) {
    PRINT_INPUT_ERROR("Initial temperature should > 0.");
  }
  if (!is_valid_real(tokens[3], &temperature2_)) {
    PRINT_INPUT_ERROR("Final temperature should be a number.");
  }
  if (temperature2_ <= 0.0) {
    PRINT_INPUT_ERROR("Final temperature should > 0.");
  }
  temperature = temperature1_;
  if (!is_valid_real(tokens[4], &temperature_coupling)) {
    PRINT_INPUT_ERROR("Temperature coupling should be a number.");
  }
  if (temperature_coupling < 1.0) {
    PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
  }

  printf("Use NVT ensemble for this run.\n");
  printf("    choose the BAOAB Langevin method.\n");
  printf("    initial temperature is %g K.\n", temperature1_);
  printf("    final temperature is %g K.\n", temperature2_);
  printf("    tau_T is %g time_step.\n", temperature_coupling);
}

double Ensemble_BAO::get_temperature1() const { return temperature1_; }

double Ensemble_BAO::get_temperature2() const { return temperature2_; }

void Ensemble_BAO::initialize_run(const double, Atom& atom, Box&, const std::vector<Group>&)
{
  if (type != EnsembleType::NVT_BAO) {
    return;
  }

  c1_ = exp(-1.0 / temperature_coupling);
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
  if (multigpu_) {
    local_states_.initialize(*multigpu_, rand());
    return;
  }
  const int number_of_atoms = atom.number_of_atoms;
  curand_states_.resize(number_of_atoms);
  int grid_size = (number_of_atoms - 1) / 128 + 1;
  initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), number_of_atoms, rand());
  GPU_CHECK_KERNEL
}

Ensemble_BAO::Ensemble_BAO(
  EnsembleType type_input,
  int source_input,
  int sink_input,
  int source_size,
  int sink_size,
  int source_offset,
  int sink_offset,
  double T,
  double Tc,
  double dT)
{
  type = type_input;
  temperature = T;
  temperature_coupling = Tc;
  delta_temperature = dT;
  source = source_input;
  sink = sink_input;
  N_source_ = source_size;
  N_sink_ = sink_size;
  offset_source_ = source_offset;
  offset_sink_ = sink_offset;
  c1_ = exp(-1.0 / temperature_coupling);
  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (T + dT));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (T - dT));
  curand_states_source_.resize(N_source_);
  curand_states_sink_.resize(N_sink_);
  int grid_size_source = (N_source_ - 1) / 128 + 1;
  int grid_size_sink = (N_sink_ - 1) / 128 + 1;
  initialize_curand_states<<<grid_size_source, 128>>>(
    curand_states_source_.data(), N_source_, rand());
  GPU_CHECK_KERNEL
  initialize_curand_states<<<grid_size_sink, 128>>>(curand_states_sink_.data(), N_sink_, rand());
  GPU_CHECK_KERNEL
  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
}

// wrapper of the global Langevin thermostatting kernels
void Ensemble_BAO::integrate_nvt_lan(
  const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom)
{
  if (multigpu_) {
    local_states_.apply(*multigpu_, c1_, c2_);
    return;
  }
  const int number_of_atoms = mass.size();

  gpu_langevin<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    curand_states_.data(),
    number_of_atoms,
    c1_,
    c2_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_find_momentum<<<4, 1024>>>(
    number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_correct_momentum<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}

// wrapper of the local Langevin thermostatting kernels
void Ensemble_BAO::integrate_heat_lan(
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();

  int Ng = group[0].number;

  std::vector<double> ek2(Ng);
  GPU_Vector<double> ke(Ng);

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] += ek2[source] * 0.5;
  energy_transferred[1] += ek2[sink] * 0.5;

  gpu_langevin<<<(N_source_ - 1) / 128 + 1, 128>>>(
    curand_states_source_.data(),
    N_source_,
    offset_source_,
    group[0].contents.data(),
    c1_,
    c2_source_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_langevin<<<(N_sink_ - 1) / 128 + 1, 128>>>(
    curand_states_sink_.data(),
    N_sink_,
    offset_sink_,
    group[0].contents.data(),
    c1_,
    c2_sink_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] -= ek2[source] * 0.5;
  energy_transferred[1] -= ek2[sink] * 0.5;
}

void Ensemble_BAO::compute1(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box&,
  Atom& atom,
  GPU_Vector<double>&)
{
  velocity_verlet_v(time_step, group, atom);
  velocity_verlet_x(0.5 * time_step, group, atom);
  if (type == EnsembleType::NVT_BAO) {
    integrate_nvt_lan(atom.mass, atom.velocity_per_atom);
  } else {
    integrate_heat_lan(group, atom.mass, atom.velocity_per_atom);
  }
  velocity_verlet_x(0.5 * time_step, group, atom);
}

void Ensemble_BAO::compute2(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  velocity_verlet_v(time_step, group, atom);
  if (type == EnsembleType::NVT_BAO) {
    find_thermo(box.get_volume(), group, atom, thermo);
  }
}
