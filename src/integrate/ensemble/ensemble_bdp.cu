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
Reference:
G. Bussi et al. J. Chem. Phys. 126, 014101 (2007).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_bdp.cuh"
#include "integrate/svr_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <chrono>

void Ensemble_BDP::initialize_rng()
{
#ifdef DEBUG
  rng_ = std::mt19937(12345678);
#else
  rng_ = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
};

Ensemble_BDP::Ensemble_BDP(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  parse(tokens, group);
}

void Ensemble_BDP::parse(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (tokens[1] == "nvt_bdp") {
    type = EnsembleType::NVT_BDP;
    if (num_param != 5) {
      PRINT_INPUT_ERROR("ensemble nvt_bdp should have 3 parameters.");
    }

    parse_temperature(tokens, temperature1_, temperature2_);
    printf("Use NVT ensemble for this run.\n");
    printf("    choose the Bussi-Donadio-Parrinello method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    return;
  }

  if (tokens[1] != "heat_bdp") {
    PRINT_INPUT_ERROR("Invalid Bussi-Donadio-Parrinello ensemble type.");
  }
  type = EnsembleType::HEAT_BDP;
  if (num_param != 7) {
    PRINT_INPUT_ERROR("ensemble heat_bdp should have 5 parameters.");
  }

  parse_heat_temperature(tokens);
  parse_heat_groups(tokens, group);

  printf("Integrate with heating and cooling for this run.\n");
  printf("    choose the Bussi-Donadio-Parrinello method.\n");
  printf("    average temperature is %g K.\n", temperature);
  printf("    tau_T is %g time_step.\n", temperature_coupling);
  printf("    delta_T is %g K.\n", delta_temperature);
  printf("    T_hot is %g K.\n", temperature + delta_temperature);
  printf("    T_cold is %g K.\n", temperature - delta_temperature);
  printf("    heat source is group %d in grouping method 0.\n", source);
  printf("    heat sink is group %d in grouping method 0.\n", sink);
}

double Ensemble_BDP::get_temperature1() const { return temperature1_; }

double Ensemble_BDP::get_temperature2() const { return temperature2_; }

void Ensemble_BDP::initialize_run(const double, Atom& atom, Box&, const std::vector<Group>& group)
{
  initialize_rng();
  default_svr_gaussian_cache() = {};
  if (type == EnsembleType::HEAT_BDP) {
    energy_transferred[0] = 0.0;
    energy_transferred[1] = 0.0;
    bath_dof_ = {bath_dof(group, source, true), bath_dof(group, sink, true)};
    initialize_baths(atom, {source, sink});
  }
}

void Ensemble_BDP::integrate_nvt_bdp_2(
  const double time_step,
  const double volume,
  const std::vector<Group>& group,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  velocity_verlet(false, time_step, group, atom);
  double current_temperature;
  find_thermo(volume, group, atom, thermo, &current_temperature, 1);

  const int ndeg = get_temperature_dof(atom.number_of_atoms, group);
  const double kinetic_energy = current_temperature * (ndeg * K_B * 0.5);
  check_svr_kinetic_energy(kinetic_energy);
  const auto noise = draw_resamplekin_noise(ndeg, rng_, default_svr_gaussian_cache());
  const double factor =
    svr_velocity_factor(kinetic_energy, ndeg, temperature, temperature_coupling, noise);
  scale_velocity_global(factor, atom);
}

void Ensemble_BDP::integrate_heat_bdp_2(
  const double time_step, const std::vector<Group>& group, Atom& atom)
{
  velocity_verlet(false, time_step, group, atom);
  const double* ek2 = find_bath_kinetic_energies(group, atom);
  const double ek[2] = {0.5 * ek2[0], 0.5 * ek2[1]};
  check_svr_kinetic_energy(ek[0]);
  check_svr_kinetic_energy(ek[1]);

  const double kT[2] = {
    K_B * (temperature + delta_temperature), K_B * (temperature - delta_temperature)};
  auto& cache = default_svr_gaussian_cache();
  double factors[2], factor_squared[2];
  for (int i = 0; i < 2; ++i) {
    const int dN = bath_dof_[i];
    const auto noise = draw_resamplekin_noise(dN, rng_, cache);
    factors[i] =
      resampled_velocity_factor(ek[i], dN * kT[i] * 0.5, dN, temperature_coupling, noise);
    factor_squared[i] = factors[i] * factors[i];
  }
  for (int i = 0; i < 2; ++i)
    energy_transferred[i] += ek[i] * (1.0 - factor_squared[i]);
  scale_bath_groups(atom, group, factors);
}

void Ensemble_BDP::compute1(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box&,
  Atom& atom,
  GPU_Vector<double>&)
{
  velocity_verlet(true, time_step, group, atom);
}

void Ensemble_BDP::compute2(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  if (type == EnsembleType::NVT_BDP) {
    integrate_nvt_bdp_2(time_step, box.get_volume(), group, atom, thermo);
  } else {
    integrate_heat_bdp_2(time_step, group, atom);
  }
}
