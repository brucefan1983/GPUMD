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
The stochastic cell rescaling barostat (combined with the BDP thermostat):
[1] Mattia Bernetti and Giovanni Bussi,
Pressure control using stochastic cell rescaling,
J. Chem. Phys. 153, 114107 (2020).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_npt_scr.cuh"
#include "integrate/npt_barostat.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <chrono>

void Ensemble_NPT_SCR::initialize_rng()
{
#ifdef DEBUG
  rng_ = std::mt19937(12345678);
#else
  rng_ = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
};

Ensemble_NPT_SCR::Ensemble_NPT_SCR(const std::vector<std::string>& tokens, const Box& box)
{
  const int num_param = tokens.size();
  type = EnsembleType::NPT_SCR;
  if (num_param != 18 && num_param != 12 && num_param != 8) {
    PRINT_INPUT_ERROR("ensemble npt_scr should have 6, 10, or 16 parameters.");
  }

  parse_temperature(tokens, temperature1_, temperature2_);
  parse_pressure(tokens, box, temperature2_);
}

double Ensemble_NPT_SCR::get_temperature1() const { return temperature1_; }

double Ensemble_NPT_SCR::get_temperature2() const { return temperature2_; }

int Ensemble_NPT_SCR::get_num_target_pressure_components() const
{
  return num_target_pressure_components;
}

void Ensemble_NPT_SCR::initialize_run(const double, Atom&, Box&, const std::vector<Group>&)
{
  initialize_rng();
}

void Ensemble_NPT_SCR::compute1(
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

void Ensemble_NPT_SCR::compute2(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  const int number_of_atoms = atom.number_of_atoms;

  velocity_verlet(false, time_step, group, atom);

  int N_fixed = (fixed_group == -1) ? 0 : group[fixed_grouping_method].cpu_size[fixed_group];
  double cpu_thermo[8];
  find_thermo(
    box.get_volume(), group, atom, thermo, cpu_thermo, num_target_pressure_components == 6 ? 8 : 5);

  double ek = cpu_thermo[0];
  int ndeg = 3 * (number_of_atoms - N_fixed);
  ek *= ndeg * K_B * 0.5;
  const auto noise = draw_resamplekin_noise(ndeg, rng_, default_svr_gaussian_cache());
  const double factor = svr_velocity_factor(ek, ndeg, temperature, temperature_coupling, noise);
  scale_velocity_global(factor, atom);

  double mu[9];
  update_npt_box(*this, box, cpu_thermo + 2, mu, &rng_);
  scale_positions_npt(atom, mu);
}
