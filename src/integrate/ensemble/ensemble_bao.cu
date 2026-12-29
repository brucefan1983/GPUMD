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
[1] Leimkuhler, Benedict, and Charles Matthews. Applied Mathematics Research
    eXpress 2013.1 (2013): 34-56.
[2] Fass, Josh, et al. Entropy 20.5 (2018): 318.

Major contributors:
  Jintu Zhang: Initial implementation.
  Zheyong Fan: Fixed temperature ramps in the BAOAB thermostat.
------------------------------------------------------------------------------*/

#include "ensemble_bao.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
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

  parse_temperature(tokens, temperature1_, temperature2_);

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
  c1_ = exp(-1.0 / temperature_coupling);
  local_states_.initialize(get_local_atoms(atom), rand());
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
  const double c2 = sqrt((1 - c1_ * c1_) * K_B * temperature);
  local_states_.apply(atom, c1_, c2);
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
  find_thermo(box.get_volume(), group, atom, thermo);
}
