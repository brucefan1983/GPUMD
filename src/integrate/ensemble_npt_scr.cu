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
#include "npt_barostat.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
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

  double elastic_modulus[6] = {0.0};
  if (num_param == 12) {
    for (int i = 0; i < 3; ++i) {
      if (!is_valid_real(tokens[5 + i], &target_pressure[i])) {
        PRINT_INPUT_ERROR("Pressure should be a number.");
      }
    }
    for (int i = 0; i < 3; ++i) {
      if (!is_valid_real(tokens[8 + i], &elastic_modulus[i])) {
        PRINT_INPUT_ERROR("elastic modulus should be a number.");
      }
      if (elastic_modulus[i] <= 0.0) {
        PRINT_INPUT_ERROR("elastic modulus should > 0.");
      }
    }
    num_target_pressure_components = 3;
    if (
      box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 || box.cpu_h[5] != 0 ||
      box.cpu_h[6] != 0 || box.cpu_h[7] != 0) {
      PRINT_INPUT_ERROR("Cannot use triclinic box with only 3 target pressure components.");
    }
  } else if (num_param == 8) {
    if (!is_valid_real(tokens[5], &target_pressure[0])) {
      PRINT_INPUT_ERROR("Pressure should be a number.");
    }
    if (!is_valid_real(tokens[6], &elastic_modulus[0])) {
      PRINT_INPUT_ERROR("elastic modulus should be a number.");
    }
    if (elastic_modulus[0] <= 0.0) {
      PRINT_INPUT_ERROR("elastic modulus should > 0.");
    }
    num_target_pressure_components = 1;
    if (
      box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 || box.cpu_h[5] != 0 ||
      box.cpu_h[6] != 0 || box.cpu_h[7] != 0) {
      PRINT_INPUT_ERROR("Cannot use triclinic box with only 1 target pressure component.");
    }
    if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
      PRINT_INPUT_ERROR(
        "Cannot use isotropic pressure with non-periodic boundary in any direction.");
    }
  } else {
    for (int i = 0; i < 6; ++i) {
      if (!is_valid_real(tokens[5 + i], &target_pressure[i])) {
        PRINT_INPUT_ERROR("Pressure should be a number.");
      }
    }
    for (int i = 0; i < 6; ++i) {
      if (!is_valid_real(tokens[11 + i], &elastic_modulus[i])) {
        PRINT_INPUT_ERROR("elastic modulus should be a number.");
      }
      if (elastic_modulus[i] <= 0.0) {
        PRINT_INPUT_ERROR("elastic modulus should > 0.");
      }
    }
    num_target_pressure_components = 6;
    if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
      PRINT_INPUT_ERROR(
        "Cannot use 6 pressure components with non-periodic boundary in any direction.");
    }
  }

  double tau_p;
  int index_pressure_coupling = num_target_pressure_components * 2 + 5;
  if (!is_valid_real(tokens[index_pressure_coupling], &tau_p)) {
    PRINT_INPUT_ERROR("Pressure coupling should be a number.");
  }
  if (tau_p < 1.0) {
    PRINT_INPUT_ERROR("Pressure coupling should >= 1.");
  }
  for (int i = 0; i < num_target_pressure_components; ++i) {
    pressure_coupling[i] = 1.0 / (tau_p * 3.0 * elastic_modulus[i]);
    if (elastic_modulus[i] > 2.0e3) {
      pressure_coupling[i] = 0.0;
    }
  }

  printf("Use NPT ensemble for this run.\n");
  printf("    choose the SCR method.\n");
  printf("    initial temperature is %g K.\n", temperature1_);
  printf("    final temperature is %g K.\n", temperature2_);
  printf("    tau_T is %g time_step.\n", temperature_coupling);
  if (num_target_pressure_components == 1) {
    printf("    isotropic pressure is %g GPa.\n", target_pressure[0]);
    printf("    bulk modulus is %g GPa.\n", elastic_modulus[0]);
  } else if (num_target_pressure_components == 3) {
    printf("    pressure_xx is %g GPa.\n", target_pressure[0]);
    printf("    pressure_yy is %g GPa.\n", target_pressure[1]);
    printf("    pressure_zz is %g GPa.\n", target_pressure[2]);
    printf("    modulus_xx is %g GPa.\n", elastic_modulus[0]);
    printf("    modulus_yy is %g GPa.\n", elastic_modulus[1]);
    printf("    modulus_zz is %g GPa.\n", elastic_modulus[2]);
  } else {
    printf("    pressure_xx is %g GPa.\n", target_pressure[0]);
    printf("    pressure_yy is %g GPa.\n", target_pressure[1]);
    printf("    pressure_zz is %g GPa.\n", target_pressure[2]);
    printf("    pressure_yz is %g GPa.\n", target_pressure[3]);
    printf("    pressure_xz is %g GPa.\n", target_pressure[4]);
    printf("    pressure_xy is %g GPa.\n", target_pressure[5]);
    printf("    modulus_xx is %g GPa.\n", elastic_modulus[0]);
    printf("    modulus_yy is %g GPa.\n", elastic_modulus[1]);
    printf("    modulus_zz is %g GPa.\n", elastic_modulus[2]);
    printf("    modulus_yz is %g GPa.\n", elastic_modulus[3]);
    printf("    modulus_xz is %g GPa.\n", elastic_modulus[4]);
    printf("    modulus_xy is %g GPa.\n", elastic_modulus[5]);
  }
  printf("    tau_p is %g time_step.\n", tau_p);

  for (int i = 0; i < num_target_pressure_components; ++i) {
    target_pressure[i] /= PRESSURE_UNIT_CONVERSION;
    pressure_coupling[i] *= PRESSURE_UNIT_CONVERSION;
  }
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
  find_thermo(box.get_volume(), group, atom, thermo);

  // Temperature and pressure use the same thermo result. Copy them together
  // to avoid a second blocking device-to-host transfer in every step.
  double cpu_thermo[8];
  thermo.copy_to_host(cpu_thermo, 8);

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
