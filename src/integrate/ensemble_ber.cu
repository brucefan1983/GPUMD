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
The Berendsen thermostat and barostat:
[1] H. J. C. Berendsen et al. J. Chem. Phys. 81, 3684 (1984).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_ber.cuh"
#include "npt_barostat.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

Ensemble_BER::Ensemble_BER(const std::vector<std::string>& tokens, const Box& box)
{
  parse(tokens, box);
}

void Ensemble_BER::parse(const std::vector<std::string>& tokens, const Box& box)
{
  const int num_param = tokens.size();
  num_target_pressure_components = 0;

  if (tokens[1] == "nvt_ber") {
    type = EnsembleType::NVT_BER;
    if (num_param != 5) {
      PRINT_INPUT_ERROR("ensemble nvt_ber should have 3 parameters.");
    }
  } else if (tokens[1] == "npt_ber") {
    type = EnsembleType::NPT_BER;
    if (num_param != 18 && num_param != 12 && num_param != 8) {
      PRINT_INPUT_ERROR("ensemble npt_ber should have 6, 10, or 16 parameters.");
    }
  } else {
    PRINT_INPUT_ERROR("Invalid Berendsen ensemble type.");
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

  double tau_temperature;
  if (!is_valid_real(tokens[4], &tau_temperature)) {
    PRINT_INPUT_ERROR("Temperature coupling should be a number.");
  }
  if (tau_temperature < 1.0) {
    PRINT_INPUT_ERROR(
      "Temperature coupling should >= 1. \n(We have changed the convention for this "
      "input starting from GPUMD-V3.0; See the manual for details.)");
  }

  temperature = temperature1_;
  temperature_coupling = 1.0 / tau_temperature;

  if (type == EnsembleType::NVT_BER) {
    printf("Use NVT ensemble for this run.\n");
    printf("    choose the Berendsen method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", tau_temperature);
    return;
  }

  double elastic_modulus[6];
  if (num_param == 12) {
    num_target_pressure_components = 3;
    for (int i = 0; i < num_target_pressure_components; ++i) {
      if (!is_valid_real(tokens[5 + i], &target_pressure[i])) {
        PRINT_INPUT_ERROR("Pressure should be a number.");
      }
    }
    for (int i = 0; i < num_target_pressure_components; ++i) {
      if (!is_valid_real(tokens[8 + i], &elastic_modulus[i])) {
        PRINT_INPUT_ERROR("elastic modulus should be a number.");
      }
      if (elastic_modulus[i] <= 0.0) {
        PRINT_INPUT_ERROR("elastic modulus should > 0.");
      }
    }
    if (
      box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 || box.cpu_h[5] != 0 ||
      box.cpu_h[6] != 0 || box.cpu_h[7] != 0) {
      PRINT_INPUT_ERROR("Cannot use triclinic box with only 3 target pressure components.");
    }
  } else if (num_param == 8) {
    num_target_pressure_components = 1;
    if (!is_valid_real(tokens[5], &target_pressure[0])) {
      PRINT_INPUT_ERROR("Pressure should be a number.");
    }
    if (!is_valid_real(tokens[6], &elastic_modulus[0])) {
      PRINT_INPUT_ERROR("elastic modulus should be a number.");
    }
    if (elastic_modulus[0] <= 0.0) {
      PRINT_INPUT_ERROR("elastic modulus should > 0.");
    }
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
    num_target_pressure_components = 6;
    for (int i = 0; i < num_target_pressure_components; ++i) {
      if (!is_valid_real(tokens[5 + i], &target_pressure[i])) {
        PRINT_INPUT_ERROR("Pressure should be a number.");
      }
    }
    for (int i = 0; i < num_target_pressure_components; ++i) {
      if (!is_valid_real(tokens[11 + i], &elastic_modulus[i])) {
        PRINT_INPUT_ERROR("elastic modulus should be a number.");
      }
      if (elastic_modulus[i] <= 0.0) {
        PRINT_INPUT_ERROR("elastic modulus should > 0.");
      }
    }
    if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
      PRINT_INPUT_ERROR(
        "Cannot use 6 pressure components with non-periodic boundary in any direction.");
    }
  }

  double tau_pressure;
  const int index_pressure_coupling = num_target_pressure_components * 2 + 5;
  if (!is_valid_real(tokens[index_pressure_coupling], &tau_pressure)) {
    PRINT_INPUT_ERROR("Pressure coupling should be a number.");
  }
  if (tau_pressure < 1.0) {
    PRINT_INPUT_ERROR("Pressure coupling should >= 1. \n(We have changed the convention for this "
                      "input starting from GPUMD-V3.0; See the manual for details.)");
  }
  for (int i = 0; i < num_target_pressure_components; ++i) {
    pressure_coupling[i] = 1.0 / (tau_pressure * 3.0 * elastic_modulus[i]);
    if (elastic_modulus[i] > 2.0e3) {
      pressure_coupling[i] = 0.0;
    }
  }

  if (tau_temperature <= 100000) {
    printf("Use NPT ensemble for this run.\n");
    printf("    choose the Berendsen method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step\n", tau_temperature);
  } else {
    printf("Use NPH ensemble for this run.\n");
    printf("    choose the Berendsen method.\n");
    printf("    initial temperature is %g K but will not be used.\n", temperature1_);
    printf("    final temperature is %g K but will not be used.\n", temperature2_);
    printf("    tau_T is %g time_step but will not be used.\n", tau_temperature);
  }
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
  printf("    tau_p is %g time_step.\n", tau_pressure);

  for (int i = 0; i < num_target_pressure_components; ++i) {
    target_pressure[i] /= PRESSURE_UNIT_CONVERSION;
    pressure_coupling[i] *= PRESSURE_UNIT_CONVERSION;
  }
}

double Ensemble_BER::get_temperature1() const { return temperature1_; }

double Ensemble_BER::get_temperature2() const { return temperature2_; }

int Ensemble_BER::get_num_target_pressure_components() const
{
  return num_target_pressure_components;
}

static __global__ void gpu_berendsen_temperature(
  int N,
  double temperature,
  double coupling,
  double* g_prop,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    double factor = sqrt(1.0 + coupling * (temperature / g_prop[0] - 1.0));
    g_vx[i] *= factor;
    g_vy[i] *= factor;
    g_vz[i] *= factor;
  }
}

void Ensemble_BER::compute1(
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

void Ensemble_BER::compute2(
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

  find_thermo(box.get_volume(), group, atom, thermo);

  double cpu_thermo[8];
  if (type == EnsembleType::NPT_BER) {
    const int width = num_target_pressure_components == 6 ? 6 : 3;
    if (multigpu_)
      thermo.copy_to_host(cpu_thermo, width + 2);
    else
      CHECK(gpuMemcpy(
        cpu_thermo + 2, thermo.data() + 2, width * sizeof(double), gpuMemcpyDeviceToHost));
  }
  if (temperature_coupling > 1.0e-5) {
    if (multigpu_) {
      if (type != EnsembleType::NPT_BER)
        thermo.copy_to_host(cpu_thermo, 1);
      const double t = cpu_thermo[0];
      const double factor = sqrt(1.0 + temperature_coupling * (temperature / t - 1.0));
      scale_velocity_global(factor, atom);
    } else {
      gpu_berendsen_temperature<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
        number_of_atoms,
        temperature,
        temperature_coupling,
        thermo.data(),
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + number_of_atoms,
        atom.velocity_per_atom.data() + 2 * number_of_atoms);
      GPU_CHECK_KERNEL
    }
  }

  if (type == EnsembleType::NPT_BER) {
    double mu[9];
    update_npt_box(*this, box, cpu_thermo + 2, mu);
    scale_positions_npt(atom, mu);
  }
}
