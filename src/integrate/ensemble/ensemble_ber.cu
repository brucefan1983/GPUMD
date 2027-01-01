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
H. J. C. Berendsen et al. J. Chem. Phys. 81, 3684 (1984).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_ber.cuh"
#include "integrate/npt_barostat.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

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

  parse_temperature(tokens, temperature1_, temperature2_);
  if (type == EnsembleType::NVT_BER) {
    printf("Use NVT ensemble for this run.\n");
    printf("    choose the Berendsen method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
  } else {
    parse_pressure(tokens, box, temperature2_);
  }
  temperature_coupling = 1.0 / temperature_coupling;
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
  const double* g_prop,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N && g_prop[0] > 0.0) {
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

  double cpu_thermo[8];
  const int count =
    type == EnsembleType::NVT_BER ? 1 : (num_target_pressure_components == 6 ? 8 : 5);
  const auto* device_temperature =
    temperature_for_scaling(box.get_volume(), group, atom, thermo, cpu_thermo, count);
  if (temperature_coupling > 1.0e-5) {
    if (!device_temperature) {
      const double t = cpu_thermo[0];
      if (t > 0.0) {
        const double factor = sqrt(1.0 + temperature_coupling * (temperature / t - 1.0));
        scale_velocity_global(factor, atom);
      }
    } else {
      gpu_berendsen_temperature<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
        number_of_atoms,
        temperature,
        temperature_coupling,
        device_temperature,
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
