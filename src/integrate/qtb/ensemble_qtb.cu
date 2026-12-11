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
The QTB thermostat based on a colored noise filter:
[1] Dammak, T., et al. Phys. Rev. Lett. 103, 190601 (2009).

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_qtb.cuh"
#include "integrate/langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstdlib>

namespace
{
static __global__ void gpu_initialize_qtb_history(
  gpurandState* states,
  const int N,
  const int nfreq2,
  double* random_array_0,
  double* random_array_1,
  double* random_array_2)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurandState state = states[n];
    const int offset = n * nfreq2;
    for (int m = 0; m < nfreq2; ++m) {
      random_array_0[offset + m] = gpurand_normal_double(&state) / sqrt(12.0);
      random_array_1[offset + m] = gpurand_normal_double(&state) / sqrt(12.0);
      random_array_2[offset + m] = gpurand_normal_double(&state) / sqrt(12.0);
    }
    states[n] = state;
  }
}

static __global__ void gpu_refresh_qtb_random_force(
  gpurandState* states,
  const int N,
  const int nfreq2,
  const double* time_H,
  const double gamma3_prefactor,
  const double* mass,
  double* random_array_0,
  double* random_array_1,
  double* random_array_2,
  double* fran_x,
  double* fran_y,
  double* fran_z)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurandState state = states[n];
    const int offset = n * nfreq2;

    for (int m = 0; m < nfreq2 - 1; ++m) {
      random_array_0[offset + m] = random_array_0[offset + m + 1];
      random_array_1[offset + m] = random_array_1[offset + m + 1];
      random_array_2[offset + m] = random_array_2[offset + m + 1];
    }
    random_array_0[offset + nfreq2 - 1] = gpurand_normal_double(&state) / sqrt(12.0);
    random_array_1[offset + nfreq2 - 1] = gpurand_normal_double(&state) / sqrt(12.0);
    random_array_2[offset + nfreq2 - 1] = gpurand_normal_double(&state) / sqrt(12.0);

    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_z = 0.0;
    for (int m = 0; m < nfreq2; ++m) {
      const int reverse_index = offset + nfreq2 - m - 1;
      const double h = time_H[m];
      sum_x += h * random_array_0[reverse_index];
      sum_y += h * random_array_1[reverse_index];
      sum_z += h * random_array_2[reverse_index];
    }

    const double gamma3 = gamma3_prefactor * sqrt(mass[n]);
    fran_x[n] = sum_x * gamma3;
    fran_y[n] = sum_y * gamma3;
    fran_z[n] = sum_z * gamma3;

    states[n] = state;
  }
}

static __global__ void gpu_apply_qtb_half_step(
  const int N,
  const double dt_half,
  const double fric_coef,
  const double* mass,
  const double* fran_x,
  const double* fran_y,
  const double* fran_z,
  double* vx,
  double* vy,
  double* vz)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const double mass_inv = 1.0 / mass[n];
    vx[n] += dt_half * (fran_x[n] * mass_inv - fric_coef * vx[n]);
    vy[n] += dt_half * (fran_y[n] * mass_inv - fric_coef * vy[n]);
    vz[n] += dt_half * (fran_z[n] * mass_inv - fric_coef * vz[n]);
  }
}

} // namespace

Ensemble_QTB::Ensemble_QTB(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  type = EnsembleType::NVT_QTB;
  num_target_pressure_components = 0;
  if (num_param < 5 || num_param % 2 == 0) {
    PRINT_INPUT_ERROR(
      "ensemble nvt_qtb should have 3 required parameters plus optional key-value pairs.");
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

  int i = 5;
  while (i < num_param) {
    if (tokens[i] == "f_max") {
      if (!is_valid_real(tokens[i + 1], &f_max_input_)) {
        PRINT_INPUT_ERROR("f_max should be a number.");
      }
      if (f_max_input_ <= 0.0) {
        PRINT_INPUT_ERROR("f_max should > 0.");
      }
    } else if (tokens[i] == "N_f") {
      if (!is_valid_int(tokens[i + 1], &n_f_input_)) {
        PRINT_INPUT_ERROR("N_f should be an integer.");
      }
      if (n_f_input_ <= 0) {
        PRINT_INPUT_ERROR("N_f should > 0.");
      }
    } else {
      PRINT_INPUT_ERROR("Unknown nvt_qtb optional keyword.");
    }
    i += 2;
  }

  printf("Use NVT ensemble for this run.\n");
  printf("    choose the quantum thermal bath method.\n");
  printf("    initial temperature is %g K.\n", temperature1_);
  printf("    final temperature is %g K.\n", temperature2_);
  printf("    tau_T is %g time_step.\n", temperature_coupling);
  printf("    f_max is %g ps^-1.\n", f_max_input_);
  printf("    N_f is %d.\n", n_f_input_);
}

double Ensemble_QTB::get_temperature1() const { return temperature1_; }

double Ensemble_QTB::get_temperature2() const { return temperature2_; }

void Ensemble_QTB::initialize_run(
  const double time_step, Atom& atom, Box&, const std::vector<Group>&)
{
  init_qtb_common(
    atom.number_of_atoms, temperature, temperature_coupling, time_step, f_max_input_, n_f_input_);
}

void Ensemble_QTB::init_qtb_common(
  int N, double T, double Tc, double dt_input, double f_max_input, int N_f_input)
{
  number_of_atoms_ = N;
  temperature = T;
  temperature_coupling = Tc;
  dt_ = dt_input;
  N_f_ = N_f_input;
  nfreq2_ = 2 * N_f_;

  f_max_natural_ = f_max_input * TIME_UNIT_CONVERSION / 1000.0;

  int alpha_estimate = int(1.0 / (2.0 * f_max_natural_ * dt_));
  if (alpha_estimate < 1) {
    alpha_ = 1;
  } else {
    alpha_ = alpha_estimate;
  }

  h_timestep_ = alpha_ * dt_;
  fric_coef_ = 1.0 / (temperature_coupling * dt_);
  counter_mu_ = 0;
  last_filter_temperature_ = -1.0;

  time_H_host_.resize(nfreq2_, 0.0);
  time_H_device_.resize(nfreq2_);

  random_array_0_.resize(size_t(number_of_atoms_) * size_t(nfreq2_));
  random_array_1_.resize(size_t(number_of_atoms_) * size_t(nfreq2_));
  random_array_2_.resize(size_t(number_of_atoms_) * size_t(nfreq2_));
  fran_.resize(size_t(number_of_atoms_) * 3);

  curand_states_.resize(number_of_atoms_);
  initialize_curand_states<<<(number_of_atoms_ - 1) / 128 + 1, 128>>>(
    curand_states_.data(), number_of_atoms_, rand());
  GPU_CHECK_KERNEL

  gpu_initialize_qtb_history<<<(number_of_atoms_ - 1) / 128 + 1, 128>>>(
    curand_states_.data(),
    number_of_atoms_,
    nfreq2_,
    random_array_0_.data(),
    random_array_1_.data(),
    random_array_2_.data());
  GPU_CHECK_KERNEL
}

void Ensemble_QTB::update_time_filter(const double target_temperature)
{
  if (fabs(target_temperature - last_filter_temperature_) < 1.0e-12) {
    return;
  }

  std::vector<double> omega_H(nfreq2_, 0.0);

  for (int k = 0; k < nfreq2_; ++k) {
    const double k_shift = k - N_f_;
    const double f_k = k_shift / (nfreq2_ * h_timestep_);

    if (k == N_f_) {
      omega_H[k] = sqrt(K_B * target_temperature);
      continue;
    }

    const double energy_k = 2.0 * PI * HBAR * fabs(f_k);
    const double x = energy_k / (K_B * target_temperature);
    double qfactor = 0.5;
    if (x < 200.0) {
      qfactor += 1.0 / (exp(x) - 1.0);
    }

    omega_H[k] = sqrt(energy_k * qfactor);
    const double numerator = sin(k_shift * PI / (2.0 * alpha_ * N_f_));
    const double denominator = sin(k_shift * PI / (2.0 * N_f_));
    omega_H[k] *= alpha_ * numerator / denominator;
  }

  for (int n = 0; n < nfreq2_; ++n) {
    double value = 0.0;
    const double t_n = n - N_f_;
    for (int k = 0; k < nfreq2_; ++k) {
      const double omega_k = (k - N_f_) * PI / N_f_;
      value += omega_H[k] * cos(omega_k * t_n);
    }
    time_H_host_[n] = value / nfreq2_;
  }

  time_H_device_.copy_from_host(time_H_host_.data());
  last_filter_temperature_ = target_temperature;
}

void Ensemble_QTB::refresh_colored_random_force(const Atom& atom)
{
  const double gamma3_prefactor = sqrt(2.0 * fric_coef_ * 12.0 / h_timestep_);
  gpu_refresh_qtb_random_force<<<(number_of_atoms_ - 1) / 128 + 1, 128>>>(
    curand_states_.data(),
    number_of_atoms_,
    nfreq2_,
    time_H_device_.data(),
    gamma3_prefactor,
    atom.mass.data(),
    random_array_0_.data(),
    random_array_1_.data(),
    random_array_2_.data(),
    fran_.data(),
    fran_.data() + number_of_atoms_,
    fran_.data() + number_of_atoms_ * 2);
  GPU_CHECK_KERNEL
}

void Ensemble_QTB::apply_qtb_half_step(Atom& atom)
{
  const double dt_half = 0.5 * dt_;

  gpu_apply_qtb_half_step<<<(number_of_atoms_ - 1) / 128 + 1, 128>>>(
    number_of_atoms_,
    dt_half,
    fric_coef_,
    atom.mass.data(),
    fran_.data(),
    fran_.data() + number_of_atoms_,
    fran_.data() + 2 * number_of_atoms_,
    atom.velocity_per_atom.data(),
    atom.velocity_per_atom.data() + number_of_atoms_,
    atom.velocity_per_atom.data() + 2 * number_of_atoms_);
  GPU_CHECK_KERNEL

  gpu_find_momentum<<<4, 1024>>>(
    number_of_atoms_,
    atom.mass.data(),
    atom.velocity_per_atom.data(),
    atom.velocity_per_atom.data() + number_of_atoms_,
    atom.velocity_per_atom.data() + 2 * number_of_atoms_);
  GPU_CHECK_KERNEL

  gpu_correct_momentum<<<(number_of_atoms_ - 1) / 128 + 1, 128>>>(
    number_of_atoms_,
    atom.velocity_per_atom.data(),
    atom.velocity_per_atom.data() + number_of_atoms_,
    atom.velocity_per_atom.data() + 2 * number_of_atoms_);
  GPU_CHECK_KERNEL
}

void Ensemble_QTB::compute1(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (counter_mu_ == 0) {
    update_time_filter(temperature);
    refresh_colored_random_force(atom);
  }

  apply_qtb_half_step(atom);

#ifdef USE_NEPCG
  velocity_verlet_cg(
    true,
    time_step,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);
#else
  velocity_verlet(
    true,
    time_step,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);
#endif
}

void Ensemble_QTB::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force)
{
#ifdef USE_NEPCG
  velocity_verlet_cg(
    false,
    time_step,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);
#else
  velocity_verlet(
    false,
    time_step,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);
#endif

  apply_qtb_half_step(atom);

  find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    atom.potential_per_atom,
    atom.velocity_per_atom,
    atom.virial_per_atom,
    thermo);

  counter_mu_ = (counter_mu_ + 1) % alpha_;
}
