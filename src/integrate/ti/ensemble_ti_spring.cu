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
Major contributors:
  Shuning Pan: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_ti_spring.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

namespace
{
static __global__ void gpu_add_spring_force(
  int number_of_atoms,
  Box box,
  double lambda,
  double* espring,
  double* k,
  double* x,
  double* y,
  double* z,
  double* x0,
  double* y0,
  double* z0,
  double* fx,
  double* fy,
  double* fz)
{
  double dx, dy, dz;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_atoms) {
    dx = x[i] - x0[i];
    dy = y[i] - y0[i];
    dz = z[i] - z0[i];
    apply_mic(box, dx, dy, dz);
    fx[i] = (1 - lambda) * fx[i] + lambda * (-k[i] * dx);
    fy[i] = (1 - lambda) * fy[i] + lambda * (-k[i] * dy);
    fz[i] = (1 - lambda) * fz[i] + lambda * (-k[i] * dz);
    espring[i] = 0.5 * k[i] * (dx * dx + dy * dy + dz * dz);
  }
}

static __global__ void gpu_add_msd(
  int number_of_atoms,
  Box box,
  double* k,
  double* x,
  double* y,
  double* z,
  double* x0,
  double* y0,
  double* z0)
{
  double dx, dy, dz;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_atoms) {
    dx = x[i] - x0[i];
    dy = y[i] - y0[i];
    dz = z[i] - z0[i];
    apply_mic(box, dx, dy, dz);
    k[i] += dx * dx + dy * dy + dz * dz;
  }
}

static __global__ void gpu_get_espring_sum(const int N, double* espring)
{
  //<<<1, 1024>>>
  int tid = threadIdx.x;
  int batch, n;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_data[1024];
  s_data[tid] = 0.0;

  for (batch = 0; batch < number_of_batches; batch++) {
    n = tid + batch * 1024;
    if (n < N)
      s_data[tid] += espring[n];
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset)
      s_data[tid] += s_data[tid + offset];
    __syncthreads();
  }
  if (tid == 0)
    espring[0] = s_data[0];
}

} // namespace

Ensemble_TI_Spring::Ensemble_TI_Spring(const std::vector<std::string>& tokens)
{
  const int num_params = tokens.size();
  temperature = 0.0;
  temperature_coupling = 100;
  int i = 2;
  while (i < num_params) {
    if (tokens[i] == "tswitch") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tswitch keyword.");
      auto_switch_ = false;
      if (!is_valid_int(tokens[i + 1], &t_switch_))
        PRINT_INPUT_ERROR("Wrong inputs for t_switch keyword.");
      if (t_switch_ < 2)
        PRINT_INPUT_ERROR("tswitch must be at least 2.");
      i += 2;
    } else if (tokens[i] == "tequil") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tequil keyword.");
      auto_switch_ = false;
      if (!is_valid_int(tokens[i + 1], &t_equil_))
        PRINT_INPUT_ERROR("Wrong inputs for t_equil keyword.");
      if (t_equil_ < 0)
        PRINT_INPUT_ERROR("tequil must be non-negative.");
      i += 2;
    } else if (tokens[i] == "temp") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for temp keyword.");
      if (!is_valid_real(tokens[i + 1], &temperature))
        PRINT_INPUT_ERROR("Wrong inputs for temp keyword.");
      i += 2;
    } else if (tokens[i] == "press") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for press keyword.");
      if (!is_valid_real(tokens[i + 1], &target_pressure_))
        PRINT_INPUT_ERROR("Wrong inputs for press keyword.");
      target_pressure_ /= PRESSURE_UNIT_CONVERSION;
      i += 2;
    } else if (tokens[i] == "tperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tperiod keyword.");
      if (!is_valid_real(tokens[i + 1], &temperature_coupling))
        PRINT_INPUT_ERROR("Wrong inputs for tperiod keyword.");
      if (temperature_coupling <= 0.0)
        PRINT_INPUT_ERROR("tperiod must be positive.");
      i += 2;
    } else if (tokens[i] == "spring") {
      i++;
      if (i >= num_params)
        PRINT_INPUT_ERROR("Spring keyword requires at least one type and force constant pair.");
      auto_k_ = false;
      double _k;
      while (i < num_params) {
        if (i + 1 >= num_params)
          PRINT_INPUT_ERROR("Spring type requires a force constant.");
        if (!is_valid_real(tokens[i + 1], &_k))
          PRINT_INPUT_ERROR("Wrong inputs for k keyword.");
        if (_k <= 0.0)
          PRINT_INPUT_ERROR("Spring constants must be positive.");
        spring_map_[tokens[i]] = _k;
        i += 2;
      }
    } else {
      PRINT_INPUT_ERROR("Unknown keyword.");
    }
  }
  if (temperature <= 0.0)
    PRINT_INPUT_ERROR("ti_spring requires a positive temperature.");
  if (!auto_switch_ && (t_switch_ < 0 || t_equil_ < 0)) {
    PRINT_INPUT_ERROR("Specify both tswitch and tequil, or omit both.");
  }
  printf(
    "Thermostat: target temperature is %f k, t_period is %f timesteps.\n",
    temperature,
    temperature_coupling);
  type = EnsembleType::NVT_LAN;
  c1_ = exp(-0.5 / temperature_coupling);
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
}

void Ensemble_TI_Spring::init(
  const int number_of_steps, const Atom& atom, const GPU_Vector<double>& thermo)
{
  if (auto_switch_) {
    t_switch_ = (int)(number_of_steps * 0.4);
    t_equil_ = (int)(number_of_steps * 0.1);
  }
  if (t_switch_ < 2) {
    PRINT_INPUT_ERROR("tswitch must be at least 2; increase the run length in automatic mode.");
  }
  if (t_equil_ > number_of_steps / 2 || t_switch_ > number_of_steps / 2 - t_equil_) {
    PRINT_INPUT_ERROR("run must be at least 2 * (tequil + tswitch) steps for TI.");
  }
  if (auto_k_ && t_equil_ == 0) {
    PRINT_INPUT_ERROR("Automatic spring constants require tequil greater than zero.");
  }
  if (!auto_switch_)
    printf("The number of steps should be set to %d!\n", 2 * (t_equil_ + t_switch_));
  printf(
    "Nonequilibrium thermodynamic integration: t_switch is %d timestep, t_equil is %d timesteps.\n",
    t_switch_,
    t_equil_);
  output_file_ = my_fopen("ti_spring.csv", "w");
  fprintf(output_file_, "lambda,dlambda,pe,espring\n");
  int N = atom.number_of_atoms;

  curand_states_.resize(N);
  int grid_size = (N - 1) / 128 + 1;
  initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), N, rand());
  GPU_CHECK_KERNEL

  thermo_cpu_.resize(thermo.size());
  gpu_k_.resize(N, 0);
  cpu_k_.resize(N, 0);
  gpu_espring_.resize(N);
  position_0_.resize(3 * N);
  CHECK(gpuMemcpy(
    position_0_.data(),
    atom.position_per_atom.data(),
    sizeof(double) * position_0_.size(),
    gpuMemcpyDeviceToDevice));

  if (!auto_k_) {
    for (int i = 0; i < N; i++) {
      const auto& ele = atom.get_symbol(i);
      if (spring_map_.find(ele) == spring_map_.end())
        PRINT_INPUT_ERROR("You must specify the spring constants for all the elements.");
      cpu_k_[i] = spring_map_[ele];
    }
    gpu_k_.copy_from_host(cpu_k_.data());
  }
}

void Ensemble_TI_Spring::find_thermo(
  const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo)
{
  Ensemble::find_thermo(box.get_volume(), group, atom, thermo);
  thermo.copy_to_host(thermo_cpu_.data());
  pe_ = thermo_cpu_[1];
  pressure_ = (thermo_cpu_[2] + thermo_cpu_[3] + thermo_cpu_[4]) / 3;
}

Ensemble_TI_Spring::~Ensemble_TI_Spring(void) { close_output_file(false); }

void Ensemble_TI_Spring::finalize_run(const Atom& atom, const Box& box)
{
  double kT = K_B * temperature;
  int N = atom.number_of_atoms;
  for (int i = 0; i < N; i++) {
    cpu_k_[i] = pow(cpu_k_[i] / atom.cpu_mass[i], 0.5);
    cpu_k_[i] = log(cpu_k_[i] * HBAR / kT);
    E_Ein_ += cpu_k_[i];
  }
  E_Ein_ = 3 * kT * E_Ein_ / N;
  V_ = box.get_volume() / N;

  FILE* yaml_file = my_fopen("ti_spring.yaml", "w");
  fprintf(yaml_file, "E_Einstein: %f\n", E_Ein_);
  fprintf(yaml_file, "E_diff: %f\n", E_diff_);
  fprintf(yaml_file, "F: %f\n", E_Ein_ + E_diff_);
  fprintf(yaml_file, "T: %f\n", temperature);
  fprintf(yaml_file, "V: %f\n", V_);
  fprintf(yaml_file, "P: %f\n", target_pressure_);
  fprintf(yaml_file, "G: %f\n", E_Ein_ + E_diff_ + target_pressure_ * V_);

  close_output_file(true);
  fclose(yaml_file);

  printf("\n");
  printf("-----------------------------------------------------------------------\n");
  printf("Free energy of reference system (Einstein crystal): %f eV/atom.\n", E_Ein_);
  printf("Free energy difference: %f eV/atom.\n", E_diff_);
  printf(
    "Pressure: %f eV/A^3 = %f GPa.\n",
    target_pressure_,
    target_pressure_ * PRESSURE_UNIT_CONVERSION);
  printf("Volume: %f A^3.\n", V_);
  printf("Helmholtz free energy of the system of interest: %f eV/atom.\n", E_Ein_ + E_diff_);
  printf(
    "Gibbs free energy of the system of interest: %f eV/atom.\n",
    E_Ein_ + E_diff_ + target_pressure_ * V_);
  printf("These values are stored in ti_spring.yaml.\n");
  printf("-----------------------------------------------------------------------\n");
}

void Ensemble_TI_Spring::close_output_file(const bool print_message)
{
  if (output_file_ != nullptr) {
    if (print_message) {
      printf("Closing ti_spring output file...\n");
    }
    fclose(output_file_);
    output_file_ = nullptr;
  }
}

void Ensemble_TI_Spring::add_spring_force(const Box& box, Atom& atom)
{
  int N = atom.number_of_atoms;
  gpu_add_spring_force<<<(N - 1) / 128 + 1, 128>>>(
    N,
    box,
    lambda_,
    gpu_espring_.data(),
    gpu_k_.data(),
    atom.position_per_atom.data(),
    atom.position_per_atom.data() + N,
    atom.position_per_atom.data() + 2 * N,
    position_0_.data(),
    position_0_.data() + N,
    position_0_.data() + 2 * N,
    atom.force_per_atom.data(),
    atom.force_per_atom.data() + N,
    atom.force_per_atom.data() + 2 * N);
  GPU_CHECK_KERNEL
}

double Ensemble_TI_Spring::get_espring_sum(const int number_of_atoms)
{
  double temp;
  gpu_get_espring_sum<<<1, 1024>>>(number_of_atoms, gpu_espring_.data());
  gpu_espring_.copy_to_host(&temp, 1);
  return temp;
}

void Ensemble_TI_Spring::initialize_before_first_step(
  const double,
  const int number_of_steps,
  const std::vector<Group>&,
  Box&,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  init(number_of_steps, atom, thermo);
}

bool Ensemble_TI_Spring::find_lambda(
  const int step,
  const Box& box,
  const std::vector<Group>& group,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  find_thermo(box, group, atom, thermo);
  int N = atom.number_of_atoms;
  bool need_output = false;

  if (step < t_equil_) {
    avg_pressure_ += pressure_ / t_equil_;
    if (auto_k_)
      gpu_add_msd<<<(N - 1) / 128 + 1, 128>>>(
        N,
        box,
        gpu_k_.data(),
        atom.position_per_atom.data(),
        atom.position_per_atom.data() + N,
        atom.position_per_atom.data() + 2 * N,
        position_0_.data(),
        position_0_.data() + N,
        position_0_.data() + 2 * N);
  }

  // calculate MSD and spring constants
  if ((step == t_equil_ - 1) && auto_k_) {
    gpu_k_.copy_to_host(cpu_k_.data());
    for (int i = 0; i < N; i++) {
      const auto& ele = atom.get_symbol(i);
      if (spring_map_.find(ele) == spring_map_.end())
        spring_map_[ele] = 0;
      spring_map_[ele] += cpu_k_[i];
    }
    printf("---------------------------------------\n");
    printf("Estimating spring constants from MSD...\n");
    for (auto& myPair : spring_map_) {
      const auto& ele = myPair.first;
      const double msd = myPair.second / (double(atom.number_of_type(ele)) * t_equil_);
      if (msd <= 0.0 || !std::isfinite(msd))
        PRINT_INPUT_ERROR("Automatic spring constants require a positive finite MSD.");
      myPair.second = 3 * K_B * temperature / msd;
      if (myPair.second <= 0.0 || !std::isfinite(myPair.second))
        PRINT_INPUT_ERROR("Automatic spring constants must be positive and finite.");
      printf("  %s --- %f eV/A^2\n", myPair.first.c_str(), myPair.second);
    }
    printf("---------------------------------------\n");
    for (int i = 0; i < N; i++) {
      const auto& ele = atom.get_symbol(i);
      cpu_k_[i] = spring_map_[ele];
    }
    gpu_k_.copy_from_host(cpu_k_.data());
  }

  const int t = step - t_equil_;
  const double r_switch = 1.0 / t_switch_;

  if ((t >= 0) && (t <= t_switch_)) {
    lambda_ = switch_func(t * r_switch);
    dlambda_ = dswitch_func(t * r_switch);
    need_output = true;
  } else if ((t >= t_equil_ + t_switch_) && (t <= (t_equil_ + 2 * t_switch_))) {
    lambda_ = switch_func(1.0 - (t - t_switch_ - t_equil_) * r_switch);
    dlambda_ = -dswitch_func(1.0 - (t - t_switch_ - t_equil_) * r_switch);
    need_output = true;
  }

  return need_output;
}

void Ensemble_TI_Spring::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atoms,
  GPU_Vector<double>& thermo,
  Force& force)
{
  const bool need_output = find_lambda(step, box, group, atoms, thermo);
  add_spring_force(box, atoms);
  if (need_output) {
    espring_ = get_espring_sum(atoms.number_of_atoms);
    fprintf(
      output_file_,
      "%e,%e,%e,%e\n",
      lambda_,
      dlambda_,
      pe_ / atoms.number_of_atoms,
      espring_ / atoms.number_of_atoms);
    E_diff_ += 0.5 * (pe_ - espring_) * std::abs(dlambda_) / atoms.number_of_atoms;
  }

  Ensemble_LAN::compute2(time_step, step, number_of_steps, group, box, atoms, thermo, force);
}

double Ensemble_TI_Spring::switch_func(double t)
{
  double t2 = t * t;
  double t5 = t2 * t2 * t;
  return ((70.0 * t2 * t2 - 315.0 * t2 * t + 540.0 * t2 - 420.0 * t + 126.0) * t5);
}

double Ensemble_TI_Spring::dswitch_func(double t)
{
  double t2 = t * t;
  double t4 = t2 * t2;
  return ((630 * t2 * t2 - 2520 * t2 * t + 3780 * t2 - 2520 * t + 630) * t4) / t_switch_;
}
