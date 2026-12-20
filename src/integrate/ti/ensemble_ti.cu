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

#include "ensemble_ti.cuh"
#include "utilities/gpu_macro.cuh"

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

Ensemble_TI::Ensemble_TI(const std::vector<std::string>& tokens)
{
  const int num_params = tokens.size();
  temperature = 0.0;
  temperature_coupling = 100;
  int i = 2;
  while (i < num_params) {
    if (tokens[i] == "lambda") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for lambda keyword.");
      if (!is_valid_real(tokens[i + 1], &lambda_))
        PRINT_INPUT_ERROR("Wrong inputs for lambda keyword.");
      if (lambda_ < 0 || lambda_ > 1)
        PRINT_INPUT_ERROR("lambda value should be between 0 and 1.");
      i += 2;
    } else if (tokens[i] == "temp") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for temp keyword.");
      if (!is_valid_real(tokens[i + 1], &temperature))
        PRINT_INPUT_ERROR("Wrong inputs for temp keyword.");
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
    PRINT_INPUT_ERROR("ti requires a positive temperature.");
  printf("lambda is %f.\n", lambda_);
  printf(
    "Thermostat: target temperature is %f k, t_period is %f timesteps.\n",
    temperature,
    temperature_coupling);
  type = EnsembleType::NVT_LAN;
  c1_ = exp(-0.5 / temperature_coupling);
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
}

void Ensemble_TI::init(const Atom& atom, const GPU_Vector<double>& thermo)
{
  printf("Opening TI output file...\n");
  output_file_ = my_fopen("ti.csv", "w");
  fprintf(output_file_, "pe,espring\n");
  initialize_springs(atom, thermo, false);
}

void Ensemble_TI_Base::initialize_springs(
  const Atom& atom, const GPU_Vector<double>& thermo, bool automatic)
{
  const int N = atom.number_of_atoms;

  curand_states_.resize(N);
  int grid_size = (N - 1) / 128 + 1;
  initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), N, rand());
  GPU_CHECK_KERNEL

  thermo_cpu_.resize(thermo.size());
  gpu_k_.resize(N);
  cpu_k_.resize(N);
  if (automatic) {
    gpu_k_.fill(0.0);
  } else {
    set_spring_constants(atom);
  }
  gpu_espring_.resize(N);
  position_0_.resize(3 * N);
  position_0_.copy_from_device(atom.position_per_atom.data());
}

void Ensemble_TI_Base::set_spring_constants(const Atom& atom)
{
  for (int i = 0; i < atom.number_of_atoms; i++) {
    const auto it = spring_map_.find(atom.get_symbol(i));
    if (it == spring_map_.end())
      PRINT_INPUT_ERROR("You must specify the spring constants for all the elements.");
    cpu_k_[i] = it->second;
  }
  gpu_k_.copy_from_host(cpu_k_.data());
}

void Ensemble_TI::find_thermo(
  const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo)
{
  Ensemble::find_thermo(box.get_volume(), group, atom, thermo);
  thermo.copy_to_host(thermo_cpu_.data());
  pe_ = thermo_cpu_[1];
  espring_ = get_espring_sum(atom.number_of_atoms);
}

Ensemble_TI::~Ensemble_TI(void) { close_output_file(false); }

void Ensemble_TI::finalize_run(const Atom&, const Box&) { close_output_file(true); }

void Ensemble_TI::close_output_file(const bool print_message)
{
  if (output_file_ != nullptr) {
    if (print_message) {
      printf("Closing TI output file...\n");
    }
    fclose(output_file_);
    output_file_ = nullptr;
  }
}

void Ensemble_TI_Base::add_spring_force(const Box& box, Atom& atom)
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

double Ensemble_TI_Base::get_espring_sum(const int number_of_atoms)
{
  double temp;
  gpu_get_espring_sum<<<1, 1024>>>(number_of_atoms, gpu_espring_.data());
  GPU_CHECK_KERNEL
  gpu_espring_.copy_to_host(&temp, 1);
  return temp;
}

void Ensemble_TI::initialize_before_first_step(
  const double,
  const int,
  const std::vector<Group>&,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  init(atom, thermo);
  add_spring_force(box, atom);
}

void Ensemble_TI::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atoms,
  GPU_Vector<double>& thermo,
  Force& force)
{
  add_spring_force(box, atoms);
  find_thermo(box, group, atoms, thermo);
  fprintf(output_file_, "%e,%e\n", pe_ / atoms.number_of_atoms, espring_ / atoms.number_of_atoms);

  Ensemble_LAN::compute2(time_step, step, number_of_steps, group, box, atoms, thermo, force);
}
