/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Nonequilibrium thermodynamic integration between two NEP potentials.

Major contributors:
  Tobias Hainer: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_ti_nep.cuh"
#include "force/force.cuh"
#include "force/single_potential.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"

namespace
{
static __global__ void gpu_add_nep2_force(
  int number_of_atoms,
  double lambda,
  double* fx,
  double* fy,
  double* fz,
  const double* fx_nep2,
  const double* fy_nep2,
  const double* fz_nep2)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_atoms) {
    fx[i] = (1 - lambda) * fx[i] + lambda * fx_nep2[i];
    fy[i] = (1 - lambda) * fy[i] + lambda * fy_nep2[i];
    fz[i] = (1 - lambda) * fz[i] + lambda * fz_nep2[i];
  }
}

static __global__ void gpu_get_pe_sum(const int N, double* pe)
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
      s_data[tid] += pe[n];
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset)
      s_data[tid] += s_data[tid + offset];
    __syncthreads();
  }
  if (tid == 0)
    pe[0] = s_data[0];
}

} // namespace

Ensemble_TI_Nep::Ensemble_TI_Nep(
  const std::vector<std::string>& tokens, const Atom& atom, const RunInput& run_input, Force& force)
{
  const int num_params = tokens.size();
  std::string filename;
  bool has_temperature = false;
  temperature_coupling = 100;
  for (int i = 2; i < num_params; i += 2) {
    if (tokens[i] == "nep2") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for nep2 keyword.");
      if (!filename.empty())
        PRINT_INPUT_ERROR("nep2 can only be specified once.");
      filename = tokens[i + 1];
    } else if (tokens[i] == "tswitch") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tswitch keyword.");
      auto_switch_ = false;
      if (!is_valid_int(tokens[i + 1], &t_switch_))
        PRINT_INPUT_ERROR("Wrong inputs for t_switch keyword.");
      if (t_switch_ < 1)
        PRINT_INPUT_ERROR("tswitch must be at least 1.");
    } else if (tokens[i] == "tequil") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tequil keyword.");
      auto_switch_ = false;
      if (!is_valid_int(tokens[i + 1], &t_equil_))
        PRINT_INPUT_ERROR("Wrong inputs for t_equil keyword.");
      if (t_equil_ < 0)
        PRINT_INPUT_ERROR("tequil must be non-negative.");
    } else if (tokens[i] == "temp") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for temp keyword.");
      if (!is_valid_real(tokens[i + 1], &temperature))
        PRINT_INPUT_ERROR("Wrong inputs for temp keyword.");
      has_temperature = true;
    } else if (tokens[i] == "tperiod") {
      if (i + 1 >= num_params)
        PRINT_INPUT_ERROR("Missing value for tperiod keyword.");
      if (!is_valid_real(tokens[i + 1], &temperature_coupling))
        PRINT_INPUT_ERROR("Wrong inputs for t_period keyword.");
    } else {
      PRINT_INPUT_ERROR("Unknown keyword.");
    }
  }
  if (filename.empty()) {
    PRINT_INPUT_ERROR("ensemble ti_nep requires nep2.");
  }
  if (!has_temperature) {
    PRINT_INPUT_ERROR("ensemble ti_nep requires temp.");
  }
  if (temperature < 0.0) {
    PRINT_INPUT_ERROR("temp must be non-negative.");
  }
  if (temperature_coupling <= 0.0) {
    PRINT_INPUT_ERROR("tperiod must be positive.");
  }
  if (!auto_switch_ && (t_switch_ < 0 || t_equil_ < 0)) {
    PRINT_INPUT_ERROR("Specify both tswitch and tequil, or omit both.");
  }
#ifdef GPUMD_WPE_ENABLED
  PRINT_INPUT_ERROR("ensemble ti_nep is not supported with WPE.");
#endif
  if (!force.multigpu()) {
    int num_gpus;
    CHECK(gpuGetDeviceCount(&num_gpus));
    if (num_gpus != 1) {
      PRINT_INPUT_ERROR("ensemble ti_nep requires a single GPU.");
    }
  }
  const auto primary = read_nep_model_if_present(get_first_potential_filename(run_input), atom);
  if (primary.empty() || primary == "nep_spin") {
    PRINT_INPUT_ERROR("ensemble ti_nep requires a NEP as the primary potential.");
  }
  filename = prepare_auxiliary_nep_file(filename, atom.type_symbols);
  const auto model = read_nep_model_if_present(filename, atom);
  if (model.empty() || model == "nep_spin") {
    PRINT_INPUT_ERROR("nep2 requires a NEP energy model.");
  }
  if (model == "nep_temperature") {
    PRINT_INPUT_ERROR("ensemble ti_nep does not support a temperature-dependent second NEP.");
  }
  nep2_ = force.create_auxiliary_nep(model, filename, atom.number_of_atoms, run_input);

  printf(
    "Thermostat: target temperature is %f k, t_period is %f timesteps.\n",
    temperature,
    temperature_coupling);
  type = EnsembleType::NVT_LAN;
  c1_ = exp(-0.5 / temperature_coupling);
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
}

void Ensemble_TI_Nep::init(
  const int number_of_steps, const Atom& atom, const GPU_Vector<double>& thermo)
{
  if (auto_switch_) {
    t_switch_ = (int)(number_of_steps * 0.4);
    t_equil_ = (int)(number_of_steps * 0.1);
  }
  if (t_switch_ < 1) {
    PRINT_INPUT_ERROR("tswitch must be at least 1; increase the run length in automatic mode.");
  }
  if (t_equil_ > number_of_steps / 2 || t_switch_ > number_of_steps / 2 - t_equil_) {
    PRINT_INPUT_ERROR("run must be at least 2 * (tequil + tswitch) steps for TI.");
  }
  if (!auto_switch_)
    printf("The number of steps should be set to %d!\n", 2 * (t_equil_ + t_switch_));
  printf(
    "Nonequilibrium thermodynamic integration: t_switch is %d timestep, t_equil is %d timesteps.\n",
    t_switch_,
    t_equil_);
  output_file_ = my_fopen("ti_nep.csv", "w");
  fprintf(output_file_, "lambda,dlambda,pe,pe_nep2\n");
  int N = atom.number_of_atoms;

  thermo_cpu_.resize(thermo.size());
  if (multigpu_) {
    local_states_.initialize(*multigpu_, rand());
    return;
  }
  curand_states_.resize(N);
  int grid_size = (N - 1) / 128 + 1;
  initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), N, rand());
  GPU_CHECK_KERNEL

  potential_nep2_.resize(N);
  force_nep2_.resize(3 * N);
  virial_nep2_.resize(9 * N);
}

void Ensemble_TI_Nep::find_thermo(
  const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo)
{
  Ensemble::find_thermo(box.get_volume(), group, atom, thermo);
  thermo.copy_to_host(thermo_cpu_.data());
  pe_ = thermo_cpu_[1];
}

static double get_pe_nep2(int n, GPU_Vector<double>& potential, gpuStream_t stream)
{
  double value;
  gpu_get_pe_sum<<<1, 1024, 0, stream>>>(n, potential.data());
  GPU_CHECK_KERNEL
  if (stream)
    CHECK(gpuStreamSynchronize(stream));
  potential.copy_to_host(&value, 1);
  return value;
}

Ensemble_TI_Nep::~Ensemble_TI_Nep(void) { close_output_file(false); }

void Ensemble_TI_Nep::finalize_run(const Atom&, const Box&)
{
  FILE* yaml_file = my_fopen("ti_nep.yaml", "w");
  fprintf(yaml_file, "F_diff: %.16e\n", F_diff_);
  fprintf(yaml_file, "T: %f\n", temperature);

  close_output_file(true);
  fclose(yaml_file);

  printf("\n");
  printf("-----------------------------------------------------------------------\n");
  printf("Helmholtz free energy difference (NEP1 - NEP2): %.16e eV/atom.\n", F_diff_);
  printf("This value is stored in ti_nep.yaml.\n");
  printf("-----------------------------------------------------------------------\n");
}

void Ensemble_TI_Nep::close_output_file(const bool print_message)
{
  if (output_file_ != nullptr) {
    if (print_message) {
      printf("Closing ti_nep output file...\n");
    }
    fclose(output_file_);
    output_file_ = nullptr;
  }
}

static void add_nep2_force(int n, double weight, double* f, const double* f2, gpuStream_t stream)
{
  gpu_add_nep2_force<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
    n, weight, f, f + n, f + 2 * n, f2, f2 + n, f2 + 2 * n);
  GPU_CHECK_KERNEL
}

void Ensemble_TI_Nep::initialize_before_first_step(
  const double,
  const int number_of_steps,
  const std::vector<Group>&,
  Box&,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  init(number_of_steps, atom, thermo);
}

void Ensemble_TI_Nep::find_lambda(const int step, const int number_of_atoms)
{
  bool need_output = false;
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

  if (need_output) {
    fprintf(
      output_file_,
      "%.16e,%.16e,%.16e,%.16e\n",
      lambda_,
      dlambda_,
      pe_ / number_of_atoms,
      pe_nep2_ / number_of_atoms);
    F_diff_ += 0.5 * (pe_ - pe_nep2_) * fabs(dlambda_) / number_of_atoms;
  }
}

void Ensemble_TI_Nep::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atoms,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if (multigpu_) {
    find_thermo(box, group, atoms, thermo);
    Partition_Evaluation eval(force, *nep2_, box, 0.0f);
    pe_nep2_ = 0.0;
    for (int p = 0; p < partition_count(); ++p) {
      Local local(multigpu_, p, atoms);
      const int n = local.atom.number_of_atoms;
      if (n)
        pe_nep2_ += get_pe_nep2(n, local.atom.potential_per_atom, local.stream);
    }
    find_lambda(step, atoms.number_of_atoms);
    for (int p = 0; p < partition_count(); ++p) {
      Local local(multigpu_, p, atoms);
      const int n = local.atom.number_of_atoms;
      if (n)
        add_nep2_force(
          n,
          lambda_,
          eval.original(p).force_per_atom.data(),
          local.atom.force_per_atom.data(),
          local.stream);
    }
    multigpu_->synchronize();
  } else {
    compute_single_potential(
      *nep2_,
      box,
      atoms.position_per_atom,
      atoms,
      group,
      potential_nep2_,
      force_nep2_,
      virial_nep2_,
      0.0f);
    find_thermo(box, group, atoms, thermo);
    pe_nep2_ = get_pe_nep2(atoms.number_of_atoms, potential_nep2_, nullptr);
    find_lambda(step, atoms.number_of_atoms);
    add_nep2_force(
      atoms.number_of_atoms, lambda_, atoms.force_per_atom.data(), force_nep2_.data(), nullptr);
  }

  Ensemble_LAN::compute2(time_step, step, number_of_steps, group, box, atoms, thermo, force);
}

double Ensemble_TI_Nep::switch_func(double t)
{
  double t2 = t * t;
  double t5 = t2 * t2 * t;
  return ((70.0 * t2 * t2 - 315.0 * t2 * t + 540.0 * t2 - 420.0 * t + 126.0) * t5);
}

double Ensemble_TI_Nep::dswitch_func(double t)
{
  double t2 = t * t;
  double t4 = t2 * t2;
  return ((630 * t2 * t2 - 2520 * t2 * t + 3780 * t2 - 2520 * t + 630) * t4) / t_switch_;
}
