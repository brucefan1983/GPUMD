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

/*--------------------------------------------------------------------------------------------------
Single-potential evaluation for active learning and observer output.

Major contributors:
  Zheyong Fan: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "force/single_potential.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "potential_evaluator.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"

std::vector<std::unique_ptr<Potential>> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input)
{
#ifdef GPUMD_WPE_ENABLED
  PRINT_INPUT_ERROR((tokens[0] + " is not supported with WPE.").c_str());
#endif
  int num_gpus;
  CHECK(gpuGetDeviceCount(&num_gpus));
  if (num_gpus != 1) {
    PRINT_INPUT_ERROR((tokens[0] + " requires a single GPU.").c_str());
  }
  const auto primary = read_nep_model_if_present(get_first_potential_filename(run_input), atom);
  if (primary.empty() || primary == "nep_spin") {
    PRINT_INPUT_ERROR(
      (tokens[0] + " requires a NEP energy model as the primary potential.").c_str());
  }

  std::vector<std::unique_ptr<Potential>> potentials;
  for (size_t i = first_model; i < tokens.size(); ++i) {
    const auto filename = prepare_auxiliary_nep_file(tokens[i], atom.type_symbols);
    const auto model = read_nep_model_if_present(filename, atom);
    if (model.empty() || model == "nep_spin") {
      PRINT_INPUT_ERROR((tokens[0] + " requires a NEP energy model: " + tokens[i]).c_str());
    }
    potentials.push_back(create_single_gpu_nep(model, filename, atom.number_of_atoms, run_input));
  }
  return potentials;
}

void Potential_Evaluator::resize(const int number_of_atoms)
{
  const auto N = static_cast<size_t>(number_of_atoms);
  if (potential_per_atom_.size() == N) {
    return;
  }
  potential_per_atom_.resize(N);
  force_per_atom_.resize(3 * N);
  virial_per_atom_.resize(9 * N);
  total_virial_.resize(6);
  thermo_.resize(8);
}

const GPU_Vector<double>&
Potential_Evaluator::prepare_positions(const Force& force, const Box& box, const Atom& atom)
{
  return force.apply_pbc(box, atom.position_per_atom, position_per_atom_);
}

void Potential_Evaluator::compute(
  Potential& potential,
  Box& box,
  const GPU_Vector<double>& positions,
  const Atom& atom,
  const std::vector<Group>& group,
  const float temperature)
{
  compute_single_potential(
    potential,
    box,
    positions,
    atom,
    group,
    potential_per_atom_,
    force_per_atom_,
    virial_per_atom_,
    temperature);
}

void Potential_Evaluator::find_thermo(
  Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group)
{
  integrate.find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    potential_per_atom_,
    atom.velocity_per_atom,
    virial_per_atom_,
    thermo_);
}

static __global__ void sum_virial_components(size_t n, const double* virial, double* sum)
{
  const int tid = threadIdx.x;
  const size_t offset = blockIdx.x * n;
  double value = 0.0;
  for (size_t i = tid; i < n; i += blockDim.x)
    value += virial[offset + i];

  __shared__ double partial[1024];
  partial[tid] = value;
  __syncthreads();
  for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
    if (tid < k)
      partial[tid] += partial[tid + k];
    __syncthreads();
  }
  if (tid == 0)
    sum[blockIdx.x] = partial[0];
}

void Potential_Evaluator::sum_virial(double* total)
{
  sum_virial_components<<<6, 1024>>>(
    potential_per_atom_.size(), virial_per_atom_.data(), total_virial_.data());
  GPU_CHECK_KERNEL
  total_virial_.copy_to_host(total);
}
