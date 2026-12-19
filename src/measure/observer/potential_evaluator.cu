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
#include "multigpu/multigpu.cuh"
#include "potential_evaluator.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"

std::vector<std::unique_ptr<Potential>> load_observer_potentials(
  const std::vector<std::string>& tokens,
  const int first_model,
  const Atom& atom,
  const RunInput& run_input,
  Force& force)
{
#ifdef GPUMD_WPE_ENABLED
  PRINT_INPUT_ERROR((tokens[0] + " is not supported with WPE.").c_str());
#endif
  int num_gpus;
  CHECK(gpuGetDeviceCount(&num_gpus));
  if (!force.multigpu() && num_gpus != 1) {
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
    potentials.push_back(
      force.create_auxiliary_nep(model, filename, atom.number_of_atoms, run_input));
  }
  return potentials;
}

static __global__ void gpu_sum(const int N, const double* g_data, double* g_data_sum)
{
  int number_of_rounds = (N - 1) / 1024 + 1;
  __shared__ double s_data[1024];
  s_data[threadIdx.x] = 0.0;
  for (int round = 0; round < number_of_rounds; ++round) {
    int n = threadIdx.x + round * 1024;
    if (n < N) {
      s_data[threadIdx.x] += g_data[n + blockIdx.x * N];
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_data[threadIdx.x] += s_data[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    g_data_sum[blockIdx.x] = s_data[0];
  }
}

void Potential_Evaluator::resize(int number_of_atoms, MultiGPU* multigpu)
{
  multigpu_ = multigpu;
  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  virial_sums_.resize(count);
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    virial_sums_[p].resize(6);
  }
  thermo_.resize(8);
  if (!multigpu_) {
    const auto n = static_cast<size_t>(number_of_atoms);
    potential_per_atom_.resize(n);
    force_per_atom_.resize(3 * n);
    virial_per_atom_.resize(9 * n);
  }
}

void Potential_Evaluator::prepare_positions(const Force& force, const Box& box, const Atom& atom)
{
  if (!multigpu_)
    force.apply_pbc(box, atom.position_per_atom, position_per_atom_);
}

std::unique_ptr<Partition_Evaluation> Potential_Evaluator::compute(
  Force& force, Potential& potential, Box& box, const Atom& atom, const std::vector<Group>& group)
{
  if (multigpu_)
    return std::make_unique<Partition_Evaluation>(force, potential, box, force.get_temperature());
  compute_single_potential(
    potential,
    box,
    position_per_atom_,
    atom,
    group,
    potential_per_atom_,
    force_per_atom_,
    virial_per_atom_,
    force.get_temperature());
  return nullptr;
}

void Potential_Evaluator::find_thermo(
  Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group)
{
  if (multigpu_) {
    multigpu_->find_thermo(
      integrate.get_number_of_atoms_for_temperature(atom.number_of_atoms, group),
      box.get_volume(),
      thermo_);
    return;
  }
  integrate.find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    potential_per_atom_,
    atom.velocity_per_atom,
    virial_per_atom_,
    thermo_);
}

void Potential_Evaluator::copy_force(std::vector<double>& force)
{
  if (multigpu_)
    multigpu_->gather(&Atom::force_per_atom, force);
  else
    force_per_atom_.copy_to_host(force.data());
}

void Potential_Evaluator::sum_virial(double* total)
{
  std::fill(total, total + 6, 0.0);
  for (size_t p = 0; p < virial_sums_.size(); ++p) {
    auto* part = multigpu_ ? &multigpu_->partition(p) : nullptr;
    auto& virial = part ? part->atom.virial_per_atom : virial_per_atom_;
    if (!virial.size())
      continue;
    gpu_detail::Device_Guard guard(part ? part->device_id : 0, part != nullptr);
    gpu_sum<<<6, 1024>>>(virial.size() / 9, virial.data(), virial_sums_[p].data());
    GPU_CHECK_KERNEL
    double local[6];
    virial_sums_[p].copy_to_host(local);
    for (int d = 0; d < 6; ++d)
      total[d] += local[d];
  }
}
