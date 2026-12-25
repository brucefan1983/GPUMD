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
Coordinate collective variables and biases for enhanced sampling.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "enhanced_sampling_engine.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <utility>

static __global__ void gpu_enhanced_sampling_sum_potential(
  const int number_of_atoms, const double* g_potential, double* g_sum)
{
  const int number_of_rounds = (number_of_atoms - 1) / 1024 + 1;
  __shared__ double s_sum[1024];
  s_sum[threadIdx.x] = 0.0;

  for (int round = 0; round < number_of_rounds; ++round) {
    const int atom_index = threadIdx.x + round * 1024;
    if (atom_index < number_of_atoms) {
      s_sum[threadIdx.x] += g_potential[atom_index];
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    g_sum[0] = s_sum[0];
  }
}

static __global__ void gpu_enhanced_sampling_sum_bias_energy(
  const int number_of_biases, const double* g_bias_energies, double* g_total_bias_energy)
{
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    double sum = 0.0;
    for (int bias_index = 0; bias_index < number_of_biases; ++bias_index) {
      sum += g_bias_energies[bias_index];
    }
    g_total_bias_energy[0] = sum;
  }
}

static __global__ void gpu_enhanced_sampling_add_bias_energy(
  const int local_size,
  const int number_of_atoms,
  const double* g_total_bias_energy,
  double* g_potential)
{
  const int atom_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom_index < local_size) {
    g_potential[atom_index] += g_total_bias_energy[0] / number_of_atoms;
  }
}

EnhancedSamplingEngine::EnhancedSamplingEngine() : number_of_atoms_(0), cpu_total_bias_energy_(0.0)
{
  for (int component = 0; component < 9; ++component) {
    cpu_total_bias_virial_[component] = 0.0;
  }
  cpu_potential_before_after_[0] = 0.0;
  cpu_potential_before_after_[1] = 0.0;
}

void EnhancedSamplingEngine::add_cv(std::unique_ptr<EnhancedSamplingCV> cv)
{
  if (!cv) {
    PRINT_INPUT_ERROR("Cannot add an empty collective variable.\n");
  }
  const std::string name = cv->get_name();
  if (has_cv(name)) {
    PRINT_INPUT_ERROR("Collective variable names must be unique.\n");
  }
  const int index = static_cast<int>(cvs_.size());
  cv_indices_[name] = index;
  cvs_.emplace_back(std::move(cv));
}

void EnhancedSamplingEngine::add_bias(std::unique_ptr<EnhancedSamplingBias> bias)
{
  if (!bias) {
    PRINT_INPUT_ERROR("Cannot add an empty bias.\n");
  }
  const std::string name = bias->get_name();
  if (has_bias(name)) {
    PRINT_INPUT_ERROR("Bias names must be unique.\n");
  }
  if (
    bias->get_argument_index() < 0 || bias->get_argument_index() >= static_cast<int>(cvs_.size())) {
    PRINT_INPUT_ERROR("A bias refers to an undefined collective variable.\n");
  }
  const int index = static_cast<int>(biases_.size());
  bias_indices_[name] = index;
  biases_.emplace_back(std::move(bias));
}

bool EnhancedSamplingEngine::has_cv(const std::string& name) const
{
  return cv_indices_.find(name) != cv_indices_.end();
}

bool EnhancedSamplingEngine::has_bias(const std::string& name) const
{
  return bias_indices_.find(name) != bias_indices_.end();
}

int EnhancedSamplingEngine::get_cv_index(const std::string& name) const
{
  std::map<std::string, int>::const_iterator iterator = cv_indices_.find(name);
  if (iterator == cv_indices_.end()) {
    PRINT_INPUT_ERROR("A bias refers to an undefined collective variable.\n");
  }
  return iterator->second;
}

int EnhancedSamplingEngine::get_number_of_cvs() const { return static_cast<int>(cvs_.size()); }

int EnhancedSamplingEngine::get_number_of_biases() const
{
  return static_cast<int>(biases_.size());
}

void EnhancedSamplingEngine::prepare(const int number_of_atoms, MultiGPU* multigpu)
{
  if (number_of_atoms <= 0) {
    PRINT_INPUT_ERROR("Enhanced sampling requires at least one atom.\n");
  }
  if (cvs_.empty()) {
    PRINT_INPUT_ERROR("Enhanced sampling requires at least one collective variable.\n");
  }
  if (biases_.empty()) {
    PRINT_INPUT_ERROR("Enhanced sampling requires at least one bias.\n");
  }

  number_of_atoms_ = number_of_atoms;
  multigpu_ = multigpu;
  ids_.clear();
  for (const auto& cv : cvs_) {
    cv->prepare(number_of_atoms_, multigpu_ ? &ids_ : nullptr);
  }
  if (multigpu_) {
    const auto atoms = make_atom_range(multigpu_);
    indices_.clear();
    indices_.resize(atoms.size());
    positions_.initialize(atoms, 3 * ids_.size());
    forces_.initialize(atoms, 3 * ids_.size());
    virials_.initialize(atoms, 9 * ids_.size());
    changes_.resize(12 * ids_.size());
    energies_.initialize(atoms, 3);
  }

  cv_values_.resize(cvs_.size());
  cv_derivatives_.resize(cvs_.size());
  bias_energies_.resize(biases_.size());
  bias_derivatives_.resize(biases_.size());
  total_bias_energy_.resize(1);
  total_bias_virial_.resize(9);
  potential_before_after_.resize(2);

  cpu_cv_values_.resize(cvs_.size());
  cpu_cv_derivatives_.resize(cvs_.size());
  cpu_bias_energies_.resize(biases_.size());
  cpu_bias_derivatives_.resize(biases_.size());
}

static __global__ void
collect_cv_positions(int n, int count, const int* index, const double* position, double* selected)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    for (int d = 0; d < 3; ++d)
      selected[d * count + i] = index[i] < 0 ? 0.0 : position[d * n + index[i]];
}

static __global__ void add_cv_bias(
  int n,
  int count,
  const int* index,
  const double* forces,
  const double* virials,
  double* force,
  double* virial)
{
  const int d = threadIdx.x;
  for (int i = 0; i < count; ++i) {
    const int j = index[i];
    if (j < 0)
      continue;
    if (d < 3)
      force[d * n + j] += forces[d * count + i];
    virial[d * n + j] += virials[d * count + i];
  }
}

void EnhancedSamplingEngine::collect_positions()
{
  multigpu_->synchronize();
  const auto atoms = make_atom_range(multigpu_);
  if (!indices_[0].size() || generation_ != multigpu_->atom_generation()) {
    std::vector<int> local(number_of_atoms_, -1), index(ids_.size());
    for (auto local_atoms : atoms) {
      const int p = local_atoms.index;
      const auto& ids = multigpu_->partition(p).cpu_global_id;
      for (size_t i = 0; i < ids.size(); ++i)
        local[ids[i]] = i;
      for (size_t i = 0; i < ids_.size(); ++i)
        index[i] = local[ids_[i]];
      indices_[p].assign(index);
      for (int id : ids)
        local[id] = -1;
    }
    generation_ = multigpu_->atom_generation();
  }
  for (auto local_atoms : atoms) {
    const int p = local_atoms.index;
    const auto& atom = local_atoms.atom;
    collect_cv_positions<<<(ids_.size() + 127) / 128, 128>>>(
      atom.number_of_atoms,
      ids_.size(),
      indices_[p].data(),
      atom.position_per_atom.data(),
      positions_[p].data());
    GPU_CHECK_KERNEL
  }
  positions_.merge();
  forces_[0].fill(0.0);
  virials_[0].fill(0.0);
}

void EnhancedSamplingEngine::distribute_bias(bool collect_output_energy)
{
  forces_[0].copy_to_host(changes_.data());
  virials_[0].copy_to_host(changes_.data() + forces_[0].size());
  total_bias_energy_.copy_to_host(&cpu_total_bias_energy_);
  for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
    gpu_detail::Device_Guard guard(multigpu_->device_id(p));
    auto& local = multigpu_->local_atom(p);
    const int n = local.number_of_atoms;
    if (!n) {
      energies_[p].fill(0.0);
      continue;
    }
    if (p) {
      forces_[p].copy_from_host(changes_.data());
      virials_[p].copy_from_host(changes_.data() + forces_[0].size());
    }
    add_cv_bias<<<1, 9>>>(
      n,
      ids_.size(),
      indices_[p].data(),
      forces_[p].data(),
      virials_[p].data(),
      local.force_per_atom.data(),
      local.virial_per_atom.data());
    GPU_CHECK_KERNEL
    energies_[p].copy_from_host(&cpu_total_bias_energy_, 1, 2);
    double* potential = local.potential_per_atom.data();
    double* energies = energies_[p].data();
    if (collect_output_energy) {
      gpu_enhanced_sampling_sum_potential<<<1, 1024>>>(n, potential, energies);
      GPU_CHECK_KERNEL
    }
    gpu_enhanced_sampling_add_bias_energy<<<(n - 1) / 128 + 1, 128>>>(
      n, number_of_atoms_, energies + 2, potential);
    GPU_CHECK_KERNEL
    if (collect_output_energy) {
      gpu_enhanced_sampling_sum_potential<<<1, 1024>>>(n, potential, energies + 1);
      GPU_CHECK_KERNEL
    }
  }
  if (collect_output_energy) {
    std::vector<double> total;
    energies_.sum(total);
    potential_before_after_.copy_from_host(total.data(), 2);
  }
}

void EnhancedSamplingEngine::calculate(const Box& box, Atom& atom, const bool collect_output_energy)
{
  if (multigpu_) {
    collect_positions();
  } else if (collect_output_energy) {
    gpu_enhanced_sampling_sum_potential<<<1, 1024>>>(
      number_of_atoms_, atom.potential_per_atom.data(), potential_before_after_.data());
    GPU_CHECK_KERNEL
  }

  cv_derivatives_.fill(0.0);
  total_bias_virial_.fill(0.0);

  for (size_t cv_index = 0; cv_index < cvs_.size(); ++cv_index) {
    cvs_[cv_index]->compute(
      box, multigpu_ ? positions_[0] : atom.position_per_atom, cv_values_.data() + cv_index);
  }

  // These kernels are launched in the default stream. Their order is what
  // makes plain += safe when biases share a CV or CVs share atoms.
  for (size_t bias_index = 0; bias_index < biases_.size(); ++bias_index) {
    biases_[bias_index]->evaluate(
      cv_values_.data(),
      cv_derivatives_.data(),
      bias_energies_.data() + bias_index,
      bias_derivatives_.data() + bias_index);
  }

  gpu_enhanced_sampling_sum_bias_energy<<<1, 1>>>(
    static_cast<int>(biases_.size()), bias_energies_.data(), total_bias_energy_.data());
  GPU_CHECK_KERNEL

  for (size_t cv_index = 0; cv_index < cvs_.size(); ++cv_index) {
    cvs_[cv_index]->add_force_virial(
      cv_derivatives_.data() + cv_index,
      multigpu_ ? forces_[0] : atom.force_per_atom,
      multigpu_ ? virials_[0] : atom.virial_per_atom,
      total_bias_virial_.data());
  }

  if (multigpu_) {
    distribute_bias(collect_output_energy);
    return;
  }
  const int block_size = 128;
  const int grid_size = (number_of_atoms_ - 1) / block_size + 1;
  gpu_enhanced_sampling_add_bias_energy<<<grid_size, block_size>>>(
    number_of_atoms_, number_of_atoms_, total_bias_energy_.data(), atom.potential_per_atom.data());
  GPU_CHECK_KERNEL

  if (collect_output_energy) {
    gpu_enhanced_sampling_sum_potential<<<1, 1024>>>(
      number_of_atoms_, atom.potential_per_atom.data(), potential_before_after_.data() + 1);
    GPU_CHECK_KERNEL
  }
}

void EnhancedSamplingEngine::check()
{
  for (const auto& cv : cvs_) {
    cv->check();
  }
}

void EnhancedSamplingEngine::write_header(FILE* fid) const
{
  fprintf(fid, "# enhanced_sampling\n");
  fprintf(fid, "# format_version 1\n");
  fprintf(fid, "# units distance=A energy=eV derivative=eV/A virial=eV\n");
  fprintf(fid, "# columns step");
  for (const auto& cv : cvs_) {
    fprintf(fid, " cv_%s", cv->get_name().c_str());
  }
  for (const auto& bias : biases_) {
    fprintf(fid, " bias_%s", bias->get_name().c_str());
  }
  for (const auto& bias : biases_) {
    fprintf(fid, " dbias_%s_d_%s", bias->get_name().c_str(), bias->get_argument_name().c_str());
  }
  for (const auto& cv : cvs_) {
    fprintf(fid, " derivative_%s", cv->get_name().c_str());
  }
  fprintf(fid, " bias_total potential_before potential_after");
  fprintf(fid, " virial_xx virial_xy virial_xz");
  fprintf(fid, " virial_yx virial_yy virial_yz");
  fprintf(fid, " virial_zx virial_zy virial_zz\n");
  fflush(fid);
}

void EnhancedSamplingEngine::write_output(FILE* fid, const int step)
{
  check();
  cv_values_.copy_to_host(cpu_cv_values_.data());
  cv_derivatives_.copy_to_host(cpu_cv_derivatives_.data());
  bias_energies_.copy_to_host(cpu_bias_energies_.data());
  bias_derivatives_.copy_to_host(cpu_bias_derivatives_.data());
  total_bias_energy_.copy_to_host(&cpu_total_bias_energy_);
  total_bias_virial_.copy_to_host(cpu_total_bias_virial_);
  potential_before_after_.copy_to_host(cpu_potential_before_after_);

  fprintf(fid, "%d", step);
  for (double value : cpu_cv_values_) {
    fprintf(fid, " %.17g", value);
  }
  for (double value : cpu_bias_energies_) {
    fprintf(fid, " %.17g", value);
  }
  for (double value : cpu_bias_derivatives_) {
    fprintf(fid, " %.17g", value);
  }
  for (double value : cpu_cv_derivatives_) {
    fprintf(fid, " %.17g", value);
  }
  fprintf(fid, " %.17g", cpu_total_bias_energy_);
  fprintf(fid, " %.17g %.17g", cpu_potential_before_after_[0], cpu_potential_before_after_[1]);

  const int row_major_order[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
  for (int component = 0; component < 9; ++component) {
    fprintf(fid, " %.17g", cpu_total_bias_virial_[row_major_order[component]]);
  }
  fprintf(fid, "\n");
  fflush(fid);
}
