/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version. GPUMD is distributed in the hope that it will be useful, but
   WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
   PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details. You should have
   received a copy of the GNU Lesser General Public License along with GPUMD.  If not, see
   <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
The driver class calculating force and related quantities.

Major contributors:
  Zheyong Fan: Initial implementation.
  Eric Lindgren: Multiple-potential evaluation and averaging.
  Paul Erhart: Corrected potential dispatch for observer calculations.
------------------------------------------------------------------------------*/

#include "force.cuh"
#include "force/eam/adp.cuh"
#include "force/eam/eam.cuh"
#include "force/eam/eam_alloy.cuh"
#include "force/fcp/fcp.cuh"
#include "model/atom.cuh"
#ifdef GPUMD_WPE_ENABLED
#include "wpe_adapter.cuh"
#endif
#include "force/ilp/ilp_nep.cuh"
#include "force/ilp/ilp_tersoff.cuh"
#include "force/ilp/ilp_tmd_sw.cuh"
#include "force/lj/lj.cuh"
#include "force/meam/meam.cuh"
#include "force/molecular/input.cuh"
#include "force/molecular/molecular.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_charge/partition.cuh"
#include "force/reaxff/reaxff.cuh"
#include "force/sw/sw.cuh"
#include "force/tersoff/tersoff1988.cuh"
#include "force/tersoff/tersoff1989.cuh"
#include "multigpu/multigpu.cuh"
#include "nep_spin/runtime.cuh"
#include "potential.cuh"
#include "single_potential.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <cmath>
#include <vector>

Force::Force() = default;

Force::~Force() = default;

static std::unique_ptr<Potential> create_non_nep_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  FILE* file,
  char* name,
  int num_types,
  const Box& box,
  Atom& atom,
  const RunInput& run_input,
  MultiGPU* devices)
{
  const int n = devices ? 1 : atom.number_of_atoms;
  using Model = Potential_Model;
  switch (model.type) {
    case Model::Tersoff1989:
      return std::make_unique<Tersoff1989>(file, num_types, n);
    case Model::Tersoff1988:
      return std::make_unique<Tersoff1988>(file, num_types, n);
    case Model::SW:
      return std::make_unique<SW>(file, num_types, n);
    case Model::LJ:
      return std::make_unique<LJ>(file, num_types);
    case Model::Eam:
      return std::make_unique<EAM>(file, name, num_types, n);
    case Model::Alloy:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("EAM/alloy expects only the potential filename.");
      return std::make_unique<EAMAlloy>(tokens[1].c_str(), n);
    case Model::Adp:
      return std::make_unique<ADP>(tokens[1].c_str(), n);
    case Model::Meam:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("MEAM expects only the potential descriptor filename.");
      return std::make_unique<MEAM>(tokens[1].c_str(), num_types);
    case Model::Fcp:
      return std::make_unique<FCP>(file, num_types, atom.number_of_atoms, box);
    case Model::Molecular:
      if (tokens.size() != 3)
        PRINT_INPUT_ERROR(
          "The molecular potential requires a force-field file and a topology file.");
      return std::make_unique<Molecular>(
        read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom), atom, devices != nullptr);
    case Model::Reaxff:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("ReaxFF requires exactly one potential file.\n");
      return std::make_unique<ReaxFF>(file, num_types, atom, tokens[1], run_input);
    case Model::IlpNep:
    case Model::IlpTersoff:
    case Model::IlpSw: {
      if (tokens.size() != 3) {
        if (model.type == Model::IlpNep)
          PRINT_INPUT_ERROR("potential should contain an ILP potential file and a NEP map file.\n");
        if (model.type == Model::IlpTersoff)
          PRINT_INPUT_ERROR(
            "potential should contain ILP potential file and Tersoff potential file.\n");
        PRINT_INPUT_ERROR("potential should contain ILP potential file and SW potential file.\n");
      }
      FILE* secondary = my_fopen(tokens[2].c_str(), "r");
      std::unique_ptr<Potential> potential;
      if (model.type == Model::IlpNep)
        potential = std::make_unique<ILP_NEP>(file, secondary, num_types, n);
      else if (model.type == Model::IlpTersoff)
        potential = std::make_unique<ILP_TERSOFF>(file, secondary, num_types, n);
      else
        potential = std::make_unique<ILP_TMD_SW>(file, secondary, num_types, n);
      fclose(secondary);
      return potential;
    }
    default:
      PRINT_INPUT_ERROR("illegal potential model.\n");
  }
}

static void check_nep_parameters(const std::vector<std::string>& tokens)
{
  if (tokens.size() != 2)
    PRINT_INPUT_ERROR(
      "NEP potentials expect only the potential filename. Remove the partition direction.");
}

std::unique_ptr<Potential> create_single_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& run_input,
  MultiGPU* devices)
{
  if (model.is_nep) {
    check_nep_parameters(tokens);
    if (devices && model.type == Potential_Model::Charge)
      return std::make_unique<Charge_Partitions<NEP_Charge_Model>>(tokens[1].c_str(), run_input);
    if (devices && model.type == Potential_Model::Vdw)
      return std::make_unique<Charge_Partitions<NEP_Charge_VDW_Model>>(
        tokens[1].c_str(), run_input);
    return create_nep(model, tokens[1], devices ? 1 : atom.number_of_atoms, run_input);
  }
  if (run_input.contains("dftd3"))
    PRINT_INPUT_ERROR("The dftd3 command requires a supported NEP potential.");
  if (model.create)
    return model.create(tokens, devices ? 1 : atom.number_of_atoms);
  FILE* file = my_fopen(tokens[1].c_str(), "r");
  char name[100];
  int num_types;
  const int count = fscanf(file, "%99s%d", name, &num_types);
  PRINT_SCANF_ERROR(count, 2, "Reading error for potential header.");
  auto potential =
    create_non_nep_potential(model, tokens, file, name, num_types, box, atom, run_input, devices);
  fclose(file);
  return potential;
}

void Force::parse_potential(
  std::vector<std::string> tokens,
  const Box& box,
  Atom& atom,
  const RunInput& run_input,
  MultiGPU& devices)
{
  multigpu_ = devices.distributed() ? &devices : nullptr;
#ifdef GPUMD_WPE_ENABLED
  if (multigpu_)
    PRINT_INPUT_ERROR("MultiGPU does not support WPE.");
  const int number_of_atoms = atom.number_of_atoms;
  if (tokens.size() != 2u) {
    PRINT_INPUT_ERROR("Wisevolve Potential Engine integration supports exactly one potential file "
                      "and no additional potential parameters.\n");
  }
  if (!potentials_.empty()) {
    PRINT_INPUT_ERROR("Wisevolve Potential Engine integration supports exactly one potential. Use "
                      "standard GPUMD for multiple potentials.\n");
  }
  (void)box;
  (void)run_input;
  std::unique_ptr<Potential> wpe_potential(new WpePotential(tokens[1].c_str(), number_of_atoms));
  potentials_.push_back(std::move(wpe_potential));
  return;
#else
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("potential should have 1 or 2 parameters.\n");
  }

  if (potential_mode_ != PotentialMode::Unspecified) {
    PRINT_INPUT_ERROR("All potential commands must precede potential_mode.");
  }
  if (multigpu_ && multigpu_->initialized())
    PRINT_INPUT_ERROR("All potentials must be specified before multi-GPU initialization.");
  const auto model = read_potential_model(tokens[1], atom);
  if (tokens.size() == 3 && !model.second_file && model.layout != Potential_Model::Single) {
    devices.set_direction(tokens[2]);
    tokens.resize(2);
  }
  std::unique_ptr<Potential> potential;
  if (model.type == Potential_Model::Spin) {
    check_nep_parameters(tokens);
    if (!potentials_.empty())
      PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
    spin_runtime_.reset(new Spin_Runtime(run_input));
    potential = spin_runtime_->create_potential(tokens[1], atom.number_of_atoms, multigpu_);
  } else {
    if (multigpu_ && !model.supports_partitions())
      PRINT_INPUT_ERROR(("MultiGPU does not support potential " + model.name + ".").c_str());
    if (multigpu_)
      domain_potentials_.emplace_back();
    if (
      multigpu_ &&
      (model.type == Potential_Model::Nep || model.type == Potential_Model::Temperature)) {
      check_nep_parameters(tokens);
      const auto file = NEP_Model::read(tokens[1].c_str());
      NEP_Model* parameters = nullptr;
      for (int p = 0; p < devices.number_of_partitions(); ++p) {
        const int device = devices.device_id(p);
        gpu_detail::Device_Guard guard(device);
        if (!p || device != devices.device_id(0)) {
          nep_models_.push_back(std::make_unique<NEP_Model>(file, p == 0));
          parameters = nep_models_.back().get();
        }
        auto& part = devices.partition(p);
        if (!part.neighbor_error.size()) {
          part.neighbor_error.resize(1, {});
          part.host_neighbor_error.resize(1);
          part.host_neighbor_error.fill({});
        }
        auto local = std::make_unique<NEP>(*parameters, 1);
        if (!p)
          potential = std::move(local);
        else
          domain_potentials_.back().push_back(std::move(local));
        CHECK(gpuStreamSynchronize(nullptr));
      }
    } else if (
      model.type == Potential_Model::Molecular && molecular_input_ && tokens.size() == 3 &&
      !run_input.contains("dftd3")) {
      potential =
        std::make_unique<Molecular>(std::move(*molecular_input_), atom, multigpu_ != nullptr);
      molecular_input_.reset();
    } else {
      potential = create_single_potential(model, tokens, box, atom, run_input, multigpu_);
    }
    if (!potential)
      PRINT_INPUT_ERROR("Potential creation failed.");
    if (multigpu_ && model.uses_local_domains()) {
      const double cutoff = potential->domain_cutoff();
      const double radius = potential->partition_cutoff();
      if (!(cutoff > 0.0 && radius >= cutoff && std::isfinite(radius)))
        PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
      for (int p = 1; p < multigpu_->number_of_partitions(); ++p) {
        gpu_detail::Device_Guard guard(multigpu_->device_id(p));
        auto local = create_single_potential(model, tokens, box, atom, run_input, multigpu_);
        if (!local || local->domain_cutoff() != cutoff || local->partition_cutoff() != radius)
          PRINT_INPUT_ERROR("Potential cutoffs differ between partitions.");
        domain_potentials_.back().push_back(std::move(local));
      }
    }
  }
  is_fcp_ = model.type == Potential_Model::Fcp;
  layout_ = model.layout;
  is_short_range_nep_ = (potentials_.empty() || is_short_range_nep_) &&
                        model.type == Potential_Model::Nep && !run_input.contains("dftd3");
  potentials_.push_back(std::move(potential));
  if (spin_runtime_ && potentials_.size() != 1) {
    PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
  }
  if (spin_runtime_) {
    spin_runtime_->initialize(atom);
  }
  has_non_nep_ = has_non_nep_ || !model.is_nep;
  if (potentials_.size() > 1 && has_non_nep_) {
    PRINT_INPUT_ERROR("Multiple potentials may only be used with NEP potentials.\n");
  }
#endif
}

#ifdef GPUMD_WPE_ENABLED
void Force::wpe_process_command(
  const std::vector<std::string>& tokens, const int current_number_of_atoms)
{
  WpeStageInfo stage{};
  if (wpe_stage_state_.process_command(tokens, current_number_of_atoms, stage))
    gpumd_wpe_activate_stage(potentials_, stage);
}
#endif

void Force::parse_potential_mode(const std::vector<std::string>& tokens)
{
  if (tokens.size() != 2 || (tokens[1] != "sum" && tokens[1] != "average")) {
    PRINT_INPUT_ERROR("potential_mode expects sum or average.");
  }
  if (potential_mode_ != PotentialMode::Unspecified) {
    PRINT_INPUT_ERROR("potential_mode can only appear once.");
  }
  if (potentials_.size() < 2) {
    PRINT_INPUT_ERROR("potential_mode requires at least two potential commands.");
  }
  if (tokens[1] == "sum" && !is_short_range_nep_) {
    PRINT_INPUT_ERROR("potential_mode sum requires short-range energy NEP models without dftd3.");
  }
  potential_mode_ = tokens[1] == "sum" ? PotentialMode::Sum : PotentialMode::Average;
}

void Force::check_potential_mode() const
{
  if (potentials_.size() > 1 && potential_mode_ == PotentialMode::Unspecified) {
    PRINT_INPUT_ERROR("Multiple potentials require potential_mode sum or average.");
  }
}

static __global__ void
gpu_apply_pbc(int N, Box box, const double* position, double* wrapped_position, int* image)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N)
    wrap_position(box, n, N, position, wrapped_position, position == wrapped_position, image);
}

static __global__ void gpu_average_properties(
  int N, double* g_potential, double* g_force, double* g_virial, double denominator)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_potential[n1] /= denominator;
    g_force[n1 + 0 * N] /= denominator;
    g_force[n1 + 1 * N] /= denominator;
    g_force[n1 + 2 * N] /= denominator;
    g_virial[n1 + 0 * N] /= denominator;
    g_virial[n1 + 1 * N] /= denominator;
    g_virial[n1 + 2 * N] /= denominator;
    g_virial[n1 + 3 * N] /= denominator;
    g_virial[n1 + 4 * N] /= denominator;
    g_virial[n1 + 5 * N] /= denominator;
    g_virial[n1 + 6 * N] /= denominator;
    g_virial[n1 + 7 * N] /= denominator;
    g_virial[n1 + 8 * N] /= denominator;
  }
}

void Force::average_properties(
  int n,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  gpuStream_t stream)
{
  gpu_average_properties<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
    n, potential.data(), force.data(), virial.data(), static_cast<double>(potentials_.size()));
  GPU_CHECK_KERNEL
}

void Force::set_temperature_range(
  const double temperature1, const double temperature2, const int number_of_steps)
{
  temperature_ = temperature1;
  delta_T_ = (temperature2 - temperature1) / number_of_steps;
}

void Force::advance_temperature() { temperature_ += delta_T_; }

int Force::get_number_of_potentials() const { return potentials_.size(); }

Potential& Force::get_potential(const int index)
{
  if (index < 0 || static_cast<size_t>(index) >= potentials_.size()) {
    PRINT_INPUT_ERROR("Potential index is out of range.");
  }
  return *potentials_[index];
}

void Force::prepare_compute(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  int* position_image)
{
  if (potentials_.empty()) {
    PRINT_INPUT_ERROR("A potential must be initialized before force evaluation.");
  }
  apply_pbc(box, position_per_atom, position_per_atom, position_image);
  clear_force_properties(number_of_atoms, potential_per_atom, force_per_atom, virial_per_atom);
}

const GPU_Vector<double>& Force::apply_pbc(
  const Box& box,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& wrapped_position,
  int* position_image,
  gpuStream_t stream) const
{
  if (is_fcp_) {
    return position;
  }

  if (wrapped_position.size() != position.size()) {
    wrapped_position.resize(position.size());
  }
  const int number_of_atoms = position.size() / 3;
  gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128, 0, stream>>>(
    number_of_atoms, box, position.data(), wrapped_position.data(), position_image);
  GPU_CHECK_KERNEL
  return wrapped_position;
}

void Force::request_neighbors(double cutoff)
{
  request_ = {cutoff, {}};
  fallback_.reset();
}

void Force::complete_neighbors(Box& box, int n, const GPU_Vector<double>& position)
{
  if (request_.list.NN)
    return;
  if (!fallback_) {
    fallback_ = std::make_unique<NeighborManager>();
    fallback_->initialize_auto(request_.cutoff, n);
  }
  fallback_->update(n, box, position);
  request_.list = candidate_list(*fallback_, n);
}

Neighbor_View Force::neighbors(int p, const Atom& atom) const
{
  if (!multigpu_)
    return {request_.list, atom.position_per_atom};
  auto& part = multigpu_->partition(p);
  return {candidate_list(part.neighbor_manager, part.atom.number_of_atoms), part.local_position};
}

void Force::compute_potentials(Force_Input input)
{
  request_.list = {};
  request_.coverage = 0;
  input.request = &request_;
  for (auto& potential : potentials_) {
    potential->compute(input);
  }
  if (request_.cutoff > 0)
    complete_neighbors(input.box, input.number_of_atoms, input.position);
  if (potential_mode_ == PotentialMode::Average) {
    average_properties(input.number_of_atoms, input.potential, input.force, input.virial, nullptr);
  }
}

void Force::compute(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  int* position_image)
{
  check_force_array_sizes(
    number_of_atoms, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  prepare_compute(
    number_of_atoms,
    box,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    position_image);
  compute_potentials(
    {number_of_atoms,
     box,
     type,
     position_per_atom,
     potential_per_atom,
     force_per_atom,
     virial_per_atom,
     group,
     static_cast<float>(temperature_)});
}

void Force::compute(Box& box, Atom& atom, const std::vector<Group>& group)
{
  if (multigpu_) {
    multigpu_->synchronize();
    compute_on_partition_streams(box);
    return;
  }
  const int number_of_atoms = atom.number_of_atoms;
  if (
    atom.position_image.size() != 0 &&
    atom.position_image.size() != 3 * static_cast<size_t>(number_of_atoms)) {
    PRINT_INPUT_ERROR("Position image array must have three components per atom.");
  }
  int* position_image = atom.position_image.size() > 0 ? atom.position_image.data() : nullptr;
  if (!spin_runtime_) {
    compute(
      number_of_atoms,
      box,
      atom.position_per_atom,
      atom.type,
      group,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      position_image);
    return;
  }

  if (potentials_.size() != 1) {
    PRINT_INPUT_ERROR("Spin-aware force dispatch requires one NEP_Spin potential.");
  }
  check_force_array_sizes(
    number_of_atoms,
    atom.type,
    atom.position_per_atom,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom);
  if (
    atom.spin_per_atom.size() != static_cast<std::size_t>(number_of_atoms) * 3 ||
    atom.mforce_per_atom.size() != static_cast<std::size_t>(number_of_atoms) * 3) {
    PRINT_INPUT_ERROR("NEP_Spin requires three spin and mforce components per atom.");
  }
  prepare_compute(
    number_of_atoms,
    box,
    atom.position_per_atom,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom,
    position_image);
  atom.mforce_per_atom.fill(0.0);
  GPU_CHECK_KERNEL
  spin_runtime_->compute(*potentials_[0], box, atom);
  if (request_.cutoff > 0) {
    request_.list = {};
    complete_neighbors(box, number_of_atoms, atom.position_per_atom);
  }
}
