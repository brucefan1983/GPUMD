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
Major contributors:
  Zheyong Fan: Initial implementation.
  Eric Lindgren: Multiple-potential evaluation and averaging.
  Paul Erhart: Corrected potential dispatch for observer calculations.
------------------------------------------------------------------------------*/

#include "force.cuh"
#include "model/atom.cuh"
#ifdef GPUMD_WPE_ENABLED
#include "wpe_adapter.cuh"
#endif
#include "force/molecular/input.cuh"
#include "force/neighbor.cuh"
#include "measure/action.cuh"
#include "model/multigpu.cuh"
#include "potential.cuh"
#include "single_potential.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

Force::Force() = default;

Force::~Force() = default;

void Force::parse_potential(
  const std::vector<std::string>& tokens, const Box& box, Atom& atom, const RunInput& run_input)
{
  multigpu_ = atom.partitions;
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
  const auto definition = read_force_model(tokens[1], atom);
  const auto& model = definition.model;
  const int index = get_number_of_potentials();
  if (multigpu_) {
    if (model.is_nep)
      check_nep_parameters(tokens);
    if (!definition.build)
      PRINT_INPUT_ERROR(("MultiGPU does not support potential " + model.name + ".").c_str());
    auto potential = definition.build({model, tokens, box, atom, run_input, index == 0});
    if (!potential)
      PRINT_INPUT_ERROR("Potential creation failed.");
    potential->initialize_atoms(atom);
    partitioned_.push_back(std::move(potential));
  } else {
    auto potential = create_single_potential(model, tokens, box, atom, run_input);
    if (!potential)
      PRINT_INPUT_ERROR("Potential creation failed.");
    potential->initialize_atoms(atom);
    potentials_.push_back(std::move(potential));
  }
  is_fcp_ = model.type == Potential_Model::Fcp;
  is_short_range_nep_ = (index == 0 || is_short_range_nep_) && model.type == Potential_Model::Nep &&
                        !run_input.contains("dftd3");
  stream_verlet_ =
    is_short_range_nep_ || (!model.is_nep && model.layout == Potential_Model::Domain);
  has_non_nep_ = has_non_nep_ || !model.is_nep;
  if (index && has_non_nep_) {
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
  if (get_number_of_potentials() < 2) {
    PRINT_INPUT_ERROR("potential_mode requires at least two potential commands.");
  }
  if (tokens[1] == "sum" && !is_short_range_nep_) {
    PRINT_INPUT_ERROR("potential_mode sum requires short-range energy NEP models without dftd3.");
  }
  potential_mode_ = tokens[1] == "sum" ? PotentialMode::Sum : PotentialMode::Average;
}

void Force::check_potential_mode() const
{
  if (get_number_of_potentials() > 1 && potential_mode_ == PotentialMode::Unspecified) {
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
    n,
    potential.data(),
    force.data(),
    virial.data(),
    static_cast<double>(get_number_of_potentials()));
  GPU_CHECK_KERNEL
}

void Force::set_temperature_range(
  const double temperature1, const double temperature2, const int number_of_steps)
{
  temperature_ = temperature1;
  delta_T_ = (temperature2 - temperature1) / number_of_steps;
}

void Force::advance_temperature() { temperature_ += delta_T_; }

int Force::get_number_of_potentials() const
{
  return static_cast<int>(multigpu_ ? partitioned_.size() : potentials_.size());
}

Potential& Force::get_potential(const int index)
{
  if (index < 0 || static_cast<size_t>(index) >= potentials_.size()) {
    PRINT_INPUT_ERROR("Potential index is out of range.");
  }
  return *potentials_[index];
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
  request_.coverage = fallback_->cutoff();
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
  int* position_image,
  const GPU_Vector<double>* spin,
  GPU_Vector<double>* mforce)
{
  check_force_array_sizes(
    number_of_atoms, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  if (potentials_.empty()) {
    PRINT_INPUT_ERROR("A potential must be initialized before force evaluation.");
  }
  apply_pbc(box, position_per_atom, position_per_atom, position_image);
  clear_force_properties(number_of_atoms, potential_per_atom, force_per_atom, virial_per_atom);
  Force_Input input{
    number_of_atoms,
    box,
    type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    group,
    static_cast<float>(temperature_)};
  input.spin = spin;
  input.mforce = mforce;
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

void Force::compute(Box& box, Atom& atom, const std::vector<Group>& group, Evaluation evaluation)
{
  if (multigpu_) {
    compute_on_partition_streams(box, evaluation);
    return;
  }
  const int number_of_atoms = atom.number_of_atoms;
  if (
    atom.position_image.size() != 0 &&
    atom.position_image.size() != 3 * static_cast<size_t>(number_of_atoms)) {
    PRINT_INPUT_ERROR("Position image array must have three components per atom.");
  }
  int* position_image = atom.position_image.size() > 0 ? atom.position_image.data() : nullptr;
  compute(
    number_of_atoms,
    box,
    atom.position_per_atom,
    atom.type,
    group,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom,
    position_image,
    &atom.spin_per_atom,
    &atom.mforce_per_atom);
}

#ifndef GPUMD_WPE_ENABLED
static bool supports_command(const std::vector<std::string>& tokens, double& cutoff)
{
  static const char* const supported[] = {
    "replicate",
    "potential",
    "potential_mode",
    "kspace",
    "velocity",
    "fix",
    "move",
    "time_step",
    "change_box"};
  for (const auto* command : supported)
    if (tokens[0] == command)
      return true;
  return Action::supports_partitions(tokens, tokens.size() > 1 ? &cutoff : nullptr);
}

static double required_cutoff(const RunInput& input, const RunInputLine*& unsupported)
{
  double required = 0.0, cutoff = 0.0;
  bool scale = false, mirror = false;
  for (const auto& line : input.lines()) {
    const auto& t = line.tokens;
    if (t.empty())
      continue;
    const auto& key = t[0];
    if (key == "run") {
      if (mirror && cutoff > 0)
        return -1;
      required = std::max(required, scale ? cutoff / 0.95 : cutoff);
      cutoff = 0.0;
      scale = mirror = false;
      continue;
    }
    bool supported;
    if (key == "ensemble")
      supported = t.size() < 2 || MultiGPU::supports_ensemble(t[1], scale, mirror);
    else if (key == "minimize")
      supported = t.size() < 2 || t[1] == "sd" || t[1] == "fire" || t[1] == "spin_fire";
    else
      supported = supports_command(t, cutoff);
    if (!supported && !unsupported)
      unsupported = &line;
  }
  return required;
}
#endif

namespace
{
std::string single_gpu_reason(const RunInput& run_input, const Box& box, Atom& atom)
{
#ifdef GPUMD_WPE_ENABLED
  return "WPE";
#else
  const RunInputLine* unsupported = nullptr;
  const double required = required_cutoff(run_input, unsupported);
  if (required < 0)
    return "structure analysis with a moving mirror";
  double cutoff = 0;
  bool ewald = false;
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty())
      continue;
    const auto& key = tokens[0];
    if (&line == unsupported)
      return key == "ensemble" || key == "minimize" ? key + " " + tokens[1] : key;
    if (key == "kspace" && tokens.size() >= 2)
      ewald = tokens[1] == "ewald";
    if (key != "potential" || tokens.size() < 2)
      continue;
    const auto filename = get_compact_nep_filename(tokens[1]);
    const bool need_cutoff = required > cutoff;
    float radial_cutoff = 0.0f;
    const auto definition =
      read_force_model(filename, atom, need_cutoff ? &radial_cutoff : nullptr);
    const auto& model = definition.model;
    if (!definition.build)
      return "potential " + model.name;
    if (model.is_nep) {
      cutoff = std::max<double>(cutoff, radial_cutoff);
    } else if (model.type == Potential_Model::Molecular) {
      if (tokens.size() != 3)
        continue;
      const auto input = read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom);
      cutoff = std::max(cutoff, input.cutoff_);
      if (!input.pppm_spacing_)
        for (float charge : input.charges_)
          if (charge != 0.0f)
            return "molecular Ewald";
      if (
        MultiGPU::neighbor_cells(box, input.cutoff_) >
        std::max(1048576.0, 64.0 * atom.number_of_atoms))
        return "sparse molecular grid";
    } else if (need_cutoff) {
      gpu_detail::Device_Guard guard(MultiGPU::partition_device(0));
      auto potential = create_single_potential(model, tokens, box, atom, run_input);
      if (!potential)
        PRINT_INPUT_ERROR("Potential creation failed.");
      cutoff = std::max(cutoff, potential->rc);
    }
  }
  if (required > cutoff)
    return "structure cutoff";
  if (ewald)
    return "kspace ewald";
  if (!box.pbc_x && !box.pbc_y && !box.pbc_z)
    return "no periodic direction";
  return {};
#endif
}
}

int Force::select_partitions(
  int partitions, const RunInput& run_input, const Box& box, Atom& atom) const
{
  if (partitions <= 1)
    return partitions;
  const auto reason = single_gpu_reason(run_input, box, atom);
  if (reason.empty())
    return partitions;
  printf("Using GPU 0 only: %s.\n", reason.c_str());
  return 1;
}

Force_Domain Force_Batch::domain(int p) const
{
  auto& part = devices.partition(p);
  return part.force_domain(box, part.neighbor_error.data());
}

Candidate_List Force_Batch::candidates(int p) const { return devices.partition(p).candidates(); }

Force_Context Force_Batch::context(int p) const
{
  auto& part = devices.partition(p);
  return {
    part.group,
    temperature,
    part.local_id.data(),
    rebuilt,
    &part.local_spin,
    &part.atom.mforce_per_atom};
}

void Force::initialize_partitions(const Box& box)
{
  if (!get_number_of_potentials())
    PRINT_INPUT_ERROR("A potential must be specified before the first run.");
  if (!multigpu_ || multigpu_->initialized())
    return;
  double cutoff = 0.0;
  for (const auto& potential : partitioned_) {
    const double rc = potential->cutoff();
    if (!(rc > 0.0 && std::isfinite(rc)))
      PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
    cutoff = std::max(cutoff, rc);
  }
  multigpu_->initialize(box, cutoff, !has_non_nep_ && !multigpu_->global_atom().has_spin);
}

Force::Evaluation Force::step_evaluation(bool nve, bool updates) const
{
  if (!nve || !multigpu_ || multigpu_->global_atom().has_spin || updates)
    return Evaluation::Step;
  return stream_verlet_ ? Evaluation::StreamVerlet : Evaluation::Step;
}

void Force::compute_on_partition_streams(Box& box, Evaluation evaluation)
{
  auto& multigpu = *multigpu_;
  if (evaluation == Evaluation::Synchronized || evaluation == Evaluation::Minimization)
    multigpu.synchronize();
  multigpu.check_box(box);

  for (auto local_atoms : make_atom_range(multigpu_)) {
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms)
      apply_pbc(
        box,
        atom.position_per_atom,
        atom.position_per_atom,
        evaluation == Evaluation::Minimization ? nullptr : atom.position_image.data(),
        local_atoms.stream);
  }
  const bool rebuilt = multigpu.update_partitions(box);
  for (auto local_atoms : make_atom_range(multigpu_)) {
    const int p = local_atoms.index;
    auto& part = multigpu.partition(p);
    auto& atom = local_atoms.atom;
    if (atom.number_of_atoms) {
      clear_force_properties(
        atom.number_of_atoms,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        local_atoms.stream);
    }
    if (!rebuilt && part.num_local > atom.number_of_atoms)
      part.stream.wait_on_current_device(part.ghost_ready);
  }
  const Force_Batch batch{multigpu, box, static_cast<float>(temperature_), rebuilt};
  for (const auto& potential : partitioned_)
    potential->compute_partitions(batch);
  const bool average = potential_mode_ == PotentialMode::Average;
  for (int p = 0; p < multigpu.number_of_partitions(); ++p) {
    auto& part = multigpu.partition(p);
    auto& atom = part.atom;
    if (!atom.number_of_atoms || (!average && !part.neighbor_error.size()))
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    part.read_neighbor_error();
    if (average)
      average_properties(
        atom.number_of_atoms,
        atom.potential_per_atom,
        atom.force_per_atom,
        atom.virial_per_atom,
        part.stream.get());
  }
  if (evaluation == Evaluation::StreamVerlet && !rebuilt)
    multigpu.wait_for_ghost_reads();
  else
    multigpu.synchronize();
}
