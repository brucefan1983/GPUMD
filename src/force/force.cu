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
#include "force/neighbor.cuh"
#include "force/nep/nep.cuh"
#include "force/nep/nep_model.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "force/nep_charge/data.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/nep_spin/nep_spin.cuh"
#include "force/reaxff/reaxff.cuh"
#include "force/sw/sw.cuh"
#include "force/tersoff/tersoff1988.cuh"
#include "force/tersoff/tersoff1989.cuh"
#include "measure/action.cuh"
#include "model/multigpu.cuh"
#include "potential.cuh"
#include "single_potential.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <utility>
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
  const RunInput& run_input)
{
  const int n = atom.number_of_atoms;
  using Model = Potential_Model;
  switch (model.type) {
    case Model::Tersoff1989:
      return std::make_unique<Tersoff1989>(file, num_types);
    case Model::Tersoff1988:
      return std::make_unique<Tersoff1988>(file, num_types);
    case Model::SW:
      return std::make_unique<SW>(file, num_types);
    case Model::LJ:
      return std::make_unique<LJ>(file, num_types);
    case Model::Eam:
      return std::make_unique<EAM>(file, name, num_types);
    case Model::Alloy:
      if (tokens.size() != 2)
        PRINT_INPUT_ERROR("EAM/alloy expects only the potential filename.");
      return std::make_unique<EAMAlloy>(tokens[1].c_str());
    case Model::Adp:
      return std::make_unique<ADP>(tokens[1].c_str());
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
        read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom), atom);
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
  const RunInput& run_input)
{
  if (model.is_nep) {
    check_nep_parameters(tokens);
    return create_nep(model, tokens[1], atom.number_of_atoms, run_input);
  }
  if (run_input.contains("dftd3"))
    PRINT_INPUT_ERROR("The dftd3 command requires a supported NEP potential.");
  if (model.create)
    return model.create(tokens, atom.number_of_atoms);
  FILE* file = my_fopen(tokens[1].c_str(), "r");
  char name[100];
  int num_types;
  const int count = fscanf(file, "%99s%d", name, &num_types);
  PRINT_SCANF_ERROR(count, 2, "Reading error for potential header.");
  auto potential =
    create_non_nep_potential(model, tokens, file, name, num_types, box, atom, run_input);
  fclose(file);
  return potential;
}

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
    auto potential = definition.build(model, tokens, box, atom, run_input);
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

namespace
{
class Domain_Partitions final : public Partitioned_Potential
{
public:
  double cutoff() const override { return local_.front()->rc; }

  void initialize_atoms(Atom& atom) override { local_.front()->initialize_atoms(atom); }

  void compute_partitions(const Force_Batch& batch) override
  {
    for (auto atoms : make_atom_range(&batch.devices)) {
      if (!atoms.atom.number_of_atoms)
        continue;
      const int p = atoms.index;
      auto& part = batch.devices.partition(p);
      auto& potential = *local_[p];
      part.neighbor_manager.check_cutoff(potential.domain_cutoff());
      potential.compute_domain(batch.domain(p), batch.candidates(p), batch.context(p));
    }
  }

  void append(std::unique_ptr<Potential> potential)
  {
    if (!potential)
      PRINT_INPUT_ERROR("Potential creation failed.");
    const double cutoff = potential->domain_cutoff();
    if (!(cutoff > 0.0 && potential->rc >= cutoff && std::isfinite(potential->rc)))
      PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
    if (
      !local_.empty() &&
      (cutoff != local_.front()->domain_cutoff() || potential->rc != local_.front()->rc))
      PRINT_INPUT_ERROR("Potential cutoffs differ between partitions.");
    local_.push_back(std::move(potential));
  }

  void append_nep(const NEP_Model_File& file, int device, bool verbose)
  {
    if (models_.size() <= size_t(device))
      models_.resize(device + 1);
    auto& model = models_[device];
    if (!model)
      model = std::make_unique<NEP_Model>(file, verbose);
    append(std::make_unique<NEP>(*model, 1));
    CHECK(gpuStreamSynchronize(nullptr));
  }

private:
  std::vector<std::unique_ptr<NEP_Model>> models_;
  std::vector<std::unique_ptr<Potential>> local_;
};

static __global__ void sum_charge_field(int n, const float* field, double* result)
{
  __shared__ double sum[256];
  const int tid = threadIdx.x;
  double local = 0.0;
  for (int i = tid; i < n; i += blockDim.x)
    local += field[i];
  sum[tid] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset >>= 1) {
    if (tid < offset)
      sum[tid] += sum[tid + offset];
    __syncthreads();
  }
  if (!tid)
    result[0] = sum[0];
}

static __global__ void subtract_charge_mean(int n, float mean, float* field)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    field[i] -= mean;
}

template <class Model>
class Charge_Partitions final : public Partitioned_Potential
{
public:
  double cutoff() const override { return model_.cutoff(); }

  Charge_Partitions(const char* filename, const RunInput& input) : model_(filename, input)
  {
    if (model_.has_charge())
      slab_.initialize(input, model_.slab_cutoff());
  }

  void compute_partitions(const Force_Batch& batch) override
  {
    const auto& model = model_;
    const bool dispersion = model.has_dispersion();
    auto& devices = batch.devices;
    auto& box = batch.box;
    const bool has_charge = model.has_charge();
    check_charge_boundaries(box, has_charge);
    if (partitions_.empty())
      initialize(model, devices);
    if (!box.pbc_z)
      prepare_slab(batch);

    Reciprocal_Atoms atoms{};
    const auto atoms_by_partition = make_atom_range(&devices);
    for (auto local_atoms : atoms_by_partition) {
      const int p = local_atoms.index;
      auto& atom = local_atoms.atom;
      const int n = atom.number_of_atoms;
      if (batch.publish && has_charge) {
        if (atom.model_charge.size() != size_t(n))
          MultiGPU::resize_field(atom.model_charge, n);
        if (model.options().need_bec && atom.model_bec.size() != size_t(9) * n)
          MultiGPU::resize_field(atom.model_bec, size_t(9) * n);
      }
      if (!n)
        continue;
      auto& work = partitions_[p];
      auto& data = work.data;
      const auto local = batch.domain(p);
      model.find_neighbors(local, batch.candidates(p), data, local.pending_error);
      model.compute_descriptors(local, work.ann, data);
      atoms.charge[p] = data.charge.data();
      atoms.C6[p] = data.C6.data();
      atoms.D_real[p] = data.D_real.data();
      atoms.D_C6[p] = data.D_C6.data();
    }

    if (has_charge)
      remove_mean(devices, atoms.charge, Rows::Centers);

    pppm_.compute(
      devices,
      box,
      atoms,
      model.alpha(),
      model.options().need_peratom_virial,
      model.options().spacing,
      has_charge,
      dispersion);

    if (has_charge) {
      for (auto local_atoms : atoms_by_partition) {
        if (!local_atoms.atom.number_of_atoms)
          continue;
        const int p = local_atoms.index;
        auto& work = partitions_[p];
        const auto local = batch.domain(p);
        model.compute_charge_terms(local, work.data);
        if (batch.publish) {
          local_atoms.atom.model_charge.copy_from_device_async(
            work.data.charge.data(), local.stream);
          if (model.options().need_bec)
            model.compute_bec(local, work.ann, work.data, local_atoms.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        correct_slab(batch, atoms);
      remove_mean(devices, atoms.D_real, Rows::Owned);
      devices.exchange_inner(atoms.D_real);
    }
    if (dispersion)
      devices.exchange_inner(atoms.D_C6);

    for (auto local_atoms : atoms_by_partition) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      auto& work = partitions_[p];
      const auto local = batch.domain(p);
      model.compute_forces(local, work.ann, work.data);
    }
  }

private:
  Model model_;
  enum class Rows { Owned, Centers };
  NEP_Slab slab_;
  Partitioned_PPPM pppm_;
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    Charge_Weights weights;
  };
  std::vector<Partition> partitions_;
  GPU_Vector<double> sums_[MultiGPU::max_partitions];

  void initialize(const Model& model, MultiGPU& devices)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
    std::vector<float> parameters;
    std::vector<double> reference;
    const auto& weights = model.weights();
    const int source = weights.parameters.device_id();
    for (int p = 0; p < count; ++p) {
      const int device = devices.device_id(p);
      gpu_detail::Device_Guard guard(device);
      auto& work = partitions_[p];
      if (device == source) {
        work.ann = model.make_ann(weights);
      } else {
        if (parameters.empty()) {
          gpu_detail::Device_Guard source_guard(source);
          parameters.resize(weights.parameters.size());
          reference.resize(weights.energy_reference.size());
          weights.parameters.copy_to_host(parameters.data());
          weights.energy_reference.copy_to_host(reference.data());
        }
        work.weights.parameters.assign(parameters);
        work.weights.energy_reference.assign(reference);
        work.ann = model.make_ann(work.weights);
      }
      if (model.has_charge())
        sums_[p].resize(3);
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  double slab_origin_ = 0.0;

  void prepare_slab(const Force_Batch& batch)
  {
    auto& devices = batch.devices;
    slab_.check_box(batch.box);
    for (auto local_atoms : make_atom_range(&devices)) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_bounds(batch.domain(p), 1, sums_[p].data());
    }
    const auto* local = devices.read_partials(sums_, 2);
    double bounds[] = {DBL_MAX, -DBL_MAX};
    for (int p = 0; p < devices.number_of_partitions(); ++p) {
      if (!devices.local_atom(p).number_of_atoms)
        continue;
      bounds[0] = std::min(bounds[0], local[2 * p]);
      bounds[1] = std::max(bounds[1], local[2 * p + 1]);
    }
    slab_.check_bounds(batch.box, bounds);
    slab_origin_ = bounds[0];
  }

  void correct_slab(const Force_Batch& batch, const Reciprocal_Atoms& atoms)
  {
    auto& devices = batch.devices;
    const auto range = make_atom_range(&devices);
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_moments(
        batch.domain(p), atoms.charge[p], 1, sums_[p].data(), slab_origin_, false);
    }
    double sums[3];
    devices.reduce_sum(sums_, sums, 3);
    sums[1] /= devices.number_of_atoms();
    sums[2] -= sums[0] * sums[1];
    sums[0] /= devices.number_of_atoms();
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::correct(
        batch.domain(p), atoms.charge[p], atoms.D_real[p], nullptr, slab_origin_, sums);
    }
  }

  void remove_mean(MultiGPU& devices, float* const* field, Rows rows)
  {
    const auto atoms = make_atom_range(&devices);
    for (auto local_atoms : atoms) {
      const int n = local_atoms.atom.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      sum_charge_field<<<1, 256, 0, local_atoms.stream>>>(n, field[p], sums_[p].data());
      GPU_CHECK_KERNEL
    }
    double total;
    devices.reduce_sum(sums_, &total, 1);
    const float mean = float(total / devices.number_of_atoms());
    for (auto local_atoms : atoms) {
      const int owned = local_atoms.atom.number_of_atoms;
      if (!owned)
        continue;
      const int p = local_atoms.index;
      const int n = rows == Rows::Centers ? devices.partition(p).num_centers : owned;
      subtract_charge_mean<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(n, mean, field[p]);
      GPU_CHECK_KERNEL
    }
  }
};

class Molecular_Partitions final : public Partitioned_Potential
{
public:
  double cutoff() const override { return input_.cutoff_; }

  Molecular_Partitions(MolecularInput input, Atom& atom) : input_(std::move(input))
  {
    alpha_ = Molecular::prepare_charges(input_, atom);
    index_.resize(atom.number_of_atoms, -1);
    mapped_.resize(
      std::max({input_.angles_.size(), input_.dihedrals_.size(), input_.impropers_.size()}), -1);
  }
  void compute_partitions(const Force_Batch& batch) override;

private:
  struct Partition {
    Molecular::Workspace work;
    int owned = 0;
    std::vector<int> ids;
  };
  MolecularInput input_;
  Partitioned_PPPM pppm_;
  float alpha_;
  std::unique_ptr<Partition[]> partitions_;
  std::vector<int> index_, mapped_, ghosts_;
  void update(MultiGPU& devices, int p);

  int local_atom(int id) const
  {
    if (index_[id] < 0)
      PRINT_INPUT_ERROR("A molecular topology atom is outside the partition ghost region.");
    return index_[id];
  }

  void remap_term(MolecularAngle& angle) const
  {
    angle.first_ = local_atom(angle.first_);
    angle.center_ = local_atom(angle.center_);
    angle.last_ = local_atom(angle.last_);
  }

  void remap_term(MolecularDihedral& term) const
  {
    for (int& id : term.atoms_)
      id = local_atom(id);
  }

  template <int roles, typename T>
  void local_terms(
    const Partition& part,
    const std::vector<T>& terms,
    const std::vector<int>& offsets,
    const std::vector<int>& indices,
    std::vector<T>& local,
    std::vector<int>& local_offsets,
    std::vector<int>& local_indices)
  {
    if (terms.empty())
      return;
    local_offsets.push_back(0);
    for (int i = 0; i < part.owned; ++i) {
      const int id = part.ids[i];
      for (int j = offsets[id]; j < offsets[id + 1]; ++j) {
        const int t = indices[j] / roles;
        if (mapped_[t] < 0) {
          mapped_[t] = static_cast<int>(local.size());
          local.push_back(terms[t]);
          remap_term(local.back());
        }
        local_indices.push_back(roles * mapped_[t] + indices[j] % roles);
      }
      local_offsets.push_back(static_cast<int>(local_indices.size()));
    }
    for (int i = 0; i < part.owned; ++i)
      for (int j = offsets[part.ids[i]]; j < offsets[part.ids[i] + 1]; ++j)
        mapped_[indices[j] / roles] = -1;
  }
};

void Molecular_Partitions::update(MultiGPU& devices, int p)
{
  auto& local_partition = partitions_[p];
  auto& ids = local_partition.ids;
  const auto& input = input_;
  auto& part = devices.partition(p);
  const int n = part.atom.number_of_atoms;
  const size_t count = part.num_local;
  if (part.cpu_global_id.size() != size_t(n) || count < size_t(n) || part.local_id.size() != count)
    PRINT_INPUT_ERROR("Invalid partition topology indices.");
  ghosts_.resize(count - n);
  if (!ghosts_.empty())
    part.local_id.copy_to_host(ghosts_.data(), ghosts_.size(), n);
  if (
    local_partition.owned == n && ids.size() == count &&
    std::equal(part.cpu_global_id.begin(), part.cpu_global_id.end(), ids.begin()) &&
    std::equal(ghosts_.begin(), ghosts_.end(), ids.begin() + n))
    return;
  if (ids.empty())
    local_partition.work.upload_parameters(input, alpha_);
  local_partition.owned = n;
  ids = part.cpu_global_id;
  ids.insert(ids.end(), ghosts_.begin(), ghosts_.end());

  const int owned = local_partition.owned;
  MolecularInput local;
  local.types_.reserve(count);
  if (!input.charges_.empty())
    local.charges_.reserve(count);
  for (size_t i = 0; i < ids.size(); ++i) {
    int id = ids[i];
    index_[id] = static_cast<int>(i);
    local.types_.push_back(input.types_[id]);
    if (!input.charges_.empty())
      local.charges_.push_back(input.charges_[id]);
  }
  if (!input.partners_.empty()) {
    local.offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids[i];
      for (int j = input.offsets_[id]; j < input.offsets_[id + 1]; ++j) {
        int partner = input.partners_[j];
        if (
          index_[partner] < 0 && input.lj_weights_[j] == 0.0f &&
          (input.charges_.empty() || input.charges_[id] == 0.0f || input.charges_[partner] == 0.0f))
          continue;
        local.partners_.push_back(local_atom(partner));
        local.lj_weights_.push_back(input.lj_weights_[j]);
        local.coulomb_weights_.push_back(input.coulomb_weights_[j]);
      }
      local.offsets_.push_back(static_cast<int>(local.partners_.size()));
    }
  }
  if (!input.bond_partners_.empty()) {
    local.bond_offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids[i];
      for (int j = input.bond_offsets_[id]; j < input.bond_offsets_[id + 1]; ++j) {
        local.bond_partners_.push_back(local_atom(input.bond_partners_[j]));
        local.bond_types_.push_back(input.bond_types_[j]);
      }
      local.bond_offsets_.push_back(static_cast<int>(local.bond_partners_.size()));
    }
  }
  local_terms<1>(
    local_partition,
    input.angles_,
    input.angle_offsets_,
    input.angle_indices_,
    local.angles_,
    local.angle_offsets_,
    local.angle_indices_);
  local_terms<4>(
    local_partition,
    input.dihedrals_,
    input.dihedral_offsets_,
    input.dihedral_indices_,
    local.dihedrals_,
    local.dihedral_offsets_,
    local.dihedral_indices_);
  local_terms<4>(
    local_partition,
    input.impropers_,
    input.improper_offsets_,
    input.improper_indices_,
    local.impropers_,
    local.improper_offsets_,
    local.improper_indices_);
  for (int id : ids)
    index_[id] = -1;
  local_partition.work.upload_topology(local, owned);
  CHECK(gpuStreamSynchronize(nullptr));
}

void Molecular_Partitions::compute_partitions(const Force_Batch& batch)
{
  auto& devices = batch.devices;
  const bool has_charge = !input_.charges_.empty();
  if (size_t(devices.number_of_atoms()) != index_.size())
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  if (!partitions_)
    partitions_ = std::make_unique<Partition[]>(devices.number_of_partitions());
  if (batch.rebuilt)
    devices.synchronize();
  Reciprocal_Atoms atoms{};
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& part = devices.partition(p);
    auto& atom = local.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    auto& work = partitions_[p].work;
    if (batch.rebuilt)
      update(devices, p);
    const auto domain = batch.domain(p);
    work.compute_pairs(domain, part.local_id.data(), batch.candidates(p));
    work.compute_bonded(domain);
    if (has_charge) {
      atoms.charge[p] = atom.charge.data();
      atoms.D_real[p] = work.charge_derivative_.data();
    }
  }
  if (has_charge)
    pppm_.compute(devices, batch.box, atoms, alpha_, true, input_.pppm_spacing_, true, false);
}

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
  for (size_t i = 0; i < partitioned_.size(); ++i)
    partitioned_[i]->compute_partitions(
      {multigpu, box, static_cast<float>(temperature_), rebuilt, i == 0});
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

std::unique_ptr<Partitioned_Potential> create_domain_partitions(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& input)
{
  auto parts = std::make_unique<Domain_Partitions>();
  for (auto local : make_atom_range(atom.partitions)) {
    (void)local;
    parts->append(create_single_potential(model, tokens, box, atom, input));
  }
  return parts;
}

std::unique_ptr<Partitioned_Potential> create_nep_partitions(
  const Potential_Model&,
  const std::vector<std::string>& tokens,
  const Box&,
  Atom& atom,
  const RunInput&)
{
  const auto file = NEP_Model::read(tokens[1].c_str());
  auto parts = std::make_unique<Domain_Partitions>();
  for (auto local : make_atom_range(atom.partitions))
    parts->append_nep(file, atom.partitions->device_id(local.index), local.index == 0);
  return parts;
}

std::unique_ptr<Partitioned_Potential> create_spin_partitions(
  const Potential_Model&,
  const std::vector<std::string>& tokens,
  const Box&,
  Atom& atom,
  const RunInput& input)
{
  const auto file = NEP_Spin::read_model(tokens[1].c_str(), input);
  auto parts = std::make_unique<Domain_Partitions>();
  for (auto local : make_atom_range(atom.partitions))
    parts->append(std::make_unique<NEP_Spin>(file, 0, local.index == 0));
  return parts;
}

std::unique_ptr<Partitioned_Potential> create_charge_partitions(
  const Potential_Model&,
  const std::vector<std::string>& tokens,
  const Box&,
  Atom&,
  const RunInput& input)
{
  return std::make_unique<Charge_Partitions<NEP_Charge_Model>>(tokens[1].c_str(), input);
}

std::unique_ptr<Partitioned_Potential> create_vdw_partitions(
  const Potential_Model&,
  const std::vector<std::string>& tokens,
  const Box&,
  Atom&,
  const RunInput& input)
{
  return std::make_unique<Charge_Partitions<NEP_Charge_VDW_Model>>(tokens[1].c_str(), input);
}

std::unique_ptr<Partitioned_Potential> create_molecular_partitions(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box&,
  Atom& atom,
  const RunInput& input)
{
  if (tokens.size() != 3 || input.contains("dftd3"))
    PRINT_INPUT_ERROR(("MultiGPU does not support potential " + model.name + ".").c_str());
  return std::make_unique<Molecular_Partitions>(
    read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom), atom);
}
