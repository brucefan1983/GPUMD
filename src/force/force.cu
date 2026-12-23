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
#include "force/molecular/molecular.cuh"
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
#include <cstring>
#include <vector>

Force::Force() = default;

Force::~Force() = default;

struct Potential_Model {
  enum Type {
    Nep,
    LJ,
    SW,
    Tersoff1988,
    Tersoff1989,
    Eam,
    Alloy,
    Adp,
    Meam,
    IlpNep,
    IlpTersoff,
    IlpSw,
    Fcp,
    Molecular,
    Reaxff,
    External
  };
  Type type;
  Partition_Mode mode;
  bool second_file = false;
  External_Potential::Factory create = nullptr;
};

static Potential_Model potential_model(const std::string& name)
{
  using Model = Potential_Model;
  if (name == "lj")
    return {Model::LJ, Partition_Mode::Domain};
  if (name == "sw")
    return {Model::SW, Partition_Mode::Domain};
  if (name == "tersoff_1988")
    return {Model::Tersoff1988, Partition_Mode::Domain};
  if (name == "tersoff_1989")
    return {Model::Tersoff1989, Partition_Mode::Domain};
  if (name == "eam_zhou_2004" || name == "eam_dai_2006")
    return {Model::Eam, Partition_Mode::Domain};
  if (name == "eam/alloy")
    return {Model::Alloy, Partition_Mode::Domain};
  if (name == "adp")
    return {Model::Adp, Partition_Mode::Domain};
  if (name == "meam")
    return {Model::Meam, Partition_Mode::AllRows};
  if (name == "nep_ilp")
    return {Model::IlpNep, Partition_Mode::Layers, true};
  if (name == "tersoff_ilp")
    return {Model::IlpTersoff, Partition_Mode::Layers, true};
  if (name == "sw_ilp")
    return {Model::IlpSw, Partition_Mode::Layers, true};
  if (name == "fcp")
    return {Model::Fcp, Partition_Mode::Collective};
  if (name == "reaxff")
    return {Model::Reaxff, Partition_Mode::Collective};
  if (name == "molecular")
    return {Model::Molecular, Partition_Mode::Topology, true};
  if (
    name == "nep" || name == "nep_temperature" || name == "nep_spin" || name == "qnep1" ||
    name == "qnep2" || name == "qnep3" || name == "nep_vdw" || name == "qnep3_vdw")
    return {Model::Nep, Partition_Mode::Collective};
  auto external = external_potential(name);
  if (
    !external.create || external.mode == Partition_Mode::Collective ||
    external.mode == Partition_Mode::Topology)
    external.mode = Partition_Mode::Single;
  return {Model::External, external.mode, external.second_file, external.create};
}

bool Force::supports_partitions(const std::string& model)
{
  return potential_model(model).mode != Partition_Mode::Single;
}

bool Force::supports_partition_direction(const std::string& model)
{
  const auto selected = potential_model(model);
  return selected.mode != Partition_Mode::Single && !selected.second_file;
}

std::unique_ptr<Potential> Force::create_nep_potential(
  const std::vector<std::string>& tokens,
  const std::string& model,
  const int number_of_atoms,
  const RunInput& run_input)
{
  if (tokens.size() != 2) {
    PRINT_INPUT_ERROR("NEP potentials expect a filename and an optional partition direction.");
  }
  if (model == "nep_spin") {
    if (!potentials_.empty()) {
      PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
    }
    spin_runtime_.reset(new Spin_Runtime(run_input));
    return spin_runtime_->create_potential(tokens[1], number_of_atoms, multigpu_);
  }
  return create_nep(model, tokens[1], number_of_atoms, run_input);
}

std::unique_ptr<Potential> Force::create_non_nep_potential(
  const std::vector<std::string>& tokens,
  const Potential_Model& model,
  FILE* fid_potential,
  char* potential_name,
  const int num_types,
  const Box& box,
  Atom& atom,
  const RunInput& run_input)
{
  const int num_param = tokens.size();
  const int number_of_atoms = multigpu_ ? 1 : atom.number_of_atoms;
  using Model = Potential_Model;
  switch (model.type) {
    case Model::Tersoff1989:
      return std::make_unique<Tersoff1989>(fid_potential, num_types, number_of_atoms);
    case Model::Tersoff1988:
      return std::make_unique<Tersoff1988>(fid_potential, num_types, number_of_atoms);
    case Model::SW:
      return std::make_unique<SW>(fid_potential, num_types, number_of_atoms);
    case Model::LJ:
      return std::make_unique<LJ>(fid_potential, num_types);
    case Model::Eam:
      return std::make_unique<EAM>(fid_potential, potential_name, num_types, number_of_atoms);
    case Model::Alloy:
      if (num_param != 2)
        PRINT_INPUT_ERROR("EAM/alloy expects only the potential filename.");
      return std::make_unique<EAMAlloy>(tokens[1].c_str(), number_of_atoms);
    case Model::Adp:
      return std::make_unique<ADP>(tokens[1].c_str(), number_of_atoms);
    case Model::Meam:
      if (num_param != 2)
        PRINT_INPUT_ERROR("MEAM expects only the potential descriptor filename.");
      return std::make_unique<MEAM>(tokens[1].c_str(), num_types);
    case Model::Fcp: {
      auto fcp = std::make_unique<FCP>(
        fid_potential, num_types, atom.number_of_atoms, box, multigpu_ != nullptr);
      fcp_ = fcp.get();
      return fcp;
    }
    case Model::Molecular: {
      if (num_param != 3)
        PRINT_INPUT_ERROR(
          "The molecular potential requires a force-field file and a topology file.");
      auto molecular = std::make_unique<Molecular>(
        tokens[1].c_str(), tokens[2].c_str(), atom, multigpu_ != nullptr);
      molecular_ = molecular.get();
      return molecular;
    }
    case Model::Reaxff: {
      if (num_param != 2)
        PRINT_INPUT_ERROR("ReaxFF requires exactly one potential file.\n");
      all_local_rows_ = true;
      auto reaxff =
        std::make_unique<ReaxFF>(fid_potential, num_types, atom, tokens[1], run_input, multigpu_);
      reaxff_ = reaxff.get();
      return reaxff;
    }
    case Model::IlpNep:
    case Model::IlpTersoff:
    case Model::IlpSw: {
      if (num_param != 3) {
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
        potential = std::make_unique<ILP_NEP>(fid_potential, secondary, num_types, number_of_atoms);
      else if (model.type == Model::IlpTersoff)
        potential =
          std::make_unique<ILP_TERSOFF>(fid_potential, secondary, num_types, number_of_atoms);
      else
        potential =
          std::make_unique<ILP_TMD_SW>(fid_potential, secondary, num_types, number_of_atoms);
      fclose(secondary);
      return potential;
    }
    case Model::External:
      if (model.create)
        return model.create(tokens, number_of_atoms);
      break;
    case Model::Nep:
      break;
  }
  PRINT_INPUT_ERROR("illegal potential model.\n");
}

void Force::parse_potential(
  const std::vector<std::string>& tokens, const Box& box, Atom& atom, const RunInput& run_input)
{
#ifdef GPUMD_WPE_ENABLED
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
  const auto model = read_nep_model_if_present(tokens[1], atom);
  const bool is_nep = !model.empty();
  std::unique_ptr<Potential> potential;
  if (multigpu_ && multigpu_->initialized())
    PRINT_INPUT_ERROR("All potentials must be specified before multi-GPU initialization.");
  if (is_nep) {
    potential = create_nep_potential(tokens, model, atom.number_of_atoms, run_input);
  } else {
    if (run_input.contains("dftd3")) {
      PRINT_INPUT_ERROR("The dftd3 command requires a supported NEP potential.");
    }
    FILE* fid_potential = my_fopen(tokens[1].c_str(), "r");
    char potential_name[100];
    int count = fscanf(fid_potential, "%99s", potential_name);
    if (count != 1) {
      PRINT_INPUT_ERROR("reading error for potential file.");
    }
    const int num_types = get_number_of_types(fid_potential);
    const std::string name(potential_name);
    const auto selected = potential_model(name);
    const auto mode = selected.mode;
    if (multigpu_ && mode == Partition_Mode::Single)
      PRINT_INPUT_ERROR(("MultiGPU does not support potential " + name + ".").c_str());
    const bool local =
      multigpu_ && mode != Partition_Mode::Collective && mode != Partition_Mode::Topology;
    const int count_models = local ? multigpu_->number_of_partitions() : 1;
    fpos_t position;
    if (local) {
      use_labels_ = mode == Partition_Mode::Layers;
      all_local_rows_ = mode == Partition_Mode::AllRows;
      if (fgetpos(fid_potential, &position))
        PRINT_INPUT_ERROR("Cannot read potential file position.");
    }
    for (int p = 0; p < count_models; ++p) {
      gpu_detail::Device_Guard guard(local ? multigpu_->device_id(p) : 0, local);
      if (p && fsetpos(fid_potential, &position))
        PRINT_INPUT_ERROR("Cannot restore potential file position.");
      auto instance = create_non_nep_potential(
        tokens, selected, fid_potential, potential_name, num_types, box, atom, run_input);
      if (!instance)
        PRINT_INPUT_ERROR("Potential creation failed.");
      if (local) {
        const double cutoff = instance->domain_cutoff();
        const double radius = instance->partition_cutoff();
        if (!(cutoff > 0.0 && radius >= cutoff && std::isfinite(radius)))
          PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
        if (p && (cutoff != potential->domain_cutoff() || radius != potential->partition_cutoff()))
          PRINT_INPUT_ERROR("Potential cutoffs differ between partitions.");
      }
      if (!p)
        potential = std::move(instance);
      else
        domain_potentials_.push_back(std::move(instance));
    }
    fclose(fid_potential);
  }

  is_short_range_nep_ =
    (potentials_.empty() || is_short_range_nep_) && model == "nep" && !run_input.contains("dftd3");
  potentials_.push_back(std::move(potential));
  if (spin_runtime_ && potentials_.size() != 1) {
    PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
  }
  if (spin_runtime_) {
    spin_runtime_->initialize(atom);
  }
  has_non_nep_ = has_non_nep_ || !is_nep;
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

int Force::get_number_of_types(FILE* fid_potential)
{
  int num_of_types;
  int count = fscanf(fid_potential, "%d", &num_of_types);
  PRINT_SCANF_ERROR(count, 1, "Reading error for number of types.");
  return num_of_types;
}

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

static __device__ bool wrap_fractional(double& s, int periodic, int* image, int index)
{
  if (!periodic || !isfinite(s)) {
    return false;
  }
  double shift;
  if (s < 0.0) {
    shift = floor(s);
    s -= shift;
  } else if (s > 1.0) {
    const double upper = ceil(s);
    shift = upper - 1.0;
    s = (s - upper) + 1.0;
  } else {
    return false;
  }
  if (image != nullptr) {
    image[index] = static_cast<int>(image[index] + shift);
  }
  return true;
}

static __global__ void
gpu_apply_pbc(int N, Box box, const double* position, double* wrapped_position, int* image)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    double x = position[n];
    double y = position[n + N];
    double z = position[n + 2 * N];
    double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
    double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
    double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
    const bool wrapped_x = wrap_fractional(sx, box.pbc_x, image, n);
    const bool wrapped_y = wrap_fractional(sy, box.pbc_y, image, n + N);
    const bool wrapped_z = wrap_fractional(sz, box.pbc_z, image, n + 2 * N);
    if (wrapped_position == position || wrapped_x || wrapped_y || wrapped_z) {
      x = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
      y = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
      z = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
    }
    wrapped_position[n] = x;
    wrapped_position[n + N] = y;
    wrapped_position[n + 2 * N] = z;
  }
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

void Force::bind(MultiGPU& multigpu)
{
  multigpu_ = multigpu.distributed() ? &multigpu : nullptr;
#ifdef GPUMD_WPE_ENABLED
  if (multigpu_)
    PRINT_INPUT_ERROR("MultiGPU does not support WPE.");
#endif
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
  if (fcp_) {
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

void Force::compute_potentials(const Force_Input& input)
{
  for (auto& potential : potentials_) {
    potential->compute(input);
  }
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
}
