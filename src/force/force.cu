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

#ifdef USE_DEEPMD
#include "force/dp/dp.cuh"
#endif
#ifdef USE_NNAP
#include "force/nnap/nnap.cuh"
#endif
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
#include "force/nep/nep.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/partition/partition.cuh"
#include "force/reaxff/reaxff.cuh"
#include "force/sw/sw.cuh"
#include "force/tersoff/tersoff1988.cuh"
#include "force/tersoff/tersoff1989.cuh"
#include "nep_spin/runtime.cuh"
#include "potential.cuh"
#include "single_potential.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <cstring>
#include <utility>
#include <vector>

template <typename Model>
class Force::Partitioned : public Model
{
public:
  template <typename... Args>
  Partitioned(Partition& partition, int direction, Args&&... args)
    : Model(partition, std::forward<Args>(args)...), partition_(partition), direction_(direction)
  {
  }

  void compute(
    int num_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    float temperature) final
  {
    const AtomArrays atoms{type, position, potential, force, virial};
    const auto requirements = this->partition_requirements(box);
    Partition::Step step(partition_, num_atoms, box, atoms, direction_, requirements);
    for (int p = step.first_local(); p >= 0; p = step.next_local(p))
      this->compute_local(p, step.local(p), box, num_atoms, temperature);
    step.collect();
  }

private:
  Partition& partition_;
  int direction_;
};

template <typename Model>
class Force::PartitionedCharge final : public Model
{
public:
  PartitionedCharge(
    Partition& partition,
    int direction,
    const char* filename,
    int num_atoms,
    const RunInput& run_input)
    : Model(filename, num_atoms, run_input, &partition),
      partition_(partition),
      direction_(direction)
  {
  }

  void compute(
    int num_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    float) override
  {
    const AtomArrays atoms{type, position, potential, force, virial};
    this->compute_partitioned(partition_, direction_, num_atoms, box, atoms);
  }

private:
  Partition& partition_;
  int direction_;
};

Force::Force() = default;

Force::~Force() = default;

std::unique_ptr<Potential> Force::create_auxiliary_nep(
  const std::string& filename, int number_of_atoms, const RunInput& run_input)
{
  struct SingleGPU {
    Partition partition;
    explicit SingleGPU(int n) { partition.initialize(1, false, n); }
  };

  struct AuxiliaryNEP final : private SingleGPU, Partitioned<NEP> {
    AuxiliaryNEP(const std::string& filename, int n, const RunInput& run_input)
      : SingleGPU(n), Partitioned<NEP>(partition, -1, filename.c_str(), run_input)
    {
    }
  };

  return std::make_unique<AuxiliaryNEP>(filename, number_of_atoms, run_input);
}

static int parse_partition_direction(
  const std::vector<std::string>& tokens, const char* model, size_t index = 2)
{
  if (tokens.size() == index) {
    return -1;
  }
  if (tokens[index] == "x") {
    return 0;
  }
  if (tokens[index] == "y") {
    return 1;
  }
  if (tokens[index] == "z") {
    return 2;
  }
  const std::string message =
    std::string("partition direction for multi-GPU ") + model + " can only be x or y or z.\n";
  PRINT_INPUT_ERROR(message.c_str());
}

std::unique_ptr<Potential> Force::create_nep_potential(
  const std::vector<std::string>& tokens,
  const std::string& model,
  const int number_of_atoms,
  const RunInput& run_input)
{
  Partition& partition = *partition_;
  if (model == "nep_spin") {
    if (!potentials_.empty()) {
      PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
    }
    spin_runtime_.reset(new Spin_Runtime(run_input));
    const int direction = parse_partition_direction(tokens, "NEP");
    partition.initialize(number_of_atoms);
    return spin_runtime_->create_potential(partition, tokens[1], direction);
  }
  if (run_input.contains("dftd3")) {
    partition.initialize(1, false, number_of_atoms);
  } else {
    partition.initialize(number_of_atoms);
  }
  if (model == "nep" || model == "nep_temperature") {
    single_partition_nep_ = partition.num_partitions() == 1;
    const int direction = parse_partition_direction(tokens, "NEP");
    return std::make_unique<Partitioned<NEP>>(partition, direction, tokens[1].c_str(), run_input);
  }
  const bool vdw = model == "nep_vdw" || model == "qnep3_vdw";
  if (vdw || model == "qnep1" || model == "qnep2" || model == "qnep3") {
    const int direction = parse_partition_direction(tokens, vdw ? "vdW NEP" : "qNEP");
    if (partition.num_partitions() > 1) {
      if (vdw)
        return std::make_unique<PartitionedCharge<NEP_Charge_VDW>>(
          partition, direction, tokens[1].c_str(), number_of_atoms, run_input);
      return std::make_unique<PartitionedCharge<NEP_Charge>>(
        partition, direction, tokens[1].c_str(), number_of_atoms, run_input);
    }
  }
  return create_single_gpu_nep(model, tokens[1], number_of_atoms, run_input);
}

std::unique_ptr<Potential> Force::create_non_nep_potential(
  const std::vector<std::string>& tokens,
  FILE* fid_potential,
  char* potential_name,
  const int num_types,
  const Box& box,
  Atom& atom,
  const RunInput& run_input)
{
  Partition& partition = *partition_;
  const int num_param = tokens.size();
  const int number_of_atoms = atom.number_of_atoms;
  std::unique_ptr<Potential> potential;

  if (strcmp(potential_name, "tersoff_1989") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "Tersoff");
    potential =
      std::make_unique<Partitioned<Tersoff1989>>(partition, direction, fid_potential, num_types);
  } else if (strcmp(potential_name, "tersoff_1988") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "Tersoff");
    potential =
      std::make_unique<Partitioned<Tersoff1988>>(partition, direction, fid_potential, num_types);
  } else if (strcmp(potential_name, "sw") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "SW");
    potential = std::make_unique<Partitioned<SW>>(partition, direction, fid_potential, num_types);
  } else if (
    strcmp(potential_name, "eam_zhou_2004") == 0 || strcmp(potential_name, "eam_dai_2006") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "EAM");
    potential = std::make_unique<Partitioned<EAM>>(
      partition, direction, fid_potential, potential_name, num_types);
  } else if (strcmp(potential_name, "eam/alloy") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "EAM/Alloy");
    potential = std::make_unique<Partitioned<EAMAlloy>>(partition, direction, tokens[1].c_str());
  } else if (strcmp(potential_name, "adp") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "ADP");
    potential =
      std::make_unique<Partitioned<ADP>>(partition, direction, tokens[1].c_str(), num_types);
  } else if (strcmp(potential_name, "meam") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "MEAM");
    potential = std::make_unique<MEAM>(partition, direction, tokens[1].c_str(), num_types);
  } else if (strcmp(potential_name, "fcp") == 0) {
    potential.reset(new FCP(fid_potential, num_types, number_of_atoms, box));
    is_fcp_ = true;
#ifdef USE_DEEPMD
  } else if (strcmp(potential_name, "dp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("The potential command should contain two parameters, the setting file and "
                        "the DP potential file.\n");
    }
    potential.reset(new DP(tokens[2].c_str(), number_of_atoms));
#endif
#ifdef USE_NNAP
  } else if (strcmp(potential_name, "nnap") == 0 || strcmp(potential_name, "nnap_zbl") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("The potential command should contain two parameters, the setting file and "
                        "the NNAP potential file.\n");
    }
    potential.reset(new NNAP(tokens[1].c_str(), tokens[2].c_str(), number_of_atoms));
#endif
  } else if (strcmp(potential_name, "molecular") == 0) {
    if (num_param < 3) {
      PRINT_INPUT_ERROR("The molecular potential requires a force-field file and a topology file.");
    }
    const int direction = parse_partition_direction(tokens, "molecular", 3);
    potential.reset(
      new Molecular(tokens[1].c_str(), tokens[2].c_str(), atom, partition, direction));
  } else if (strcmp(potential_name, "lj") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "LJ");
    potential = std::make_unique<Partitioned<LJ>>(partition, direction, fid_potential, num_types);
  } else if (strcmp(potential_name, "reaxff") == 0) {
    partition.initialize(number_of_atoms);
    const int direction = parse_partition_direction(tokens, "ReaxFF");
    potential.reset(
      new ReaxFF(fid_potential, num_types, atom, tokens[1], run_input, partition, direction));
  } else if (strcmp(potential_name, "nep_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain an ILP potential file and a NEP map file.\n");
    }
    FILE* fid_nep_map = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_NEP(fid_potential, fid_nep_map, num_types, number_of_atoms));
    fclose(fid_nep_map);
  } else if (strcmp(potential_name, "tersoff_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR(
        "potential should contain ILP potential file and Tersoff potential file.\n");
    }
    FILE* fid_tersoff = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_TERSOFF(fid_potential, fid_tersoff, num_types, number_of_atoms));
    fclose(fid_tersoff);
  } else if (strcmp(potential_name, "sw_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain ILP potential file and SW potential file.\n");
    }
    FILE* fid_sw = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_TMD_SW(fid_potential, fid_sw, num_types, number_of_atoms));
    fclose(fid_sw);
  } else {
    PRINT_INPUT_ERROR("illegal potential model.\n");
  }

  return potential;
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
  if (
    num_param != 2 && num_param != 3 &&
    (num_param != 4 || get_potential_header(tokens[1]).front() != "molecular")) {
    PRINT_INPUT_ERROR("potential should have 1 or 2 parameters.\n");
  }

  if (potential_mode_ != PotentialMode::Unspecified) {
    PRINT_INPUT_ERROR("All potential commands must precede potential_mode.");
  }
  const auto model = read_nep_model_if_present(tokens[1], atom);
  if (!partition_) {
    partition_ = std::make_unique<Partition>();
  }
  const bool is_nep = !model.empty();
  std::unique_ptr<Potential> potential;
  if (is_nep) {
    potential = create_nep_potential(tokens, model, atom.number_of_atoms, run_input);
  } else {
    FILE* fid_potential = my_fopen(tokens[1].c_str(), "r");
    char potential_name[100];
    int count = fscanf(fid_potential, "%99s", potential_name);
    if (count != 1) {
      PRINT_INPUT_ERROR("reading error for potential file.");
    }
    const int num_types = get_number_of_types(fid_potential);
    potential = create_non_nep_potential(
      tokens, fid_potential, potential_name, num_types, box, atom, run_input);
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
  int* position_image) const
{
  if (is_fcp_) {
    return position;
  }

  if (wrapped_position.size() != position.size()) {
    wrapped_position.resize(position.size());
  }
  const int number_of_atoms = position.size() / 3;
  gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms, box, position.data(), wrapped_position.data(), position_image);
  GPU_CHECK_KERNEL
  return wrapped_position;
}

void Force::compute_potentials(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  for (auto& potential : potentials_) {
    potential->compute(
      number_of_atoms,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom,
      group,
      temperature_);
  }
  if (potential_mode_ == PotentialMode::Average) {
    gpu_average_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      potential_per_atom.data(),
      force_per_atom.data(),
      virial_per_atom.data(),
      (double)potentials_.size());
    GPU_CHECK_KERNEL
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
    number_of_atoms,
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);
}

void Force::compute(Box& box, Atom& atom, const std::vector<Group>& group)
{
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
