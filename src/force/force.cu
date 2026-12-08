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
#include "force/nep/nep_multigpu.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/reaxff/reaxff.cuh"
#include "force/sw/sw.cuh"
#include "force/tersoff/tersoff1988.cuh"
#include "force/tersoff/tersoff1989.cuh"
#include "force/tersoff/tersoff_mini.cuh"
#include "nep_charge_vdw/nep_charge_vdw.cuh"
#include "nep_spin/runtime.cuh"
#include "potential.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_file.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <cstring>
#include <fstream>
#include <vector>

Force::Force(void) {}

Force::~Force() = default;

std::unique_ptr<Potential> Force::create_potential(
  const std::vector<std::string>& tokens,
  FILE* fid_potential,
  char* potential_name,
  const int num_types,
  const Box& box,
  Atom& atom,
  const RunInput& run_input,
  bool& is_nep)
{
  const int num_param = tokens.size();
  const int number_of_atoms = atom.number_of_atoms;
  std::unique_ptr<Potential> potential;

  if (strcmp(potential_name, "tersoff_1989") == 0) {
    potential.reset(new Tersoff1989(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "tersoff_1988") == 0) {
    potential.reset(new Tersoff1988(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "tersoff_mini") == 0) {
    potential.reset(new Tersoff_mini(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "sw") == 0) {
    potential.reset(new SW(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam_zhou_2004") == 0) {
    potential.reset(new EAM(fid_potential, potential_name, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam_dai_2006") == 0) {
    potential.reset(new EAM(fid_potential, potential_name, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam/alloy") == 0) {
    int max_neigh = 400;
    if (num_param == 3) {
      if (!is_valid_int(tokens[2], &max_neigh) || max_neigh <= 0 || max_neigh > 1024) {
        PRINT_INPUT_ERROR("max_neighbor for eam/alloy must be a positive integer in (0, 1024].");
      }
    }
    potential.reset(new EAMAlloy(tokens[1].c_str(), number_of_atoms, max_neigh));
  } else if (strcmp(potential_name, "adp") == 0) {
    potential.reset(new ADP(tokens[1].c_str(), number_of_atoms));
  } else if (strcmp(potential_name, "meam") == 0) {
    if (num_param != 2) {
      PRINT_INPUT_ERROR("MEAM expects only the potential descriptor filename.");
    }
    potential = std::make_unique<MEAM>(tokens[1].c_str(), num_types);
  } else if (strcmp(potential_name, "fcp") == 0) {
    potential.reset(new FCP(fid_potential, num_types, number_of_atoms, box));
    is_fcp = true;
  } else if (strcmp(potential_name, "nep_vdw") == 0 || strcmp(potential_name, "qnep3_vdw") == 0) {
    potential.reset(new NEP_Charge_VDW(tokens[1].c_str(), number_of_atoms, run_input));
    is_nep = true;
  } else if (strcmp(potential_name, "nep_spin") == 0) {
    if (!potentials.empty()) {
      PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
    }
    spin_runtime_.reset(new Spin_Runtime(run_input));
    potential = spin_runtime_->create_potential(tokens, number_of_atoms);
    is_nep = true;
  } else if (
    strcmp(potential_name, "qnep1") == 0 || strcmp(potential_name, "qnep2") == 0 ||
    strcmp(potential_name, "qnep3") == 0) {
    potential.reset(new NEP_Charge(tokens[1].c_str(), number_of_atoms, run_input));
    is_nep = true;
  } else if (strcmp(potential_name, "nep") == 0 || strcmp(potential_name, "nep_temperature") == 0) {
    int num_gpus;
    CHECK(gpuGetDeviceCount(&num_gpus));
#ifdef ZHEYONG
    num_gpus = 3;
#endif
    if (num_gpus == 1) {
      potential.reset(new NEP(tokens[1].c_str(), number_of_atoms, run_input));
    } else {
      int partition_direction = -1;
      if (num_param == 3) {
        if (tokens[2] == "x") {
          partition_direction = 0;
        } else if (tokens[2] == "y") {
          partition_direction = 1;
        } else if (tokens[2] == "z") {
          partition_direction = 2;
        } else {
          PRINT_INPUT_ERROR("partition direction for multi-GPU NEP can only be x or y or z.\n");
        }
      }
      potential.reset(new NEP_MULTIGPU(
        num_gpus, tokens[1].c_str(), number_of_atoms, partition_direction, run_input));
    }
    is_nep = true;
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
    if (num_param != 3) {
      PRINT_INPUT_ERROR("The molecular potential requires a force-field file and a topology file.");
    }
    potential.reset(new Molecular(tokens[1].c_str(), tokens[2].c_str(), atom));
  } else if (strcmp(potential_name, "lj") == 0) {
    potential.reset(new LJ(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "reaxff") == 0) {
    if (num_param != 2) {
      PRINT_INPUT_ERROR("ReaxFF requires exactly one potential file.\n");
    }
    potential.reset(new ReaxFF(fid_potential, num_types, atom, tokens[1], run_input));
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
  const int number_of_atoms = atom.number_of_atoms;
#ifdef GPUMD_WPE_ENABLED
  if (tokens.size() != 2u) {
    PRINT_INPUT_ERROR("Wisevolve Potential Engine integration supports exactly one potential file "
                      "and no additional potential parameters.\n");
  }
  if (!potentials.empty()) {
    PRINT_INPUT_ERROR("Wisevolve Potential Engine integration supports exactly one potential. Use "
                      "standard GPUMD for multiple potentials.\n");
  }
  (void)box;
  (void)run_input;
  std::unique_ptr<Potential> wpe_potential(new WpePotential(tokens[1].c_str(), number_of_atoms));
  wpe_potential->N1 = 0;
  wpe_potential->N2 = number_of_atoms;
  potentials.push_back(std::move(wpe_potential));
  return;
#else
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("potential should have 1 or 2 parameters.\n");
  }

  if (get_atom_symbols(tokens[1]) != atom.type_symbols) {
    PRINT_INPUT_ERROR(("The atomic species and/or the order of the species are not consistent "
                       "between the multiple potentials: " +
                       tokens[1])
                        .c_str());
  }

  FILE* fid_potential = my_fopen(tokens[1].c_str(), "r");
  char potential_name[100];
  int count = fscanf(fid_potential, "%99s", potential_name);
  if (count != 1) {
    PRINT_INPUT_ERROR("reading error for potential file.");
  }
  int num_types = get_number_of_types(fid_potential);
  if (NEP_File::is_nep_header(potential_name)) {
    std::ifstream input(tokens[1]);
    std::string model;
    std::string error;
    if (!NEP_File::read_model_name(input, model, error)) {
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (model.size() >= sizeof(potential_name)) {
      PRINT_INPUT_ERROR("NEP model name is too long.");
    }
    std::strcpy(potential_name, model.c_str());
  }
  bool is_nep = false;
  std::unique_ptr<Potential> potential = create_potential(
    tokens, fid_potential, potential_name, num_types, box, atom, run_input, is_nep);

  fclose(fid_potential);

  potential->N1 = 0;
  potential->N2 = number_of_atoms;

  if (potentials.empty()) {
    is_short_range_nep_ = strcmp(potential_name, "nep") == 0 && !run_input.contains("dftd3");
  }

  potentials.push_back(std::move(potential));
  if (spin_runtime_ && potentials.size() != 1) {
    PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
  }
  if (spin_runtime_) {
    spin_runtime_->initialize(atom);
  }
  has_non_nep = has_non_nep || !is_nep;
  if (potentials.size() > 1 && has_non_nep) {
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
    gpumd_wpe_activate_stage(potentials, stage);
}
#endif

int Force::get_number_of_types(FILE* fid_potential)
{
  int num_of_types;
  int count = fscanf(fid_potential, "%d", &num_of_types);
  PRINT_SCANF_ERROR(count, 1, "Reading error for number of types.");
  return num_of_types;
}

static __global__ void initialize_properties(
  int N, double* g_fx, double* g_fy, double* g_fz, double* g_pe, double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_fx[n1] = 0.0;
    g_fy[n1] = 0.0;
    g_fz[n1] = 0.0;
    g_pe[n1] = 0.0;
    g_virial[n1 + 0 * N] = 0.0;
    g_virial[n1 + 1 * N] = 0.0;
    g_virial[n1 + 2 * N] = 0.0;
    g_virial[n1 + 3 * N] = 0.0;
    g_virial[n1 + 4 * N] = 0.0;
    g_virial[n1 + 5 * N] = 0.0;
    g_virial[n1 + 6 * N] = 0.0;
    g_virial[n1 + 7 * N] = 0.0;
    g_virial[n1 + 8 * N] = 0.0;
  }
}

void Force::finalize() { multiple_potentials_mode_ = "observe"; }

static __device__ bool wrap_fractional(double& s, int periodic, int* image, int index)
{
  if (!periodic) {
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

void Force::set_multiple_potentials_mode(std::string mode) { multiple_potentials_mode_ = mode; }

void Force::set_temperature_range(
  const double temperature1, const double temperature2, const int number_of_steps)
{
  temperature = temperature1;
  delta_T = (temperature2 - temperature1) / number_of_steps;
}

void Force::advance_temperature() { temperature += delta_T; }

int Force::get_number_of_potentials() const { return potentials.size(); }

Potential& Force::get_potential(const int index) { return *potentials[index]; }

static void clear_properties(
  const int number_of_atoms,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + number_of_atoms * 2,
    potential_per_atom.data(),
    virial_per_atom.data());
  GPU_CHECK_KERNEL
}

static void check_force_array_sizes(
  const int number_of_atoms,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& potential,
  const GPU_Vector<double>& force,
  const GPU_Vector<double>& virial)
{
  const auto N = static_cast<size_t>(number_of_atoms);
  if (
    number_of_atoms <= 0 || type.size() != N || position.size() != 3 * N || potential.size() != N ||
    force.size() != 3 * N || virial.size() != 9 * N) {
    PRINT_INPUT_ERROR("Force input and output arrays must match the current atom count.");
  }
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
  if (!is_fcp) {
    double* position = position_per_atom.data();
    gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms, box, position, position, position_image);
  }
  clear_properties(number_of_atoms, potential_per_atom, force_per_atom, virial_per_atom);
}

const GPU_Vector<double>& Force::prepare_observer_positions(Box& box, const Atom& atom)
{
  if (is_fcp) {
    return atom.position_per_atom;
  }

  if (observer_positions_.size() != atom.position_per_atom.size()) {
    observer_positions_.resize(atom.position_per_atom.size());
  }
  const int number_of_atoms = atom.number_of_atoms;
  gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms, box, atom.position_per_atom.data(), observer_positions_.data(), nullptr);
  GPU_CHECK_KERNEL
  return observer_positions_;
}

void Force::compute_single_potential(
  const int number_of_atoms,
  Potential& potential,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  const GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  if (3 == potential.nep_model_type) {
    potential.compute(
      number_of_atoms,
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else if (1 == potential.ilp_flag) {
    potential.compute_ilp(
      number_of_atoms,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom,
      group);
  } else {
    potential.compute(
      number_of_atoms,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  }
}

void Force::compute_observer_potential(
  const int potential_index,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  const Atom& atom,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int number_of_atoms = atom.number_of_atoms;
  check_force_array_sizes(
    number_of_atoms,
    atom.type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);
  clear_properties(number_of_atoms, potential_per_atom, force_per_atom, virial_per_atom);
  compute_single_potential(
    number_of_atoms,
    *potentials[potential_index],
    box,
    position_per_atom,
    atom.type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);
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
  if (multiple_potentials_mode_.compare("observe") == 0) {
    // If observing, calculate using main potential only
    compute_single_potential(
      number_of_atoms,
      *potentials[0],
      box,
      position_per_atom,
      type,
      group,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else if (multiple_potentials_mode_.compare("average") == 0) {
    // Calculate average potential, force and virial per atom.
    for (int i = 0; i < potentials.size(); i++) {
      // potential->compute automatically adds the properties
      compute_single_potential(
        number_of_atoms,
        *potentials[i],
        box,
        position_per_atom,
        type,
        group,
        potential_per_atom,
        force_per_atom,
        virial_per_atom);
    }
    // Compute average and copy properties back into original vectors.
    gpu_average_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      potential_per_atom.data(),
      force_per_atom.data(),
      virial_per_atom.data(),
      (double)potentials.size());
    GPU_CHECK_KERNEL
  } else {
    PRINT_INPUT_ERROR("Invalid mode for multiple potentials.\n");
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
  GPU_Vector<double>& virial_per_atom)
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
    nullptr);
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

void Force::compute(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& velocity_per_atom,
  GPU_Vector<double>& mass_per_atom,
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
  int* position_image = atom.position_image.size() > 0 ? atom.position_image.data() : nullptr;
  if (!spin_runtime_) {
    compute(
      atom.number_of_atoms,
      box,
      atom.position_per_atom,
      atom.type,
      group,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      atom.velocity_per_atom,
      atom.mass,
      position_image);
    return;
  }

  if (potentials.size() != 1) {
    PRINT_INPUT_ERROR("Spin-aware force dispatch requires one NEP_Spin potential.");
  }
  const int number_of_atoms = atom.number_of_atoms;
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
  spin_runtime_->compute(*potentials[0], box, atom);
}
