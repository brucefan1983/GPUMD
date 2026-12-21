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
Run simulation according to the inputs in the run.in file.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "cohesive.cuh"
#include "force/force.cuh"
#include "force/single_potential.cuh"
#include "integrate/ensemble.cuh"
#include "integrate/integrate.cuh"
#include "integrate/spin/spin_ensemble.cuh"
#include "measure/measure.cuh"
#include "minimize/minimize.cuh"
#include "model/box.cuh"
#include "model/read_xyz.cuh"
#include "phonon/hessian.cuh"
#include "phonon/nep_hessian_command.cuh"
#include "replicate.cuh"
#include "run.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include "velocity.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

static bool supports_distributed_command(const std::vector<std::string>& tokens)
{
  const auto& key = tokens[0];
  if (key == "ensemble" && tokens.size() >= 2) {
    for (const char* name :
         {"nve",         "nvt_ber",       "nvt_bdp",        "nvt_nhc",     "nvt_lan",   "nvt_bao",
          "npt_ber",     "npt_scr",       "nvt_mttk",       "npt_mttk",    "nph_mttk",  "heat_lan",
          "heat_bdp",    "heat_nhc",      "heat_nhc_power", "heat_hybrid", "msst",      "nphug",
          "wall_piston", "wall_harmonic", "wall_mirror",    "ti",          "ti_spring", "ti_as",
          "ti_rs",       "ti_liquid",     "ti_nep",         "nvt_qtb",     "npt_qtb",   "ttm",
          "heat_ttm"}) {
      if (tokens[1] == name)
        return true;
    }
    return Spin_Ensemble::supports(tokens[1]);
  }
  if (key == "minimize" && tokens.size() >= 2)
    return tokens[1] == "sd" || tokens[1] == "fire" || tokens[1] == "spin_fire";
  for (const char* name :
       {"potential",
        "potential_mode",
        "dftd3",
        "kspace",
        "compute_dpdt",
        "add_mfield",
        "dump_cg",
        "compute_react_count",
        "enhanced_sampling",
        "plumed",
        "active",
        "dump_observer",
        "compute_extrapolation",
        "dump_dipole",
        "dump_polarizability",
        "compute_gkma",
        "compute_hnema",
        "velocity",
        "velocity_ramp",
        "correct_velocity",
        "ensemble",
        "fix",
        "move",
        "minimize",
        "run",
        "time_step",
        "change_box",
        "deform",
        "dump_thermo",
        "dump_restart",
        "dump_xyz",
        "dump_netcdf",
        "dump_shock_nemd",
        "compute",
        "compute_chunk",
        "compute_cmass",
        "compute_ic",
        "compute_dos",
        "compute_sdc",
        "compute_msd",
        "compute_hac",
        "compute_hnemd",
        "compute_hnemdec",
        "compute_shc",
        "compute_viscosity",
        "compute_rdf",
        "compute_adf",
        "compute_angular_rdf",
        "compute_sro",
        "compute_cna",
        "compute_orientorder",
        "compute_cluster",
        "compute_xrd",
        "add_force",
        "add_random_force",
        "add_spring",
        "add_indenter",
        "add_efield",
        "electron_stop"}) {
    if (key == name)
      return true;
  }
  return false;
}

static __global__ void gpu_find_largest_v2(
  int N, int number_of_rounds, double* g_vx, double* g_vy, double* g_vz, double* g_v2_max)
{
  int tid = threadIdx.x;
  __shared__ double s_data[1024];
  s_data[tid] = 0.0;
  for (int round = 0; round < number_of_rounds; ++round) {
    int n = round * 1024 + tid;
    if (n < N) {
      double vx = g_vx[n];
      double vy = g_vy[n];
      double vz = g_vz[n];
      double v2 = vx * vx + vy * vy + vz * vz;
      if (s_data[tid] < v2) {
        s_data[tid] = v2;
      }
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (s_data[tid] < s_data[tid + offset]) {
        s_data[tid] = s_data[tid + offset];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_v2_max[0] = s_data[0];
  }
}

__device__ double device_v2_max[1];

static void calculate_time_step(
  double max_distance_per_step,
  GPU_Vector<double>& velocity_per_atom,
  double initial_time_step,
  double& time_step,
  gpuStream_t stream = nullptr)
{
  if (max_distance_per_step <= 0.0) {
    return;
  }
  const int N = velocity_per_atom.size() / 3;
  double* gpu_v2_max;
  CHECK(gpuGetSymbolAddress((void**)&gpu_v2_max, device_v2_max));
  gpu_find_largest_v2<<<1, 1024, 0, stream>>>(
    N,
    (N - 1) / 1024 + 1,
    velocity_per_atom.data(),
    velocity_per_atom.data() + N,
    velocity_per_atom.data() + N * 2,
    gpu_v2_max);
  GPU_CHECK_KERNEL
  if (stream != nullptr) {
    CHECK(gpuStreamSynchronize(stream));
  }
  double cpu_v2_max[1] = {0.0};
  CHECK(gpuMemcpy(cpu_v2_max, gpu_v2_max, sizeof(double), gpuMemcpyDeviceToHost));
  double cpu_v_max = sqrt(cpu_v2_max[0]);
  double time_step_min = max_distance_per_step / cpu_v_max;

  if (time_step_min < initial_time_step) {
    time_step = time_step_min;
  } else {
    time_step = initial_time_step;
  }
}

static bool parse_initial_replicate(const RunInput& run_input, int replicate_size[3])
{
  for (const auto& line : run_input.lines()) {
    if (line.tokens.empty()) {
      continue;
    }
    if (line.tokens[0] != "replicate") {
      return false;
    }
    parse_replicate(line.tokens, replicate_size);
    return true;
  }
  return false;
}

static std::string single_gpu_reason(const RunInput& run_input, const Box& box)
{
#ifdef GPUMD_WPE_ENABLED
  return "WPE";
#else
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty() || tokens[0] == "replicate")
      continue;
    const auto& key = tokens[0];
    if (!supports_distributed_command(tokens)) {
      if ((key == "ensemble" || key == "minimize") && tokens.size() > 1)
        return key + " " + tokens[1];
      return key;
    }
    if (key == "potential" && tokens.size() >= 2) {
      const auto model = get_potential_model(get_compact_nep_filename(tokens[1]));
      if (!Force::supports_partitions(model))
        return "potential " + model;
    } else if (key == "active" || key == "dump_observer") {
      for (size_t i = key == "active" ? 6 : 5; i < tokens.size(); ++i) {
        const auto model = get_potential_model(tokens[i]);
        if (!Force::supports_partitions(model))
          return key + " model " + model;
      }
    } else if (key == "ensemble" && tokens.size() >= 2 && tokens[1] == "ti_nep") {
      for (size_t i = 2; i + 1 < tokens.size(); i += 2) {
        if (tokens[i] == "nep2") {
          const auto model = get_potential_model(tokens[i + 1]);
          if (!Force::supports_partitions(model))
            return "ti_nep model " + model;
        }
      }
    }
  }
  if (!box.pbc_x && !box.pbc_y && !box.pbc_z)
    return "no periodic direction";
  return {};
#endif
}

Run::Run(const RunInput& run_input, int partitions)
{
  print_line_1();
  printf("Started initializing positions and related parameters.\n");
  fflush(stdout);
  print_line_2();

  has_replicate_ = parse_initial_replicate(run_input, replicate_size_);

  initialize_position(run_input, has_velocity_in_xyz_, box_, group_, atom_);
  first_potential_filename_ = get_first_potential_filename(run_input);

  if (has_replicate_) {
    Replicate(replicate_size_, box_, atom_, group_);
  }

  if (atom_.number_of_atoms < 2) {
    PRINT_INPUT_ERROR("Number of atoms should >= 2.");
  }

  velocity_.initialize_cpu(has_velocity_in_xyz_, 300, atom_, false, 123);

  if (has_velocity_in_xyz_) {
    printf("Initialized velocities with data in model.xyz.\n");
  } else {
    printf("Initialized velocities with default T = 300 K.\n");
  }

  if (partitions > 1) {
    const auto reason = single_gpu_reason(run_input, box_);
    if (!reason.empty()) {
      printf("Using GPU 0 only: %s.\n", reason.c_str());
      partitions = 1;
    }
  }
  multigpu_.configure(partitions, atom_, group_, thermo_);
  force_.bind(multigpu_);

  print_line_1();
  printf("Finished initializing positions and related parameters.\n");
  fflush(stdout);
  print_line_2();

  execute_run_in(run_input);
}

void Run::execute_run_in(const RunInput& run_input)
{
  print_line_1();
  printf("Started executing the commands in run.in.\n");
  fflush(stdout);
  print_line_2();

  bool first_effective_command = true;
  for (const auto& line : run_input.lines()) {
    if (!line.tokens.empty()) {
      std::vector<std::string> tokens = line.tokens;
      if (tokens.size() >= 2 && tokens[0] == "potential") {
        tokens[1] = get_compact_nep_filename(tokens[1]);
#ifndef GPUMD_WPE_ENABLED
        if (
          tokens.size() == 3 &&
          Force::supports_partition_direction(get_potential_model(tokens[1]))) {
          multigpu_.set_direction(tokens[2]);
          tokens.resize(2);
        }
#endif
      }
      if (has_replicate_ && first_effective_command && tokens[0] == "replicate") {
        first_effective_command = false;
        continue;
      }
      first_effective_command = false;
      parse_one_keyword(tokens, run_input);
    }
  }

  force_.check_potential_mode();
  if (integrate_.has_ensemble()) {
    PRINT_INPUT_ERROR("The last ensemble is not followed by a run.");
  }

  print_line_1();
  printf("Finished executing the commands in run.in.\n");
  fflush(stdout);
  print_line_2();
}

void Run::compute_force()
{
  if (is_pimd(integrate_.get_type())) {
    for (int k = 0; k < integrate_.get_number_of_beads(); ++k) {
      force_.compute(
        atom_.number_of_atoms,
        box_,
        atom_.position_beads[k],
        atom_.type,
        group_,
        atom_.potential_beads[k],
        atom_.force_beads[k],
        atom_.virial_beads[k]);
    }
  } else {
    force_.compute(box_, atom_, group_);
  }
}

void Run::perform_a_run(const int number_of_steps)
{
  const bool adaptive_time_step = max_distance_per_step_ > 0.0;
  const auto type = integrate_.get_type();
  if (
    adaptive_time_step && (type == EnsembleType::MTTK || type == EnsembleType::NPT_QTB ||
                           type == EnsembleType::NPHUG || type == EnsembleType::MSST)) {
    PRINT_INPUT_ERROR("Adaptive time stepping is not supported by MTTK, NPT-QTB, NPHug, or MSST.");
  }
  if (
    adaptive_time_step &&
    (type == EnsembleType::NVT_QTB || type == EnsembleType::TI_AS || type == EnsembleType::TI_RS)) {
    PRINT_INPUT_ERROR("Adaptive time stepping is not supported by NVT-QTB, TI_AS, or TI_RS.");
  }
  force_.initialize_partitions(box_);
  multigpu_.prepare_images();
  integrate_.bind(multigpu_);
  measure_.bind(multigpu_);
  std::vector<double>().swap(initial_position_);
  std::vector<double>().swap(initial_velocity_);
  integrate_.initialize(time_step_, atom_, box_, group_);
  measure_.pre_run(
    number_of_steps, time_step_, adaptive_time_step, integrate_, group_, atom_, box_, force_);

  compute_force();
  multigpu_.update_unwrapped_position(box_);
  measure_.setup_force(time_step_, integrate_, group_, atom_, box_, force_);
  multigpu_.synchronize();

  const bool partition_streams =
    multigpu_.distributed() && integrate_.compute1_on_partition_streams();
  const bool thermo_ready = multigpu_.distributed() && integrate_.compute2_ends_with_thermo();
  double initial_time_step = time_step_;

  const auto time_begin = std::chrono::high_resolution_clock::now();

  for (int step = 0; step < number_of_steps; ++step) {

    velocity_.correct_velocity(step, group_, atom_, multigpu_);
    if (adaptive_time_step) {
      time_step_ = initial_time_step;
      for (int p = 0; p < multigpu_.number_of_partitions(); ++p) {
        auto& local = multigpu_.local_atom(p);
        if (!local.number_of_atoms)
          continue;
        gpu_detail::Device_Guard guard(multigpu_.device_id(p), multigpu_.distributed());
        double dt = initial_time_step;
        calculate_time_step(
          max_distance_per_step_,
          local.velocity_per_atom,
          initial_time_step,
          dt,
          multigpu_.stream(p));
        time_step_ = std::min(time_step_, dt);
      }
    }
    global_time_ += time_step_;

    integrate_.compute1(time_step_, step, number_of_steps, group_, box_, atom_, thermo_);

    if (!partition_streams)
      multigpu_.synchronize();
    measure_.post_integrate1(step, time_step_, integrate_, group_, atom_, box_, force_);

    force_.advance_temperature();

    measure_.pre_force(number_of_steps, step, time_step_, integrate_, group_, atom_, box_, force_);
    if (partition_streams)
      force_.compute_on_partition_streams(box_);
    else
      compute_force();

    multigpu_.update_unwrapped_position(box_);
    measure_.post_force(step, time_step_, integrate_, group_, atom_, box_, force_);

    integrate_.compute2(time_step_, step, number_of_steps, group_, box_, atom_, thermo_, force_);
    if (!thermo_ready)
      multigpu_.synchronize();
    multigpu_.check_box(box_);
    multigpu_.update_unwrapped_position(box_);

    measure_.end_of_step(
      number_of_steps, step, global_time_, integrate_, group_, atom_, box_, thermo_, force_);

    int base = (10 <= number_of_steps) ? (number_of_steps / 10) : 1;
    if (0 == (step + 1) % base) {
      printf("    %d steps completed.\n", step + 1);
      fflush(stdout);
    }
  }

  multigpu_.synchronize();
  print_line_1();
  const auto time_finish = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> time_used = time_finish - time_begin;

  printf("Time used for this run = %g second.\n", time_used.count());
  double run_speed = atom_.number_of_atoms * (number_of_steps * 1.0 / time_used.count());
  printf("Speed of this run = %g atom*step/second.\n", run_speed);
  print_line_2();

  measure_.post_run(number_of_steps, time_step_, integrate_, atom_, box_);

  integrate_.finalize(atom_, box_);
  velocity_.finalize();
  max_distance_per_step_ = 0.0;
}

void Run::parse_one_keyword(const std::vector<std::string>& tokens, const RunInput& run_input)
{
  if (tokens[0] == "replicate") {
    PRINT_INPUT_ERROR("replicate must be the first effective command.");
  }

  const int num_param = tokens.size();
  const int max_num_param = 32;
  if (num_param > max_num_param)
    PRINT_INPUT_ERROR("The number of parameters should be less than 32.\n");

#ifdef GPUMD_WPE_ENABLED
  force_.wpe_process_command(tokens, atom_.number_of_atoms);
#endif

  if (tokens[0] == "potential") {
    force_.parse_potential(tokens, box_, atom_, run_input);
  } else if (tokens[0] == "potential_mode") {
    force_.parse_potential_mode(tokens);
  } else if (tokens[0] == "minimize") {
    force_.check_potential_mode();
    force_.initialize_partitions(box_);
    if (atom_.has_spin && !initial_position_.empty()) {
      atom_.cpu_position_per_atom.swap(initial_position_);
      initial_position_.clear();
    }
    Minimize minimize;
    minimize.parse_minimize(
      tokens,
      integrate_.get_fixed_group(),
      integrate_.get_fixed_grouping_method(),
      force_,
      box_,
      atom_,
      group_);
  } else if (tokens[0] == "compute_phonon") {
    force_.check_potential_mode();
    Hessian hessian;
    hessian.parse(tokens);
    if (!has_replicate_) {
      PRINT_INPUT_ERROR("replicate keyword not found in run.in file.");
    }
    hessian.compute(force_, box_, atom_, group_, replicate_size_);
  } else if (tokens[0] == "compute_hessian") {
    force_.check_potential_mode();
    NEP_Hessian_Command hessian;
    hessian.parse(tokens);
    hessian.compute(force_, box_, atom_, first_potential_filename_, run_input);
  } else if (tokens[0] == "compute_cohesive") {
    force_.check_potential_mode();
    Cohesive cohesive;
    cohesive.parse(tokens, 0);
    cohesive.compute(box_, atom_, group_, force_);
  } else if (tokens[0] == "compute_elastic") {
    force_.check_potential_mode();
    Cohesive cohesive;
    cohesive.parse(tokens, 1);
    cohesive.compute(box_, atom_, group_, force_);
  } else if (tokens[0] == "change_box") {
    parse_change_box(tokens);
  } else if (tokens[0] == "velocity") {
    parse_velocity(tokens);
  } else if (tokens[0] == "velocity_ramp") {
    parse_velocity_ramp(tokens);
  } else if (tokens[0] == "ensemble") {
    integrate_.parse_ensemble(tokens, atom_, box_, group_, force_, run_input);
  } else if (tokens[0] == "time_step") {
    parse_time_step(tokens);
  } else if (tokens[0] == "correct_velocity") {
    parse_correct_velocity(tokens, group_);
  } else if (tokens[0] == "fix") {
    integrate_.parse_fix(tokens, group_);
  } else if (tokens[0] == "move") {
    integrate_.parse_move(tokens, group_);
  } else if (tokens[0] == "kspace") {
    if (has_seen_kspace_command_) {
      PRINT_INPUT_ERROR("kspace can only appear once.");
    }
    has_seen_kspace_command_ = true;
  } else if (tokens[0] == "dftd3") {
    if (has_seen_dftd3_command_) {
      PRINT_INPUT_ERROR("dftd3 can only appear once.");
    }
    has_seen_dftd3_command_ = true;
  } else if (tokens[0] == "run") {
    force_.check_potential_mode();
    parse_run(tokens);
  } else if (!measure_.parse_action(
               tokens,
               integrate_,
               group_,
               atom_,
               box_,
               first_potential_filename_,
               run_input,
               force_)) {
    PRINT_KEYWORD_ERROR(tokens[0].c_str());
  }
}

void Run::parse_velocity(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  double initial_temperature;
  int seed = 0;
  bool use_seed = false;
  if (!(num_param == 2 || num_param == 4)) {
    PRINT_INPUT_ERROR("velocity should have 1 or 3 parameters.\n");
  }

  if (!is_valid_real(tokens[1], &initial_temperature)) {
    PRINT_INPUT_ERROR("initial temperature should be a real number.\n");
  }
  if (initial_temperature <= 0.0) {
    PRINT_INPUT_ERROR("initial temperature should be a positive number.\n");
  }

  if (num_param == 4) {
    if (tokens[2] != "seed") {
      PRINT_INPUT_ERROR("The second parameter for velocity should be 'seed'.\n");
    }
    use_seed = true;
    if (!is_valid_int(tokens[3], &seed) || seed <= 0) {
      PRINT_INPUT_ERROR("seed should be a positive integer.\n");
    }
  }

  if (!initial_position_.empty())
    initial_position_.swap(atom_.cpu_position_per_atom);
  if (!initial_velocity_.empty())
    atom_.cpu_velocity_per_atom = initial_velocity_;
  velocity_.initialize_cpu(has_velocity_in_xyz_, initial_temperature, atom_, use_seed, seed);
  if (!initial_position_.empty())
    initial_position_.swap(atom_.cpu_position_per_atom);
  if (!multigpu_.distributed() || multigpu_.initialized())
    multigpu_.scatter(&Atom::velocity_per_atom, atom_.cpu_velocity_per_atom);
  if (!has_velocity_in_xyz_) {
    printf("Initialized velocities with input T = %g K.\n", initial_temperature);
  }
}

void Run::parse_velocity_ramp(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 7 && num_param != 10) {
    PRINT_INPUT_ERROR("velocity_ramp should have 6 or 9 parameters.");
  }

  const int vdim = tokens[1] == "vx" ? 0 : tokens[1] == "vy" ? 1 : tokens[1] == "vz" ? 2 : -1;
  if (vdim < 0) {
    PRINT_INPUT_ERROR("velocity_ramp velocity component should be vx, vy, or vz.");
  }
  const int dim = tokens[4] == "x" ? 0 : tokens[4] == "y" ? 1 : tokens[4] == "z" ? 2 : -1;
  if (dim < 0) {
    PRINT_INPUT_ERROR("velocity_ramp coordinate direction should be x, y, or z.");
  }

  double vlo, vhi, clo, chi;
  if (
    !is_valid_real(tokens[2], &vlo) || !is_valid_real(tokens[3], &vhi) ||
    !std::isfinite(vlo * TIME_UNIT_CONVERSION) || !std::isfinite(vhi * TIME_UNIT_CONVERSION)) {
    PRINT_INPUT_ERROR("velocity_ramp endpoint velocities should be finite real numbers.");
  }
  if (
    !is_valid_real(tokens[5], &clo) || !is_valid_real(tokens[6], &chi) || !std::isfinite(clo) ||
    !std::isfinite(chi) || !std::isfinite(chi - clo) || chi <= clo) {
    PRINT_INPUT_ERROR("velocity_ramp requires finite coordinates with chi > clo and finite width.");
  }

  const Group* selected_group = nullptr;
  int group_label = -1;
  int grouping_method = -1;
  if (num_param == 10) {
    if (tokens[7] != "group") {
      PRINT_INPUT_ERROR("velocity_ramp optional arguments should start with group.");
    }
    if (
      !is_valid_int(tokens[8], &grouping_method) || grouping_method < 0 ||
      grouping_method >= static_cast<int>(group_.size())) {
      PRINT_INPUT_ERROR("velocity_ramp grouping method is out of range.");
    }
    selected_group = &group_[grouping_method];
    if (
      !is_valid_int(tokens[9], &group_label) || group_label < 0 ||
      group_label >= selected_group->number) {
      PRINT_INPUT_ERROR("velocity_ramp group label is out of range.");
    }
  }

  printf("Add a linear velocity ramp once.\n");
  printf("    %s from %g to %g A/fs.\n", tokens[1].c_str(), vlo, vhi);
  printf("    %s from %g to %g A.\n", tokens[4].c_str(), clo, chi);
  if (selected_group != nullptr) {
    printf("    for group %d in grouping method %d.\n", group_label, grouping_method);
  } else {
    printf("    for the whole system.\n");
  }

  if (multigpu_.distributed() && !multigpu_.initialized()) {
    if (has_velocity_in_xyz_ && initial_velocity_.empty())
      initial_velocity_ = atom_.cpu_velocity_per_atom;
    const int n = atom_.number_of_atoms;
    for (int i = 0; i < n; ++i) {
      if (selected_group && selected_group->cpu_label[i] != group_label)
        continue;
      const double r = atom_.cpu_position_per_atom[i + dim * n];
      const double fraction = std::min(1.0, std::max(0.0, (r - clo) / (chi - clo)));
      atom_.cpu_velocity_per_atom[i + vdim * n] +=
        ((1.0 - fraction) * vlo + fraction * vhi) * TIME_UNIT_CONVERSION;
    }
    return;
  }
  for (int p = 0; p < multigpu_.number_of_partitions(); ++p) {
    gpu_detail::Device_Guard guard(multigpu_.device_id(p), multigpu_.distributed());
    velocity_.apply_ramp(
      vdim,
      vlo * TIME_UNIT_CONVERSION,
      vhi * TIME_UNIT_CONVERSION,
      dim,
      clo,
      chi,
      selected_group ? &multigpu_.local_group(p)[grouping_method] : nullptr,
      group_label,
      multigpu_.local_atom(p));
  }
  multigpu_.synchronize();
}

void Run::parse_correct_velocity(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  printf("Correct linear and angular momenta.\n");

  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("correct_velocity should have 1 or 2 parameters.\n");
  }
  if (!is_valid_int(tokens[1], &velocity_.velocity_correction_interval)) {
    PRINT_INPUT_ERROR("velocity correction interval should be an integer.\n");
  }
  if (velocity_.velocity_correction_interval < 10) {
    PRINT_INPUT_ERROR("velocity correction interval should >= 10.\n");
  }

  printf("    every %d steps.\n", velocity_.velocity_correction_interval);

  if (num_param == 3) {
    if (!is_valid_int(tokens[2], &velocity_.velocity_correction_group_method)) {
      PRINT_INPUT_ERROR("velocity correction group method should be an integer.\n");
    }
    if (velocity_.velocity_correction_group_method < 0) {
      PRINT_INPUT_ERROR("grouping method should >= 0.\n");
    }
    if (static_cast<size_t>(velocity_.velocity_correction_group_method) >= group.size()) {
      PRINT_INPUT_ERROR("grouping method should < maximum number of grouping methods.\n");
    }
  }

  if (velocity_.velocity_correction_group_method < 0) {
    printf("    for the whole system.\n");
  } else {
    printf(
      "    for individual groups in group method %d.\n",
      velocity_.velocity_correction_group_method);
  }

  velocity_.do_velocity_correction = true;
}

void Run::parse_time_step(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("time_step should have 1 or 2 parameters.\n");
  }
  if (!is_valid_real(tokens[1], &time_step_)) {
    PRINT_INPUT_ERROR("time_step should be a real number.\n");
  }
  printf("Time step for this run is %g fs.\n", time_step_);
  time_step_ /= TIME_UNIT_CONVERSION;
  max_distance_per_step_ = 0.0;
  if (num_param == 3) {
    if (!is_valid_real(tokens[2], &max_distance_per_step_)) {
      PRINT_INPUT_ERROR("max distance per step should be a real number.\n");
    }
    if (max_distance_per_step_ <= 0.0) {
      PRINT_INPUT_ERROR("max distance per step should > 0.\n");
    }
    printf("    max distance per step = %g A.\n", max_distance_per_step_);
  }
}

void Run::parse_run(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  int number_of_steps;
  if (num_param != 2) {
    PRINT_INPUT_ERROR("run should have 1 parameter.\n");
  }
  if (!is_valid_int(tokens[1], &number_of_steps)) {
    PRINT_INPUT_ERROR("number of steps should be an integer.\n");
  }
  if (number_of_steps <= 0) {
    PRINT_INPUT_ERROR("number of steps should be positive.\n");
  }
  if (!integrate_.has_ensemble()) {
    PRINT_INPUT_ERROR("An ensemble must be specified before each run.");
  }
  printf("Run %d steps.\n", number_of_steps);
  // set target temperature for temperature-dependent NEP
  force_.set_temperature_range(
    integrate_.get_temperature1(), integrate_.get_temperature2(), number_of_steps);

  perform_a_run(number_of_steps);
}

static __global__ void gpu_deform_atom(
  int N,
  double mu0,
  double mu1,
  double mu2,
  double mu3,
  double mu4,
  double mu5,
  double mu6,
  double mu7,
  double mu8,
  double* g_x,
  double* g_y,
  double* g_z)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    double x_old = g_x[i];
    double y_old = g_y[i];
    double z_old = g_z[i];
    g_x[i] = mu0 * x_old + mu1 * y_old + mu2 * z_old;
    g_y[i] = mu3 * x_old + mu4 * y_old + mu5 * z_old;
    g_z[i] = mu6 * x_old + mu7 * y_old + mu8 * z_old;
  }
}

void Run::parse_change_box(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 4 && num_param != 7) {
    PRINT_INPUT_ERROR("change_box can only have 1 or 3 or 6 parameters\n.");
  }

  if (atom_.number_of_beads > 0) {
    PRINT_INPUT_ERROR("change_box is not supported while PIMD bead coordinates exist.");
  }

  double deformation_matrix[3][3] = {0.0};

  if (!is_valid_real(tokens[1], &deformation_matrix[0][0])) {
    PRINT_INPUT_ERROR("box change parameter in xx should be a number.");
  }
  deformation_matrix[1][1] = deformation_matrix[2][2] = deformation_matrix[0][0];

  if (num_param >= 4) {
    if (!is_valid_real(tokens[2], &deformation_matrix[1][1])) {
      PRINT_INPUT_ERROR("box change parameter in yy should be a number.");
    }
    if (!is_valid_real(tokens[3], &deformation_matrix[2][2])) {
      PRINT_INPUT_ERROR("box change parameter in zz should be a number.");
    }
  }

  if (num_param == 7) {
    if (!is_valid_real(tokens[4], &deformation_matrix[1][2])) {
      PRINT_INPUT_ERROR("box change parameter in yz should be a number.");
    }
    if (!is_valid_real(tokens[5], &deformation_matrix[0][2])) {
      PRINT_INPUT_ERROR("box change parameter in xz should be a number.");
    }
    if (!is_valid_real(tokens[6], &deformation_matrix[0][1])) {
      PRINT_INPUT_ERROR("box change parameter in xy should be a number.");
    }
    deformation_matrix[1][0] = deformation_matrix[0][1];
    deformation_matrix[2][0] = deformation_matrix[0][2];
    deformation_matrix[2][1] = deformation_matrix[1][2];
  }

  printf("Change box:\n");
  printf("    in xx by %g A.\n", deformation_matrix[0][0]);
  printf("    in yy by %g A.\n", deformation_matrix[1][1]);
  printf("    in zz by %g A.\n", deformation_matrix[2][2]);
  printf("    in yz and zy by strain %g.\n", deformation_matrix[1][2]);
  printf("    in xz and zx by strain %g.\n", deformation_matrix[0][2]);
  printf("    in xy and yx by strain %g.\n", deformation_matrix[0][1]);

  for (int d = 0; d < 3; ++d) {
    const double delta = deformation_matrix[d][d];
    const double diagonal = box_.cpu_h[d * 3 + d];
    if (delta == 0.0) {
      deformation_matrix[d][d] = 1.0;
    } else {
      if (diagonal == 0.0) {
        PRINT_INPUT_ERROR(
          "change_box cannot apply a nonzero increment to a zero diagonal box component.");
      }
      deformation_matrix[d][d] = (diagonal + delta) / diagonal;
      if (!std::isfinite(deformation_matrix[d][d])) {
        PRINT_INPUT_ERROR("change_box deformation matrix must be finite.");
      }
    }
  }

  printf("    Deformation matrix =\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", deformation_matrix[d1][d2]);
    }
    printf("\n");
  }

  printf("    Original box h = [a, b, c] is\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", box_.cpu_h[d1 * 3 + d2]);
    }
    printf("\n");
  }

  Box new_box = box_;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double tmp = 0.0;
      for (int k = 0; k < 3; ++k) {
        tmp += deformation_matrix[r][k] * box_.cpu_h[k * 3 + c];
      }
      new_box.cpu_h[r * 3 + c] = tmp;
    }
  }
  const double volume = new_box.get_volume();
  if (!std::isfinite(volume) || volume == 0.0) {
    PRINT_INPUT_ERROR("change_box cell volume must be finite and nonzero.");
  }
  new_box.get_inverse();
  for (int n = 9; n < 18; ++n) {
    if (!std::isfinite(new_box.cpu_h[n])) {
      PRINT_INPUT_ERROR("change_box inverse cell matrix must be finite.");
    }
  }
  box_ = new_box;

  if (multigpu_.distributed() && !multigpu_.initialized()) {
    auto& x = atom_.cpu_position_per_atom;
    if (!has_velocity_in_xyz_ && initial_position_.empty())
      initial_position_ = x;
    const int n = atom_.number_of_atoms;
    for (int i = 0; i < n; ++i) {
      double old[3] = {x[i], x[i + n], x[i + 2 * n]};
      for (int d = 0; d < 3; ++d)
        x[i + d * n] = deformation_matrix[d][0] * old[0] + deformation_matrix[d][1] * old[1] +
                       deformation_matrix[d][2] * old[2];
    }
  } else {
    multigpu_.check_box(box_);
    for (int p = 0; p < multigpu_.number_of_partitions(); ++p) {
      auto& local = multigpu_.local_atom(p);
      if (!local.number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(multigpu_.device_id(p), multigpu_.distributed());
      const int number_of_atoms = local.number_of_atoms;
      gpu_deform_atom<<<(number_of_atoms - 1) / 128 + 1, 128, 0, multigpu_.stream(p)>>>(
        number_of_atoms,
        deformation_matrix[0][0],
        deformation_matrix[0][1],
        deformation_matrix[0][2],
        deformation_matrix[1][0],
        deformation_matrix[1][1],
        deformation_matrix[1][2],
        deformation_matrix[2][0],
        deformation_matrix[2][1],
        deformation_matrix[2][2],
        local.position_per_atom.data(),
        local.position_per_atom.data() + number_of_atoms,
        local.position_per_atom.data() + number_of_atoms * 2);
      GPU_CHECK_KERNEL
    }
    multigpu_.synchronize();
  }

  printf("    Changed box h = [a, b, c] is\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", box_.cpu_h[d1 * 3 + d2]);
    }
    printf("\n");
  }
}
