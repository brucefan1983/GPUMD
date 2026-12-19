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
Interface to the PLUMED plugin: https://www.plumed.org

Major contributors:
  Jintu Zhang: Initial implementation.
  Zheyong Fan: Corrected biased dynamics and pressure.
  Pengchao Zhang: Whole-path PIMD biasing support.
------------------------------------------------------------------------------*/

#ifdef USE_PLUMED

#include "plumed.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>

#define E_C 1.602176634E-19 // Elementary charge
#define N_A 6.0221367E23    // Avogadro constant

const double ENERGY_UNIT_CONVERSION = N_A * E_C / 1000; // from eV to kJ/mol

static __global__ void gpu_add_plumed_virial(
  const int N,
  const int total,
  const double vxx,
  const double vyy,
  const double vzz,
  const double vxy,
  const double vxz,
  const double vyz,
  const double vyx,
  const double vzx,
  const double vzy,
  double* g_sxx,
  double* g_syy,
  double* g_szz,
  double* g_sxy,
  double* g_sxz,
  double* g_syz,
  double* g_syx,
  double* g_szx,
  double* g_szy)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const double inv_N = 1.0 / total;
    g_sxx[i] += vxx * inv_N;
    g_syy[i] += vyy * inv_N;
    g_szz[i] += vzz * inv_N;
    g_sxy[i] += vxy * inv_N;
    g_sxz[i] += vxz * inv_N;
    g_syz[i] += vyz * inv_N;
    g_syx[i] += vyx * inv_N;
    g_szx[i] += vzx * inv_N;
    g_szy[i] += vzy * inv_N;
  }
}

void PLUMED::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  n_atom_ = atom.number_of_atoms;
  if (uses_path_bias()) {
    prepare_path(integrate, atom, box);
  }
  cpu_b_vector_ = std::vector<double>(9);
  cpu_v_vector_ = std::vector<double>(9);
  if (uses_path_bias()) {
    cpu_m_vector_ = std::vector<double>(n_atom_);
    for (int i = 0; i < n_atom_; ++i) {
      cpu_m_vector_[i] = atom.cpu_mass[i % physical_atoms_];
    }
  } else {
    cpu_m_vector_ = std::vector<double>(3 * n_atom_);
    memcpy(cpu_m_vector_.data(), atom.cpu_mass.data(), n_atom_ * sizeof(double));
  }
  cpu_f_vector_ = std::vector<double>(3 * n_atom_);
  cpu_q_vector_ = std::vector<double>(3 * n_atom_);

  temperature_ramp_ = uses_path_bias() && integrate.get_type() == EnsembleType::PIMD &&
                      integrate.get_temperature1() != integrate.get_temperature2();
  const double init_temperature =
    uses_path_bias() ? integrate.get_temperature2() : integrate.get_temperature();
  init(time_step, init_temperature);
}

PLUMED::PLUMED(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "plumed";
}

void PLUMED::parse(const std::vector<std::string>& tokens)
{
  use_plumed = 1;
  if (!plumed_installed()) {
    PRINT_INPUT_ERROR("PLUMED not installed!\n");
  }
  const size_t num_tokens = tokens.size();
  if (num_tokens != 4) {
    if ((num_tokens != 6 && num_tokens != 8) || tokens[4] != "path_integral") {
      PRINT_INPUT_ERROR("Expected plumed <file> <interval> <restart> [path_integral <mode>].");
    }
    if (tokens[5] == "coordinate_mean" && num_tokens == 6) {
      path_mode_ = PathMode::coordinate_mean;
      contraction_ = 0.0;
    } else if (tokens[5] == "cv_mean") {
      path_mode_ = PathMode::cv_mean;
      contraction_ = 1.0;
      if (
        num_tokens == 8 &&
        (tokens[6] != "path_contraction" || !is_valid_real(tokens[7], &contraction_) ||
         !std::isfinite(contraction_) || contraction_ < 0.0 || contraction_ > 1.0)) {
        PRINT_INPUT_ERROR("path_contraction must be a finite number in [0,1].");
      }
    } else {
      PRINT_INPUT_ERROR("Expected coordinate_mean or cv_mean with optional path_contraction.");
    }
  }
  input_file_ = tokens[1];
  output_file_ = input_file_ + ".out";
  if (!is_valid_int(tokens[2], &interval)) {
    PRINT_INPUT_ERROR("plumed invoke interval should be an integer.");
  }
  if (interval <= 0) {
    PRINT_INPUT_ERROR("plumed invoke interval should > 0.");
  }
  if (!is_valid_int(tokens[3], &restart_)) {
    PRINT_INPUT_ERROR("plumed restart parameter should be 0 or 1.");
  }
  printf("Use PLUMED for this run.\n");
  printf("    input  file: '%s'.\n", input_file_.c_str());
  printf("    output file: '%s'.\n", output_file_.c_str());
  printf("    invoke freq: every %d steps.\n", interval);
  if (path_mode_ == PathMode::coordinate_mean) {
    printf("    path mode  : coordinate_mean.\n");
  } else if (path_mode_ == PathMode::cv_mean) {
    printf("    path mode  : cv_mean (path_contraction = %g).\n", contraction_);
  }
  if (restart_) {
    printf("    will restart calculations from old files.\n");
  }
}

void PLUMED::init(const double ts, const double T)
{
  step = 0;
  time_step_ = ts;

  const char* engine_name = "GPUMD";                    // my name
  const double KbT = K_B * T;                           // eV
  const double time_unit = TIME_UNIT_CONVERSION / 1000; // natural -> ps
  const double mass_unit = 1.0;                         // amu. -> amu.
  const double energy_unit = ENERGY_UNIT_CONVERSION;    // ev -> kJ/mol
  const double length_unit = 0.1;                       // Ang -> nm
  const double charge_unit = 1.0;                       // e -> e

  plumed_main_ = plumed_create();
  if (!uses_path_bias()) {
    plumed_cmd(plumed_main_, "setKbT", &KbT);
  }
  plumed_cmd(plumed_main_, "setMDEngine", engine_name);
  plumed_cmd(plumed_main_, "setMDTimeUnits", &time_unit);
  plumed_cmd(plumed_main_, "setMDMassUnits", &mass_unit);
  plumed_cmd(plumed_main_, "setMDEnergyUnits", &energy_unit);
  plumed_cmd(plumed_main_, "setMDLengthUnits", &length_unit);
  plumed_cmd(plumed_main_, "setMDChargeUnits", &charge_unit);
  // PLUMED thermal actions initialize once. During a temperature ramp they
  // require an explicit reference TEMP in the PLUMED input.
  if (uses_path_bias() && !temperature_ramp_) {
    plumed_cmd(plumed_main_, "setKbT", &KbT);
  }
  plumed_cmd(plumed_main_, "setPlumedDat", input_file_.c_str());
  plumed_cmd(plumed_main_, "setLogFile", output_file_.c_str());
  plumed_cmd(plumed_main_, "setTimestep", &time_step_);
  plumed_cmd(plumed_main_, "setRestart", &restart_);
  plumed_cmd(plumed_main_, "setNatoms", &n_atom_);
  plumed_cmd(plumed_main_, "init", NULL);
}

void PLUMED::calculate(int plumed_step, Box& box, Atom& atom)
{
  if (multigpu_) {
    multigpu_->gather(&Atom::force_per_atom, cpu_f_vector_);
    multigpu_->gather(&Atom::position_per_atom, cpu_q_vector_);
  } else {
    atom.force_per_atom.copy_to_host(cpu_f_vector_.data());
    atom.position_per_atom.copy_to_host(cpu_q_vector_.data());
  }

  cpu_b_vector_[0] = box.cpu_h[0];
  cpu_b_vector_[1] = box.cpu_h[3];
  cpu_b_vector_[2] = box.cpu_h[6];
  cpu_b_vector_[3] = box.cpu_h[1];
  cpu_b_vector_[4] = box.cpu_h[4];
  cpu_b_vector_[5] = box.cpu_h[7];
  cpu_b_vector_[6] = box.cpu_h[2];
  cpu_b_vector_[7] = box.cpu_h[5];
  cpu_b_vector_[8] = box.cpu_h[8];

  std::fill(cpu_v_vector_.begin(), cpu_v_vector_.end(), 0.0);
  stop_flag_ = 0;

  plumed_cmd(plumed_main_, "setStep", &plumed_step);
  plumed_cmd(plumed_main_, "setMasses", cpu_m_vector_.data());
  plumed_cmd(plumed_main_, "setBox", cpu_b_vector_.data());
  plumed_cmd(plumed_main_, "setVirial", cpu_v_vector_.data());
  plumed_cmd(plumed_main_, "setForcesX", &(cpu_f_vector_.data()[0 * n_atom_]));
  plumed_cmd(plumed_main_, "setForcesY", &(cpu_f_vector_.data()[1 * n_atom_]));
  plumed_cmd(plumed_main_, "setForcesZ", &(cpu_f_vector_.data()[2 * n_atom_]));
  plumed_cmd(plumed_main_, "setPositionsX", &(cpu_q_vector_.data()[0 * n_atom_]));
  plumed_cmd(plumed_main_, "setPositionsY", &(cpu_q_vector_.data()[1 * n_atom_]));
  plumed_cmd(plumed_main_, "setPositionsZ", &(cpu_q_vector_.data()[2 * n_atom_]));
  plumed_cmd(plumed_main_, "setStopFlag", &stop_flag_);
  plumed_cmd(plumed_main_, "prepareCalc", NULL);
  plumed_cmd(plumed_main_, "performCalc", NULL);
  plumed_cmd(plumed_main_, "getBias", &bias_energy_);

  if (multigpu_) {
    multigpu_->scatter(&Atom::force_per_atom, cpu_f_vector_);
  } else {
    atom.force_per_atom.copy_from_host(cpu_f_vector_.data());
  }

  // PLUMED and GPUMD use opposite virial sign conventions. Distribute the
  // global PLUMED bias virial uniformly over atoms so that the total virial
  // seen by the GPUMD pressure/barostat is correct without dividing by the
  // pre-existing physical virial.
  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  for (int p = 0; p < count; ++p) {
    auto& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    const int n = local.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    gpu_add_plumed_virial<<<(n - 1) / 128 + 1, 128>>>(
      n,
      n_atom_,
      -cpu_v_vector_[0],
      -cpu_v_vector_[4],
      -cpu_v_vector_[8],
      -cpu_v_vector_[1],
      -cpu_v_vector_[2],
      -cpu_v_vector_[5],
      -cpu_v_vector_[3],
      -cpu_v_vector_[6],
      -cpu_v_vector_[7],
      local.virial_per_atom.data() + n * 0,
      local.virial_per_atom.data() + n * 1,
      local.virial_per_atom.data() + n * 2,
      local.virial_per_atom.data() + n * 3,
      local.virial_per_atom.data() + n * 4,
      local.virial_per_atom.data() + n * 5,
      local.virial_per_atom.data() + n * 6,
      local.virial_per_atom.data() + n * 7,
      local.virial_per_atom.data() + n * 8);
    GPU_CHECK_KERNEL
  }
}

void PLUMED::setup_force(
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (interval == 1) {
    step = 0;
    if (!uses_path_bias()) {
      calculate(step, box, atom);
    } else {
      memcpy(initial_box_h_, box.cpu_h, 9 * sizeof(double));
      calculate_path(step, box);
    }
  }
}

void PLUMED::post_force(
  const int step_input,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (interval == 1) {
    if (uses_path_bias()) {
      if (time_step != this->time_step_) {
        PRINT_INPUT_ERROR("PLUMED path bias requires a constant timestep.");
      }
      if (!variable_cell_ && memcmp(initial_box_h_, box.cpu_h, 9 * sizeof(double)) != 0) {
        PRINT_INPUT_ERROR("PLUMED path bias does not support external box deformation.");
      }
    }
    step = step_input + 1;
    if (!uses_path_bias()) {
      calculate(step, box, atom);
    } else {
      calculate_path(step, box);
    }
  }
}

void PLUMED::end_of_step(
  const int number_of_steps,
  const int step_input,
  const double global_time,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>& thermo,
  Force& force)
{
  // interval = 1 is handled by setup_force() and post_force() so the PLUMED
  // bias enters the velocity-Verlet integration at the correct point.
  if (interval == 1 || step_input % interval != 0) {
    return;
  }

  // Keep the historical invocation schedule when the dynamics hook is not used
  // (for example in other executables) and for analysis-only interval > 1.
  step += interval;
  calculate(step, box, atom);
}

void PLUMED::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box)
{
  if (use_plumed == 1) {
    use_plumed = 0;
    plumed_finalize(plumed_main_);
  }
}

#endif
