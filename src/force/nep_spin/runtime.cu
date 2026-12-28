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
Major contributors:
  Chengbing Chen: Initial implementation.
------------------------------------------------------------------------------*/

#include "integrate/spin/spin_ensemble.cuh"
#include "model/atom.cuh"
#include "nep_spin.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
#include "utilities/run_input.cuh"
#include <climits>
#include <cmath>
#include <fstream>

static void check_command(const std::vector<std::string>& tokens)
{
  bool unsupported = false;
  for (const char* name :
       {"dump_observer",
        "compute_hac",
        "compute_viscosity",
        "compute_ic",
        "compute_hnemd",
        "compute_hnemdec",
        "compute_shc",
        "compute_gkma",
        "compute_hnema",
        "deform",
        "compute_lsqt",
        "compute_phonon",
        "compute_cohesive",
        "compute_elastic",
        "kspace",
        "dftd3"}) {
    unsupported = unsupported || tokens[0] == name;
  }
  if (tokens[0] == "ensemble") {
    unsupported = tokens.size() < 2 || (tokens[1] != "nve" && tokens[1] != "nvt_nhc" &&
                                        !Spin_Ensemble::supports(tokens[1]));
  }
  if (tokens[0] == "minimize")
    unsupported = tokens.size() < 2 || tokens[1] != "spin_fire";
  if (unsupported) {
    PRINT_INPUT_ERROR(("NEP-spin does not support command " + tokens[0] + ".").c_str());
  }
}

void NEP_Spin::initialize_atoms(Atom& atom)
{
  const auto& active = model_.spin_type_active;
  if (active.empty())
    return;
  if (!atom.has_spin)
    PRINT_INPUT_ERROR("NEP-spin requires spin:R:3 in model.xyz.");
  const int n = atom.number_of_atoms;
  for (int i = 0; i < n; ++i) {
    const int type = atom.cpu_type[i];
    for (int d = 0; d < 3; ++d) {
      double& velocity = atom.cpu_spin_velocity_per_atom[i + n * d];
      if (!active[type])
        velocity = 0.0;
      else if (atom.spin_velocity_initialized && !std::isfinite(velocity))
        PRINT_INPUT_ERROR("Active spin velocity components must be finite.");
      double& spin = atom.cpu_spin_per_atom[i + n * d];
      if (!active[type])
        spin = 0.0;
      else if (!std::isfinite(spin))
        PRINT_INPUT_ERROR("Active spin components must be finite.");
    }
  }
  atom.spin_type_active = active;
  atom.spin_per_atom.copy_from_host(atom.cpu_spin_per_atom.data());
  atom.spin_velocity_per_atom.copy_from_host(atom.cpu_spin_velocity_per_atom.data());
}

NEP_Spin_Model_File NEP_Spin::read_model(const char* filename, const RunInput& run_input)
{
  int potentials = 0;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.empty())
      continue;
    if (line.tokens[0] == "potential" && ++potentials > 1)
      PRINT_INPUT_ERROR("NEP_Spin must be the only potential in a run.");
    check_command(line.tokens);
  }
  std::ifstream input(filename);
  NEP_Spin_Model_File file;
  std::string error;
  if (!file.read(input, error))
    PRINT_INPUT_ERROR(error.c_str());
  return file;
}

NEP_Spin::NEP_Spin(const char* filename, int num_atoms, const RunInput& input)
  : NEP_Spin(read_model(filename, input), num_atoms, true)
{
}

static void prepare_spins(
  const Force_Domain& domain, const GPU_Vector<double>* spin, GPU_Vector<double>* mforce)
{
  if (
    !spin || !mforce || spin->size() != 3 * domain.position_stride ||
    mforce->size() != 3 * static_cast<size_t>(domain.num_owned))
    PRINT_INPUT_ERROR("NEP_Spin requires three spin and mforce components per atom.");
  mforce->fill_async(0.0, domain.stream);
  GPU_CHECK_KERNEL
}

void NEP_Spin::compute(const Force_Input& input)
{
  const int n = input.number_of_atoms;
  if (
    n <= 0 || n > INT_MAX / 9 || neighbors_.get_candidate_stride() != static_cast<size_t>(n) ||
    input.type.size() != static_cast<size_t>(n) ||
    input.position.size() != static_cast<size_t>(3 * n))
    PRINT_INPUT_ERROR("NEP_Spin input sizes do not match the initialized atom count.");
  const auto domain = input.domain();
  if (input.box.is_small_box(rc + NEIGHBOR_SKIN)) {
    prepare_spins(domain, input.spin, input.mforce);
    neighbors_.invalidate();
    compute_small_box(domain, input.spin->data(), input.mforce->data());
  } else {
    neighbors_.update(n, input.box, input.position, input.stream);
    compute_forces(domain, candidate_list(neighbors_, n), input.context());
  }
}

void NEP_Spin::compute_forces(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context& context)
{
  prepare_spins(domain, context.spin, context.mforce);
  compute_large_box(domain, candidates, context.spin->data(), context.mforce->data());
}
