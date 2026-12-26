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
Explicit registration and factory dispatch for external MLIP potentials.

Major contributors:
  Benrui Tang: Explicit external MLIP dispatch.
------------------------------------------------------------------------------*/

#include "force/mlip/mlip.cuh"
#include "model/atom.cuh"
#include "single_potential.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#ifdef GPUMD_MLIP_DP
std::unique_ptr<Potential> create_dp_potential(const MLIP_Config& config);
#endif
#ifdef GPUMD_MLIP_NNAP
std::unique_ptr<Potential> create_nnap_potential(const MLIP_Config& config);
#endif

static MLIP_Config make_mlip_config(const std::vector<std::string>& tokens, const Atom& atom)
{
  if (tokens.size() != 2 && tokens.size() != 3) {
    PRINT_INPUT_ERROR("MLIP expects: potential <settings_file> [model_file].");
  }
  int device_id = 0;
  CHECK(gpuGetDevice(&device_id));
  return {
    tokens[1],
    tokens.size() == 3 ? tokens[2] : "",
    atom.number_of_atoms,
    device_id,
    atom.type_symbols};
}

static void check_mlip_cutoff(const std::string& name, const Potential& potential)
{
  if (!(potential.rc > 0.0 && std::isfinite(potential.rc))) {
    PRINT_INPUT_ERROR(("Invalid MLIP cutoff for " + name + ".").c_str());
  }
}

static std::unique_ptr<Potential>
create_dp(const std::string& name, const std::vector<std::string>& tokens, const Atom& atom)
{
#ifdef GPUMD_MLIP_DP
  auto potential = create_dp_potential(make_mlip_config(tokens, atom));
  check_mlip_cutoff(name, *potential);
  return potential;
#else
  (void)name;
  (void)tokens;
  (void)atom;
  PRINT_INPUT_ERROR(
    "External potential 'dp' is not enabled in this build. Rebuild with MLIP=dp.");
  return nullptr;
#endif
}

static std::unique_ptr<Potential>
create_nnap(const std::string& name, const std::vector<std::string>& tokens, const Atom& atom)
{
#ifdef GPUMD_MLIP_NNAP
  auto potential = create_nnap_potential(make_mlip_config(tokens, atom));
  check_mlip_cutoff(name, *potential);
  return potential;
#else
  (void)tokens;
  (void)atom;
  PRINT_INPUT_ERROR(
    ("External potential '" + name + "' is not enabled in this build. Rebuild with MLIP=nnap.")
      .c_str());
  return nullptr;
#endif
}

Potential_Model external_potential(const std::string& name)
{
  using Model = Potential_Model;
  if (name == "dp") {
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_dp};
  }
  if (name == "nnap" || name == "nnap_zbl") {
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_nnap};
  }
  return {name, false, Model::Unknown};
}
