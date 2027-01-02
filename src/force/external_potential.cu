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

#ifdef USE_DEEPMD
#include "force/dp/dp.cuh"
#endif
#ifdef USE_JSE
#include "force/jse/jse.cuh"
#endif
#include "single_potential.cuh"
#include "utilities/error.cuh"

#ifdef USE_DEEPMD
static std::unique_ptr<Potential> create_dp(const std::vector<std::string>& tokens, int n)
{
  if (tokens.size() != 3) {
    PRINT_INPUT_ERROR("The potential command should contain two parameters, the setting file and "
                      "the DP potential file.\n");
  }
  return std::make_unique<DP>(tokens[2].c_str(), n);
}
#endif

static std::unique_ptr<Potential> create_jse(const std::vector<std::string>& tokens, int)
{
#ifdef USE_JSE
  if (tokens.size() < 3) {
    PRINT_INPUT_ERROR("The potential command should contain at least two parameters, the setting "
                      "file and the JSE potential class.\n");
  }
  return std::make_unique<JsePot>(tokens);
#else
  (void)tokens;
  PRINT_INPUT_ERROR(
    "JSE support is disabled. Rebuild GPUMD with JSE enabled (-DPKG_JSE=ON in CMake).");
#endif
}

Potential_Model external_potential(const std::string& name)
{
  using Model = Potential_Model;
#ifdef USE_DEEPMD
  if (name == "dp")
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_dp};
#endif
  if (name == "jse" || name == "nnap" || name == "nnap_zbl")
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_jse};
  return {name, false, Model::Unknown};
}
