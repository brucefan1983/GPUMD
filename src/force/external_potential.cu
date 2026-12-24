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
#ifdef USE_NNAP
#include "force/nnap/nnap.cuh"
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

#ifdef USE_NNAP
static std::unique_ptr<Potential> create_nnap(const std::vector<std::string>& tokens, int n)
{
  if (tokens.size() != 3) {
    PRINT_INPUT_ERROR("The potential command should contain two parameters, the setting file and "
                      "the NNAP potential file.\n");
  }
  return std::make_unique<NNAP>(tokens[1].c_str(), tokens[2].c_str(), n);
}
#endif

Potential_Model external_potential(const std::string& name)
{
  using Model = Potential_Model;
#ifdef USE_DEEPMD
  if (name == "dp")
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_dp};
#endif
#ifdef USE_NNAP
  if (name == "nnap" || name == "nnap_zbl")
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_nnap};
#endif
  return {name, false, Model::Unknown};
}

std::unique_ptr<Potential> create_external_potential(
  const char* potential_name, const std::vector<std::string>& tokens, int number_of_atoms)
{
  const auto model = external_potential(potential_name);
  if (!model.create)
    PRINT_INPUT_ERROR("illegal potential model.\n");
  return model.create(tokens, number_of_atoms);
}
