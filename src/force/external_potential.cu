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
#include <cstring>

std::unique_ptr<Potential> create_external_potential(
  const char* potential_name, const std::vector<std::string>& tokens, int number_of_atoms)
{
#ifdef USE_DEEPMD
  if (strcmp(potential_name, "dp") == 0) {
    if (tokens.size() != 3) {
      PRINT_INPUT_ERROR("The potential command should contain two parameters, the setting file and "
                        "the DP potential file.\n");
    }
    return std::make_unique<DP>(tokens[2].c_str(), number_of_atoms);
  }
#endif
#ifdef USE_NNAP
  if (strcmp(potential_name, "nnap") == 0 || strcmp(potential_name, "nnap_zbl") == 0) {
    if (tokens.size() != 3) {
      PRINT_INPUT_ERROR("The potential command should contain two parameters, the setting file and "
                        "the NNAP potential file.\n");
    }
    return std::make_unique<NNAP>(tokens[1].c_str(), tokens[2].c_str(), number_of_atoms);
  }
#endif
  (void)potential_name;
  (void)tokens;
  (void)number_of_atoms;
  PRINT_INPUT_ERROR("illegal potential model.\n");
}
