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
Common configuration and input validation helpers for external MLIP backends.

Major contributors:
  Benrui Tang: Unified external MLIP configuration and build integration.
------------------------------------------------------------------------------*/

#pragma once

#include "force/potential.cuh"
#include "utilities/error.cuh"
#include <string>
#include <vector>

struct MLIP_Config {
  std::string settings;
  std::string model;
  int num_atoms = 0;
  int device_id = 0;
  std::vector<std::string> elements;

  const char* require_model() const
  {
    if (model.empty()) {
      PRINT_INPUT_ERROR("MLIP expects: potential <settings_file> <model_file>.");
    }
    return model.c_str();
  }
};

inline void check_mlip_single_system(const Force_Input& input)
{
  if (input.stream || input.atoms_per_system) {
    PRINT_INPUT_ERROR("External MLIP requires a single system on the default stream.");
  }
}
