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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "parameter_input.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <iostream>

ParameterInput::ParameterInput()
{
  print_line_1();
  printf("Started reading nep.in.\n");
  print_line_2();
  std::ifstream input("nep.in");
  if (!input.is_open()) {
    std::cout << "Failed to open nep.in." << std::endl;
    exit(1);
  }
  bool has_spin_version = false;
  while (input.peek() != EOF) {
    std::vector<std::string> tokens = get_tokens_without_comments(input);
    if (tokens.empty()) {
      continue;
    }
    std::vector<const char*> param(tokens.size());
    for (size_t n = 0; n < tokens.size(); ++n) {
      param[n] = tokens[n].c_str();
    }
    if (tokens[0] == "model") {
      parse_model(param.data(), param.size());
    } else if (tokens[0] == "flip_charge") {
      parse_flip_charge(param.data(), param.size());
    } else if (tokens[0] == "spin_version") {
      if (has_spin_version) {
        PRINT_INPUT_ERROR("Specify spin_version only once.");
      }
      has_spin_version = true;
      if (tokens.size() != 2 || tokens[1] != "1") {
        PRINT_INPUT_ERROR("Unsupported spin_version (expected 1).");
      }
    } else {
      keywords.push_back(tokens);
    }
  }
  if (has_spin_version && model != "nep_spin") {
    PRINT_INPUT_ERROR("spin_version requires model nep_spin.");
  }
  if (is_flip_charge_set_ && !charge_mode && !charge_vdw) {
    PRINT_INPUT_ERROR("flip_charge is only supported for charge models.");
  }
}

void ParameterInput::parse_model(const char** param, int num_param)
{
  if (!model.empty()) {
    PRINT_INPUT_ERROR("Specify model only once.");
  }
  if (num_param != 2) {
    PRINT_INPUT_ERROR("model should have one parameter.");
  }
  model = param[1];
  if (model == "nep") {
    model_type = 0;
  } else if (model == "nep_dipole") {
    model_type = 1;
  } else if (model == "nep_polarizability") {
    model_type = 2;
  } else if (model == "nep_temperature") {
    model_type = 3;
  } else if (model == "nep_spin") {
    spin_version = 1;
  } else if (model == "qnep1") {
    charge_mode = 1;
  } else if (model == "qnep2") {
    charge_mode = 2;
  } else if (model == "qnep3") {
    charge_mode = 3;
  } else if (model == "nep_vdw") {
    vdw = 1;
  } else if (model == "qnep3_vdw") {
    charge_vdw = 1;
  } else {
    PRINT_INPUT_ERROR("model should be nep, nep_dipole, nep_polarizability, nep_temperature, "
                      "nep_spin, qnep1, qnep2, qnep3, nep_vdw, or qnep3_vdw.");
  }
}

void ParameterInput::parse_flip_charge(const char** param, int num_param)
{
  if (is_flip_charge_set_) {
    PRINT_INPUT_ERROR("Specify flip_charge only once.");
  }
  is_flip_charge_set_ = true;
  if (num_param != 2) {
    PRINT_INPUT_ERROR("flip_charge should have one parameter.");
  }
  if (!is_valid_int(param[1], &flip_charge)) {
    PRINT_INPUT_ERROR("flip_charge should be an integer.");
  }
  if (flip_charge < 0 || flip_charge > 1) {
    PRINT_INPUT_ERROR("flip_charge should be 0 or 1.");
  }
}
