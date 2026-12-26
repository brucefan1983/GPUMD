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

#include "mlip.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <map>

namespace
{
// Function-local storage avoids initialization order dependencies between .cu files.
auto& factories()
{
  using Factory = std::unique_ptr<MLIP> (*)(const MLIP::Config&);
  static std::map<std::string, Factory> registry;
  return registry;
}
} // namespace

void MLIP::add(const std::string& name, Factory factory)
{
  if (name.empty() || !factories().emplace(name, factory).second) {
    PRINT_INPUT_ERROR(("Invalid or duplicate MLIP name: " + name).c_str());
  }
}

bool MLIP::registered(const std::string& name) { return factories().count(name) != 0; }

const char* MLIP::Config::require_model() const
{
  if (model.empty()) {
    PRINT_INPUT_ERROR("MLIP expects: potential <settings_file> <model_file>.");
  }
  return model.c_str();
}

std::unique_ptr<MLIP> MLIP::create(const std::string& name, const Config& config)
{
  const auto it = factories().find(name);
  if (it == factories().end()) {
    std::string message = "Unknown potential or MLIP backend not enabled: " + name;
    message += ". Compiled MLIP models:";
    for (const auto& entry : factories())
      message += " " + entry.first;
    if (factories().empty())
      message += " none (set MLIP)";
    PRINT_INPUT_ERROR(message.c_str());
  }
  auto model = it->second(config);
  if (!(model->rc > 0.0 && std::isfinite(model->rc))) {
    PRINT_INPUT_ERROR(("Invalid MLIP cutoff for " + name).c_str());
  }
  return model;
}

void MLIP::compute(const Force_Input& input)
{
  if (input.number_of_atoms <= 0)
    return;
  // External models operate on one full system on the default stream.
  if (input.stream || input.atoms_per_system)
    PRINT_INPUT_ERROR("MLIP requires a single system on the default stream.");
  evaluate(
    {input.number_of_atoms,
     input.box,
     input.type,
     input.position,
     input.potential,
     input.force,
     input.virial,
     input.group,
     input.temperature});
}
