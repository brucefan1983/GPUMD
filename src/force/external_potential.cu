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

#include "force/mlip/mlip.cuh"
#include "model/atom.cuh"
#include "single_potential.cuh"
#include "utilities/error.cuh"

static std::unique_ptr<Potential>
create_mlip(const std::string& name, const std::vector<std::string>& tokens, const Atom& atom)
{
  if (tokens.size() != 2 && tokens.size() != 3)
    PRINT_INPUT_ERROR("MLIP expects: potential <settings_file> [model_file].");
  int device = 0;
  CHECK(gpuGetDevice(&device));
  return MLIP::create(
    name,
    {tokens[1],
     tokens.size() == 3 ? tokens[2] : "",
     atom.number_of_atoms,
     device,
     atom.type_symbols});
}

Potential_Model external_potential(const std::string& name)
{
  using Model = Potential_Model;
  if (MLIP::registered(name))
    return {name, false, Model::External, Model::Single, Model::Disabled, true, create_mlip};
  return {name, false, Model::Unknown};
}
