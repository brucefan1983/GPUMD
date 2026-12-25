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
Runtime interface for initializing and evaluating NEP-spin potentials.
------------------------------------------------------------------------------*/

#pragma once
#include "force/neighbor.cuh"
#include "force/potential.cuh"
#include "model/atom.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
#include <memory>
#include <string>

class RunInput;

class Spin_Runtime
{
public:
  explicit Spin_Runtime(const RunInput& input);
  static NEP_Spin_Model_File read_model(const std::string& filename);
  std::unique_ptr<Potential> create_potential(const NEP_Spin_Model_File& file, int atoms);
  void initialize(Atom& atom) const;
  void compute(Potential& potential, Box& box, Atom& atom, gpuStream_t stream = nullptr);

private:
  void check_command(const std::vector<std::string>& tokens) const;
  std::vector<int> types_;
  NeighborManager neighbors_;
};
