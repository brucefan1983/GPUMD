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
Replica dynamics: replica-exchange molecular dynamics (REMD) and parallel
replica dynamics (PRD) of several replicas of the system of model.xyz.
------------------------------------------------------------------------------*/

#pragma once
#include "force/single_potential.cuh"
#include <string>
#include <vector>

class Atom;
class Box;
class Group;
class RunInput;

bool has_multi_replica(const RunInput& run_input);
void run_replica(const RunInput& run_input);

namespace replica
{

struct Replica_Input {
  std::vector<std::string> potential;
  Potential_Model model;
  unsigned long long potential_hash = 0;
  std::vector<std::string> ensemble_command;
  std::vector<std::string> multi_replica_command;
  std::vector<std::string> dump_xyz_command;
  // "ewald", "pppm" (default spacing) or "pppm <spacing>"
  std::string kspace_method = "pppm";
  double time_step = 0.0; // in natural units
  int number_of_steps = -1;
};

void run_remd(
  const Replica_Input& input,
  const RunInput& run_input,
  Atom& source_atom,
  Box& source_box,
  std::vector<Group>& source_group);

void run_prd(
  const Replica_Input& input,
  const RunInput& run_input,
  Atom& source_atom,
  Box& source_box,
  std::vector<Group>& source_group);

} // namespace replica
