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

#pragma once

#include "utilities/gpu_vector.cuh"
#include <vector>

class Atom;
class Group;
class Integrate;
class Local_Atom_Range;

class Velocity
{
public:
  bool do_velocity_correction = false;
  int velocity_correction_interval = 1000;
  int velocity_correction_group_method = -1;

  void initialize_cpu(const double initial_temperature, Atom& atom, bool use_seed, int seed);

  void correct_velocity(
    int step,
    const std::vector<Group>& group,
    const Local_Atom_Range& atoms,
    const Integrate& integrate);

  void apply_ramp(
    const int vdim,
    const double vlo,
    const double vhi,
    const int dim,
    const double clo,
    const double chi,
    const int method,
    const int label,
    const std::vector<Group>& group,
    const Local_Atom_Range& atoms);

  void finalize();

private:
  struct Correction_Group {
    int reference = -1;
    int dof = 0;
  };
  std::vector<Correction_Group> correction_groups_;
  GPU_Vector<double> correction_sums_;

  void scale(
    const double initial_temperature,
    const std::vector<double>& cpu_mass,
    double* cpu_vx,
    double* cpu_vy,
    double* cpu_vz);
};
