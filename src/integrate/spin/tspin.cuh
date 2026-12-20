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

/*
Spin tspin implementation.
*/

#pragma once

#include "integrator.cuh"
#include "utilities/gpu_vector.cuh"
#include <vector>

class Atom;

class Spin_TSPIN : public Spin_Integrator
{
public:
  Spin_TSPIN(
    bool use_nhc,
    double initial_temperature,
    double temperature_coupling,
    double time_step,
    const std::vector<double>& mass_factor_by_type,
    int seed,
    const std::vector<int>& spin_types,
    Atom& atom,
    MultiGPU* multigpu);

  void compute1(const double time_step, Atom& atom) override;
  void compute2(const double time_step, Atom& atom) override;

  const double* mass_factors(int p) const { return mass_factor_by_type_[p].data(); }

private:
  bool use_nhc_;
  double find_twice_kinetic_energy(Atom& atom);
  double find_nhc_factor(const double time_step, Atom& atom);
  void scale_spin_velocity(double factor, Atom& atom);
  void initialize_spin_velocity(
    double initial_temperature,
    int seed,
    Atom& atom,
    const std::vector<double>& mass_factor_by_type);

  double pos_nhc_[4];
  double vel_nhc_[4];
  double mas_nhc_[4];
  int number_of_active_atoms_ = 0;
  std::vector<GPU_Vector<double>> mass_factor_by_type_;
  std::vector<GPU_Vector<double>> twice_kinetic_energy_;
};
