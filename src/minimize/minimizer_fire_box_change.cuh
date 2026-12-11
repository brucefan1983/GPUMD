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
#include "force/force.cuh"
#include "minimizer.cuh"
#include "utilities/common.cuh"

class Minimizer_FIRE_Box_Change : public Minimizer
{
private:
  const double f_inc_ = 1.1;
  const double f_dec_ = 0.5;
  const double alpha_start_ = 0.25;
  const double f_alpha_ = 0.99;
  const double dt_0_ = 1 / TIME_UNIT_CONVERSION;
  const double dt_max_ = 10 * dt_0_;
  const double dt_min_ = 0.02 * dt_0_;
  const int N_min_ = 20;
  const double m_ = 5.0;
  double dt_ = dt_0_;
  double alpha_ = alpha_start_;
  int N_pos_ = 0;
  double P_;
  int hydrostatic_strain_ = 0;

public:
  Minimizer_FIRE_Box_Change(
    const int number_of_atoms, const int number_of_steps, const double force_tolerance)
    : Minimizer(-1, 0, number_of_atoms, number_of_steps, force_tolerance)
  {
  }

  Minimizer_FIRE_Box_Change(
    const int number_of_atoms,
    const int number_of_steps,
    const double force_tolerance,
    const int _hydrostatic_strain)
    : Minimizer(-1, 0, number_of_atoms, number_of_steps, force_tolerance)
  {
    hydrostatic_strain_ = _hydrostatic_strain;
  }

  void compute(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group);
};