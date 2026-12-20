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
Spin integrator implementation.
*/

#pragma once

#include "integrate/ensemble.cuh"

class Spin_Integrator
{
public:
  virtual ~Spin_Integrator(void) = default;

  virtual void compute1(const double time_step, Atom& atom) = 0;
  virtual void compute2(const double time_step, Atom& atom) = 0;

  double temperature = 0.0;

protected:
  using Local = Ensemble::Local;
  Spin_Integrator(MultiGPU* multigpu, Atom& atom, bool inertial);
  MultiGPU* multigpu_;
  int partition_count() const { return multigpu_ ? multigpu_->number_of_partitions() : 1; }
  Ensemble_Atom_State<double, true> initial_;
};
