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
#include "integrate/ensemble/ensemble_bdp.cuh"
#include "integrate/svr_state.cuh"
#include <string>

class Ensemble_BDP_Replica : public Ensemble_BDP
{
public:
  Ensemble_BDP_Replica(const double temperature, const double temperature_coupling);

  using Ensemble_BDP::compute1;
  using Ensemble_BDP::compute2;
  using Ensemble_BDP::find_thermo;

  int removed_degrees_of_freedom = 0;

  int get_degrees_of_freedom(const int number_of_atoms) const;

  void compute1(const double time_step, Atom& atom, const gpuStream_t stream);

  void compute2(
    const double time_step,
    const double volume,
    Atom& atom,
    GPU_Vector<double>& thermo,
    const gpuStream_t stream);

  void find_thermo(
    const double volume, const Atom& atom, GPU_Vector<double>& thermo, const gpuStream_t stream);

  SVR_Noise draw_svr_noise(const int ndeg);

  void seed_rng(const unsigned int seed);
  std::string export_rng_state() const;
  bool import_rng_state(const std::string& state);

private:
  SVR_Gaussian_Cache gaussian_cache_;
};
