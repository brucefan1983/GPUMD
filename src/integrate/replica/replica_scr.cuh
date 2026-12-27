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
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_stream.cuh"
#include <random>
#include <string>

class Atom;
class Box;
class Ensemble_BDP_Replica;
template <typename T>
class GPU_Vector;

namespace replica
{
class SCR_Barostat
{
public:
  SCR_Barostat(
    int device_id,
    int replica_id,
    double bulk_modulus,
    double tau_p,
    int interval,
    unsigned int seed);

  void set_target_pressure(double pressure);

  void apply_pending_update(double temperature, Box& box, Atom& atom, gpuStream_t stream);

  void end_step(
    const Box& box,
    Atom& atom,
    Ensemble_BDP_Replica& thermostat,
    GPU_Vector<double>& thermo,
    const GPU_Stream& stream);

  void refresh_pending_pressure(
    const Box& box,
    Atom& atom,
    Ensemble_BDP_Replica& thermostat,
    GPU_Vector<double>& thermo,
    const GPU_Stream& stream);

  long long step_counter() const { return step_counter_; }
  std::string export_state() const;
  bool import_state(const std::string& state);

private:
  void measure_pressure(
    const Box& box,
    Atom& atom,
    Ensemble_BDP_Replica& thermostat,
    GPU_Vector<double>& thermo,
    const GPU_Stream& stream);

  int device_id_;
  int replica_id_;
  double target_pressure_ = 0.0;
  double compressibility_;
  double tau_p_;
  int interval_;
  long long step_counter_ = 0;
  bool pending_ = false;
  std::mt19937 rng_;
  std::normal_distribution<double> normal_;
  GPU_Pinned_Vector<double> host_thermo_;
  GPU_Event ready_;
};
}
