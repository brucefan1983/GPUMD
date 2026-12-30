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
#include "integrate/ensemble.cuh"
#include "integrate/langevin_state.cuh"
#include <string>

class Ensemble_LAN : public Ensemble
{
public:
  Ensemble_LAN();
  Ensemble_LAN(const std::vector<std::string>& tokens, const std::vector<Group>& group);

  double get_temperature1() const;
  double get_temperature2() const;

  void initialize_run(
    const double time_step, Atom& atom, Box& box, const std::vector<Group>& group) override;

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) override;

protected:
  Langevin_Region source_region_;
  Langevin_Region sink_region_;
  double c1_, c2_source_, c2_sink_;
  Langevin_State local_states_;

  void integrate_nvt_lan_half(Atom& atom);
  void initialize_heat_groups(Atom& atom, const Group& group);
  void integrate_heat_lan_half(const std::vector<Group>& group, Atom& atom);
  void integrate_heat_lan_region_half(const Box& box, Atom& atom);

private:
  enum class RunMode { NONE, NVT, HEAT_GROUP, HEAT_REGION };

  void request_energy_transfer(Atom& atom, int interval) override;
  void collect_energy_transfer(Atom& atom);
  void apply_half(const std::vector<Group>& group, const Box& box, Atom& atom);
  int energy_interval_ = 0;

  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_heat_regions(const std::vector<std::string>& tokens);

  RunMode run_mode_ = RunMode::NONE;
  double temperature1_ = 0.0;
  double temperature2_ = 0.0;
};
