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
#include "ensemble.cuh"
#include "utilities/gpu_macro.cuh"
#include <string>
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

class Langevin_State : public Ensemble_Atom_State<gpurandState>
{
public:
  void initialize(
    MultiGPU& multi,
    int seed,
    const Group* group = nullptr,
    int label = -1,
    int grouping_method = 0);
  void remove_momentum(MultiGPU& multi);
  void apply(MultiGPU& multi, double c1, double c2);
  double apply_group(MultiGPU& multi, int label, double c1, double c2);
  GPU_Vector<double>& workspace(int p, int size);

private:
  std::vector<GPU_Vector<double>> workspace_;
};

class Ensemble_LAN : public Ensemble
{
public:
  Ensemble_LAN();
  Ensemble_LAN(const std::vector<std::string>& tokens, const std::vector<Group>& group);

  double get_temperature1() const;
  double get_temperature2() const;
  static void remove_center_of_mass_velocity(
    const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom);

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
  int N_source_, N_sink_, offset_source_, offset_sink_;
  bool use_region_ = false;
  double source_region_[6];
  double sink_region_[6];
  double c1_, c2_, c2_source_, c2_sink_;
  Langevin_State local_states_, local_source_, local_sink_;
  GPU_Vector<gpurandState> curand_states_;
  GPU_Vector<gpurandState> curand_states_source_;
  GPU_Vector<gpurandState> curand_states_sink_;

  void
  integrate_nvt_lan_half(const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom);

  void initialize_heat_groups(const std::vector<Group>& group);

  void integrate_heat_lan_half(
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    GPU_Vector<double>& velocity_per_atom);

  void integrate_heat_lan_region_half(const Box& box, Atom& atom);

private:
  enum class RunMode { NONE, NVT, HEAT_GROUP, HEAT_REGION };

  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_heat_groups(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_heat_regions(const std::vector<std::string>& tokens);

  RunMode run_mode_ = RunMode::NONE;
  double temperature1_ = 0.0;
  double temperature2_ = 0.0;
};
