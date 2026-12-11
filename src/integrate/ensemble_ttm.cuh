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
Two-Temperature Model (TTM) for metals, with an optional heat_lan source/sink
channel for heat transport across metal-nonmetal heterointerfaces.

References:
[1] D.M. Duffy and A.M. Rutherford, J. Phys.: Condens. Matter 19, 016207 (2007).
[2] A.M. Rutherford and D.M. Duffy, J. Phys.: Condens. Matter 19, 496201 (2007).
------------------------------------------------------------------------------*/

#pragma once
#include "ensemble.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/gpu_macro.cuh"
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif
#include <cstdio>
#include <string>
#include <vector>

class Atom;

struct TTM_Parameters {
  int grouping_method = 0;
  int group_id = 0;
  double Ce = 0.0;
  double rho_e = 0.0;
  double kappa_e = 0.0;
  double gamma_p = 0.0;
  double gamma_s = 0.0;
  double v_0 = 0.0;
  int nx = 0;
  int ny = 0;
  int nz = 0;
  int active_x_min = 1;
  int active_x_max = 0;
  int active_y_min = 1;
  int active_y_max = 0;
  int active_z_min = 1;
  int active_z_max = 0;
  double T_e_init = 0.0;
  int out_interval = 1;
  std::string infile;
  std::string properties_file;
  double source = 0.0;
};

class Ensemble_TTM : public Ensemble
{
public:
  Ensemble_TTM(
    const std::vector<std::string>& tokens,
    const Atom& atom,
    const Box& box,
    const std::vector<Group>& group);

  ~Ensemble_TTM(void) override;

  void finalize_run(const Atom& atom, const Box& box) override;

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

private:
  bool use_heat_lan_;
  TTM_Parameters parameters_;

  int N_source_, N_sink_, offset_source_, offset_sink_;
  double c1_, c2_source_, c2_sink_;
  GPU_Vector<gpurandState> curand_states_source_;
  GPU_Vector<gpurandState> curand_states_sink_;

  int ttm_grouping_method_;
  int N_metal_;
  int offset_metal_;
  GPU_Vector<gpurandState> curand_states_metal_;

  double Ce_;
  double rho_e_;
  double kappa_e_; // internal conductivity [eV/(fs*K*A)]
  double gamma_p_;
  double gamma_s_;
  double gamma_p_nat_;
  double gamma_s_nat_;
  double v_0_sq_;
  double electron_source_;
  bool use_electron_properties_;

  int nx_, ny_, nz_;
  int ngrid_total_;
  int active_x_min_, active_x_max_;
  int active_y_min_, active_y_max_;
  int active_z_min_, active_z_max_;
  double dx_, dy_, dz_;
  std::vector<double> T_electron_;
  std::vector<double> T_electron_old_;
  std::vector<int> electron_cell_active_;
  std::vector<double> electron_heat_capacity_;
  std::vector<double> electron_thermal_conductivity_;
  std::vector<double> electron_gamma_p_nat_;
  std::vector<double> electron_eta_;
  FILE* electron_temperature_file_ = nullptr;
  int electron_temperature_output_interval_;

  GPU_Vector<double> gpu_T_electron_;
  GPU_Vector<int> gpu_electron_cell_active_;
  GPU_Vector<double> gpu_electron_gamma_p_nat_;
  GPU_Vector<double> gpu_net_energy_;
  GPU_Vector<int> gpu_atom_grid_index_;
  GPU_Vector<double> gpu_ttm_force_;

  double box_length_[3];

  void initialize_ttm_common(
    EnsembleType type_input,
    int ttm_group_size,
    int ttm_group_offset,
    const TTM_Parameters& ttm_parameters,
    const Box& box);
  void initialize_ttm_random_states();
  void initialize_electron_grid(
    double T_e_init,
    const std::string& electron_temperature_init_file_input,
    const std::string& electron_property_file_input,
    const Box& box);
  void initialize_ttm_gpu_data();
  void update_box_geometry(const Box& box);
  void open_electron_temperature_file();
  void load_initial_electron_temperatures(const std::string& filename);
  void load_electron_properties(const std::string& filename);
  void write_electron_temperature_snapshot(const int step);
  void close_electron_temperature_file();
  void initialize_active_cells();
  void apply_active_cell_mask();

  void integrate_heat_lan_half(
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    GPU_Vector<double>& velocity_per_atom);

  void apply_ttm_force_half(
    const double half_time_step,
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    GPU_Vector<double>& velocity_per_atom);

  void update_ttm_force(
    const double time_step,
    const std::vector<Group>& group,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& velocity_per_atom);

  void accumulate_ttm_power(const std::vector<Group>& group, GPU_Vector<double>& velocity_per_atom);

  void update_electron_temperature(const double time_step, const int step);
};
