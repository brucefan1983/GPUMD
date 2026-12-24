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
#include "ensemble_lan.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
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

class Ensemble_TTM : public Ensemble_LAN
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

  struct Workspace {
    GPU_Vector<double> temperature;
    GPU_Vector<int> active;
    GPU_Vector<double> gamma_p;
    GPU_Vector<int> grid_index;
    GPU_Vector<double> force;

    void ensure_capacity(size_t count, gpuStream_t stream);
  };
  std::vector<Workspace> work_;
  std::vector<GPU_Vector<double>> power_;
  std::vector<double> net_energy_;

  double box_length_[3];

  void initialize_ttm_common(
    EnsembleType type_input, const TTM_Parameters& ttm_parameters, const Box& box);
  void initialize_electron_grid(
    double T_e_init,
    const std::string& electron_temperature_init_file_input,
    const std::string& electron_property_file_input,
    const Box& box);
  void initialize_ttm_gpu_data(Local_Atom_Range atoms);
  void update_box_geometry(const Box& box);
  void open_electron_temperature_file();
  void load_initial_electron_temperatures(const std::string& filename);
  void load_electron_properties(const std::string& filename);
  void write_electron_temperature_snapshot(const int step);
  void close_electron_temperature_file();
  void initialize_active_cells();
  void apply_active_cell_mask();

  void apply_ttm_force_half(double half_time_step, const std::vector<Group>& group, Atom& atom);
  void update_ttm_force(double time_step, const std::vector<Group>& group, Atom& atom);
  void accumulate_ttm_power(const std::vector<Group>& group, Atom& atom);

  void update_electron_temperature(double time_step, int step, Local_Atom_Range atoms);
};
