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
#include "model/atom.cuh"
#include "model/atom_state.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "model/local_atoms.cuh"
#include "thermo.cuh"
#include "utilities/gpu_vector.cuh"
#include <algorithm>
#include <string>
#include <vector>

#define NOSE_HOOVER_CHAIN_LENGTH 4

enum class EnsembleType {
  UNKNOWN,
  NVE,
  NVT_BER,
  NVT_NHC,
  NVT_LAN,
  NVT_BDP,
  NVT_BAO,
  NVT_QTB,
  NPT_BER,
  NPT_SCR,
  MTTK,
  NPT_QTB,
  HEAT_NHC,
  HEAT_LAN,
  HEAT_BDP,
  HEAT_TTM,
  TTM,
  HEAT_HYBRID,
  HEAT_NHC_POWER,
  RPMD,
  TRPMD,
  PIMD,
  MSST,
  TI_SPRING,
  WALL_PISTON,
  NPHUG,
  TI,
  WALL_MIRROR,
  TI_RS,
  TI_AS,
  WALL_HARMONIC,
  TI_LIQUID,
  TI_NEP
};

EnsembleType parse_ensemble_type(const std::string& name);

inline bool is_standard_nvt(const EnsembleType type)
{
  return type == EnsembleType::NVT_BER || type == EnsembleType::NVT_NHC ||
         type == EnsembleType::NVT_LAN || type == EnsembleType::NVT_BDP ||
         type == EnsembleType::NVT_BAO || type == EnsembleType::NVT_QTB;
}

inline bool is_standard_npt(const EnsembleType type)
{
  return type == EnsembleType::NPT_BER || type == EnsembleType::NPT_SCR;
}

inline bool is_pimd(const EnsembleType type)
{
  return type == EnsembleType::RPMD || type == EnsembleType::TRPMD || type == EnsembleType::PIMD;
}

class Action;
class Langevin_State;

class Ensemble
{
public:
  virtual bool repeats_force() const { return false; }
  virtual bool lattice_enabled() const { return true; }
  void set_force_actions(const std::vector<Action*>& actions) { force_actions_ = actions; }
  virtual double neighbor_cutoff() const { return 0.0; }
  Ensemble(void);
  virtual ~Ensemble(void);

  virtual void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) = 0;

  virtual void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) = 0;

  virtual void initialize_run(const double, Atom&, Box&, const std::vector<Group>&) {}

  virtual void initialize_before_first_step(
    const double, const int, const std::vector<Group>&, Box&, Atom&, GPU_Vector<double>&)
  {
  }

  virtual void finalize_run(const Atom&, const Box&) {}
  void request_energy_transfer(Atom& atom);
  virtual const double* read_energy_transferred(Atom&) { return energy_transferred; }

  void invalidate_thermo() { thermo_source_ = nullptr; }
  const double* read_thermo(const GPU_Vector<double>& thermo, int count, int offset);

  void find_thermo(
    const double volume,
    const std::vector<Group>& group,
    const Atom& atom,
    GPU_Vector<double>& thermo,
    double* host = nullptr,
    int count = 8,
    const GPU_Vector<double>* virial = nullptr,
    bool feedback_only = false);

  void find_thermo(
    const double volume,
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& potential_per_atom,
    const GPU_Vector<double>& velocity_per_atom,
    const GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& thermo,
    int properties = 8);

  Fixed_Components fixed_components(const std::vector<Group>& group) const;
  Fixed_Components cpu_fixed_components(const std::vector<Group>& group) const;
  int get_temperature_dof(const int number_of_atoms, const std::vector<Group>& group) const;

  EnsembleType type = EnsembleType::UNKNOWN;
  bool full_thermo = true;
  int source;
  int sink;
  int fixed_group = -1;
  int fixed_mask = 7;
  int move_group = -1;
  int fixed_grouping_method = 0;
  int move_grouping_method = 0;
  double move_velocity[3] = {};
  double temperature;
  double delta_temperature;
  double target_pressure[6];
  int num_target_pressure_components;
  double temperature_coupling;
  double pressure_coupling[6];
  int deform_x = 0;
  int deform_y = 0;
  int deform_z = 0;
  int deform_xy = 0;
  int deform_xz = 0;
  int deform_yz = 0;

  double energy_transferred[2];

  std::vector<double> energy_transferred_n;

protected:
  std::vector<Action*> force_actions_;
  Local_Atom_Range get_local_atoms(Atom& atom, gpuStream_t stream = nullptr) const
  {
    return make_atom_range(atom, stream);
  }

  void initialize_lattice(Ensemble& lattice) const;
  void update_unwrapped_position(Atom& atom, const Box& box);
  void parse_temperature(const std::vector<std::string>& tokens, double& initial, double& final);
  void parse_heat_temperature(const std::vector<std::string>& tokens);
  void parse_heat_groups(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_pressure(const std::vector<std::string>& tokens, const Box& box, double final);

  void prepare_langevin_energy(Atom& atom, int size, const std::vector<int>& labels);
  double* langevin_record(const Local_Atoms& local);
  void apply_langevin_groups(
    Atom& atom,
    const std::vector<Group>& group,
    int count,
    Langevin_State& states,
    const int* labels,
    const double* c1,
    const double* c2,
    double* transferred,
    const int* active = nullptr);

  void scale_bath_groups(Atom& atom, const std::vector<Group>& groups, const double* factors);
  int bath_dof(const std::vector<Group>& group, int label, bool remove_com) const;
  std::vector<int> bath_dof_;
  std::vector<int> bath_labels_;
  std::vector<GPU_Vector<int>> local_bath_labels_, langevin_labels_;
  std::vector<double> group_moments_;
  std::vector<GPU_Vector<double>> local_moments_;
  std::vector<GPU_Vector<double>> langevin_energy_;
  std::vector<double> langevin_totals_;
  int langevin_offset_ = 0;
  Thermo thermo_;

  void initialize_baths(Atom& atom, const std::vector<int>& labels);

  void velocity_verlet(
    const bool is_step1,
    const double time_step,
    const std::vector<Group>& group,
    Atom& atom,
    const gpuStream_t stream = nullptr,
    double position_fraction = 1.0);

  void velocity_verlet_x(const double time_step, const std::vector<Group>& group, Atom& atom);

  void scale_positions_npt(Atom& atom, const double* factors);

  const double* temperature_for_scaling(
    double volume,
    const std::vector<Group>& group,
    const Atom& atom,
    GPU_Vector<double>& thermo,
    double* host,
    int count);
  void scale_velocity_global(const double factor, Atom& atom);

  const double* find_bath_kinetic_energies(const std::vector<Group>& group, Atom& atom);

  void
  scale_velocity_local(double first, double second, const std::vector<Group>& group, Atom& atom);

private:
  const GPU_Vector<double>* thermo_source_ = nullptr;
  double host_thermo_[8];
};
