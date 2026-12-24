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
#include "model/box.cuh"
#include "model/group.cuh"
#include "multigpu/atom_state.cuh"
#include "multigpu/local_atoms.cuh"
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

class Langevin_State;

class Ensemble
{
public:
  void bind(MultiGPU& multigpu)
  {
    multigpu_ = multigpu.number_of_partitions() > 1 ? &multigpu : nullptr;
  }
  bool publish_thermo = true;
  double* thermo_sample = nullptr;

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

  virtual void initialize_run(
    const double /* time_step */,
    Atom& /* atom */,
    Box& /* box */,
    const std::vector<Group>& /* group */)
  {
  }

  // Called once immediately before the first integration step. At this point,
  // the initial force has been computed and first-step velocity/time-step
  // adjustments have been applied.
  virtual void initialize_before_first_step(
    const double /* time_step */,
    const int /* number_of_steps */,
    const std::vector<Group>& /* group */,
    Box& /* box */,
    Atom& /* atom */,
    GPU_Vector<double>& /* thermo */)
  {
  }

  virtual void finalize_run(const Atom& /* atom */, const Box& /* box */) {}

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

  // The atoms that the temperature counts: all atoms except those of the fixed and move groups.
  int get_number_of_atoms_for_temperature(
    const int number_of_atoms, const std::vector<Group>& group) const;

  EnsembleType type = EnsembleType::UNKNOWN;
  int source;
  int sink;
  int fixed_group = -1; // ID of the group in which the atoms will be fixed
  int move_group = -1;  // ID of the group in which the atoms will move with a constant velocity
  int fixed_grouping_method = 0;
  int move_grouping_method = 0;
  double move_velocity[3] = {};
  double temperature; // target temperature at a specific time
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

  double energy_transferred[2]; // energy transferred from system to heat baths

  std::vector<double> energy_transferred_n; // energy transferred from system to multiple heat baths

protected:
  MultiGPU* multigpu_ = nullptr;

  int partition_count() const { return multigpu_ ? multigpu_->number_of_partitions() : 1; }

  Local_Atom_Range atom_range(Atom& atom) const { return local_atoms(multigpu_, atom); }

  void update_unwrapped_position(Atom& atom, const Box& box);
  void parse_temperature(const std::vector<std::string>& tokens, double& initial, double& final);
  void parse_heat_temperature(const std::vector<std::string>& tokens);
  void parse_heat_groups(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_pressure(const std::vector<std::string>& tokens, const Box& box, double final);

  void apply_langevin_groups(
    Atom& atom,
    const Group& group,
    int count,
    Langevin_State* states,
    const int* labels,
    const double* c1,
    const double* c2,
    double* transferred,
    const int* active = nullptr);
  void scale_bath_groups(const double* factors);
  void scale_velocity_groups(
    const Group& group,
    Atom& atom,
    const std::vector<int>& labels,
    const std::vector<double>& factors);
  GPU_Vector<int> group_labels_;
  GPU_Vector<double> group_factors_;
  std::vector<int> bath_labels_;
  std::vector<GPU_Vector<int>> local_bath_labels_, langevin_labels_;
  std::vector<double> group_moments_;
  std::vector<GPU_Vector<double>> local_moments_;

  // Reusable workspaces for local heat baths. The kinetic-energy arrays
  // contain twice the physical kinetic energy.
  std::vector<double> group_kinetic_energy_cpu_;
  GPU_Vector<double> group_com_velocity_x_;
  GPU_Vector<double> group_com_velocity_y_;
  GPU_Vector<double> group_com_velocity_z_;
  GPU_Vector<double> group_kinetic_energy_;
  Thermo thermo_;

  void initialize_group_kinetic_energy_workspace(const int number_of_groups);
  void initialize_group_com_velocity_workspace(
    int number_of_groups, const std::vector<int>& labels = {});

  void velocity_verlet(
    const bool is_step1,
    const double time_step,
    const std::vector<Group>& group,
    Atom& atom,
    const gpuStream_t stream = nullptr);

  void velocity_verlet_v(const double time_step, const std::vector<Group>& group, Atom& atom);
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

  const double* group_kinetic_energies(const std::vector<Group>& group, Atom& atom);

  void scale_velocity_local(
    const double factor_1,
    const double factor_2,
    const std::vector<Group>& group,
    GPU_Vector<double>& velocity_per_atom);
};
