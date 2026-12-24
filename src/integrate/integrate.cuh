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
#include "model/box.cuh"
#include "model/group.cuh"
#include <memory>
#include <string>
#include <vector>

class Atom;
class RunInput;

class Integrate
{
private:
  void set_target_temperature(int step, int number_of_steps);
  std::unique_ptr<Ensemble> ensemble_;
  MultiGPU* multigpu_ = nullptr;
  bool partition_streams_ = false;
  bool scales_after_thermo_ = false;
  bool thermo_after_step_ = false;
  bool sample_on_host_ = false;
  double host_thermo_[8];

  EnsembleType type_ = EnsembleType::UNKNOWN;
  int fixed_group_ = -1; // ID of the group in which the atoms will be fixed
  int move_group_ = -1;  // ID of the group in which the atoms will move with a constant velocity
  int fixed_grouping_method_ = 0;
  int move_grouping_method_ = 0;
  double move_velocity_[3];

  double temperature1_ = 0.0; // target initial temperature for a run
  double temperature2_ = 0.0; // target final temperature for a run
  bool has_reference_temperature_ = false;
  int num_target_pressure_components_;
  int deform_x_ = 0;
  int deform_y_ = 0;
  int deform_z_ = 0;
  int deform_xy_ = 0;
  int deform_xz_ = 0;
  int deform_yz_ = 0;

  // PIMD
  int number_of_beads_;

public:
  static bool supports_partitions(const std::string& name);
  bool has_ensemble() const;
  double neighbor_cutoff() const { return ensemble_->neighbor_cutoff(); }
  bool compute1_on_partition_streams() const { return partition_streams_; }
  EnsembleType get_type() const;
  int get_fixed_group() const;
  int get_move_group() const;
  int get_fixed_grouping_method() const;
  double get_temperature1() const;
  double get_temperature2() const;
  bool has_reference_temperature() const;
  // The initial target temperature that parse_ensemble records from the ensemble.
  double get_temperature() const;
  // The target temperature that the ensemble applies in the current step, ramped from
  // temperature1_ to temperature2_ over the run.
  double get_target_temperature_of_step() const;
  // The atoms that the temperature counts: all atoms except those of the fixed and move groups.
  int get_number_of_atoms_for_temperature(
    const int number_of_atoms, const std::vector<Group>& group) const;
  int get_num_target_pressure_components() const;
  int get_number_of_beads() const;
  const double* get_energy_transferred() const;
  const std::vector<double>& get_energy_transferred_n() const;
  const double* read_thermo(GPU_Vector<double>& thermo, int count = 8, int offset = 0);
  void find_thermo(
    const double volume,
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& potential_per_atom,
    const GPU_Vector<double>& velocity_per_atom,
    const GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& thermo);
  void
  set_deform(int deform_x, int deform_y, int deform_z, int deform_xy, int deform_xz, int deform_yz);

  void bind(MultiGPU& multigpu);
  void initialize(double time_step, Atom& atom, Box& box, const std::vector<Group>& group);

  void finalize(const Atom& atom, const Box& box);

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo);

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force,
    bool sample_thermo = true,
    bool read_atoms = true);

  void parse_ensemble(
    const std::vector<std::string>& tokens,
    const Atom& atom,
    const Box& box,
    const std::vector<Group>& group,
    Force& force,
    const RunInput& run_input);
  void parse_fix(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_move(const std::vector<std::string>& tokens, const std::vector<Group>& group);
};
