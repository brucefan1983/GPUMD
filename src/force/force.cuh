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

#include "model/box.cuh"
#include "model/group.cuh"
#include "potential.cuh"
#ifdef GPUMD_WPE_ENABLED
#include "wpe_stage.cuh"
#endif
#include "utilities/common.cuh"
#include <memory>
#include <stdio.h>
#include <string>
#include <vector>

class RunInput;
class Spin_Runtime;
class FCP;
class Molecular;
class ReaxFF;
class Atom;
class MultiGPU;

class Force
{
public:
  Force(void);
  ~Force();

  static bool supports_partitions(const std::string& model);
  static bool supports_partition_direction(const std::string& model);
  void bind(MultiGPU& multigpu);
  void initialize_partitions(const Box& box);
  void compute_on_partition_streams(Box& box);
  MultiGPU* multigpu() const { return multigpu_; }

  std::unique_ptr<Potential> create_auxiliary_nep(
    const std::string& model,
    const std::string& filename,
    int number_of_atoms,
    const RunInput& run_input);

  void parse_potential(
    const std::vector<std::string>& tokens, const Box& box, Atom& atom, const RunInput& run_input);

  void parse_potential_mode(const std::vector<std::string>& tokens);
  void check_potential_mode() const;

  void compute(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    int* position_image = nullptr);

  void compute(Box& box, Atom& atom, const std::vector<Group>& group);

  const GPU_Vector<double>& apply_pbc(
    const Box& box,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& wrapped_position,
    int* position_image = nullptr) const;

#ifdef GPUMD_WPE_ENABLED
  void wpe_process_command(const std::vector<std::string>& tokens, int current_number_of_atoms);
#endif

  bool supports_analytic_hessian() const
  {
    return potentials_.size() == 1 && single_gpu_nep_ &&
           !potentials_.front()->is_temperature_dependent();
  }
  void set_temperature_range(
    const double temperature1, const double temperature2, const int number_of_steps);
  void advance_temperature();
  double get_temperature() const { return temperature_; }
  int get_number_of_potentials() const;
#ifndef GPUMD_WPE_ENABLED
  bool is_short_range_nep() const { return is_short_range_nep_; }
#endif
  Potential& get_potential(const int index);

private:
  MultiGPU* multigpu_ = nullptr;
  std::vector<std::unique_ptr<Potential>> classical_;
  bool use_labels_ = false;
  bool all_local_rows_ = false;
  double neighbor_cutoff_ = 0.0;
  bool uses_nep_neighbors() const { return !has_non_nep_ && !spin_runtime_; }
  enum class PotentialMode { Unspecified, Sum, Average };
  PotentialMode potential_mode_ = PotentialMode::Unspecified;

#ifdef GPUMD_WPE_ENABLED
  WpeGpumdStageState wpe_stage_state_;
#endif
  std::unique_ptr<Potential> create_nep_potential(
    const std::vector<std::string>& tokens,
    const std::string& model,
    const int number_of_atoms,
    const RunInput& run_input);
  std::unique_ptr<Potential> create_non_nep_potential(
    const std::vector<std::string>& tokens,
    FILE* fid_potential,
    char* potential_name,
    const int num_types,
    const Box& box,
    Atom& atom,
    const RunInput& run_input);

  double temperature_ = 0;
  double delta_T_ = 0;
  std::vector<std::unique_ptr<Potential>> potentials_;
  std::unique_ptr<Spin_Runtime> spin_runtime_;
  FCP* fcp_ = nullptr;
  Molecular* molecular_ = nullptr;
  ReaxFF* reaxff_ = nullptr;
  bool has_non_nep_ = false;
  bool single_gpu_nep_ = false;
  bool is_short_range_nep_ = false;

  int get_number_of_types(FILE* fid_potential);
  void prepare_compute(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    int* position_image);
  void compute_potentials(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
};

class Partition_Evaluation
{
public:
  Partition_Evaluation(Force& force, Potential& potential, Box& box, float temperature);
  ~Partition_Evaluation();
  Partition_Evaluation(const Partition_Evaluation&) = delete;
  Partition_Evaluation& operator=(const Partition_Evaluation&) = delete;
  Atom& original(int p);

private:
  MultiGPU& devices_;
  std::unique_ptr<Atom[]> original_;
  void exchange(int p);
};
