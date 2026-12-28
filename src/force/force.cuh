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

#include "force/force_domain.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "single_potential.cuh"
#ifdef GPUMD_WPE_ENABLED
#include "wpe_stage.cuh"
#endif
#include "utilities/common.cuh"
#include <memory>
#include <stdio.h>
#include <string>
#include <vector>

class RunInput;
struct MolecularInput;
struct NEP_Model;
class NEP_Model_File;
class Spin_Runtime;
struct NEP_Spin_Model_File;
class Atom;
class MultiGPU;
class NeighborManager;

std::unique_ptr<Potential> create_non_nep_potential(
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& run_input,
  int n);

class Force
{
public:
  Force(void);
  ~Force();
  int select_partitions(int partitions, const RunInput& input, const Box& box, Atom& atom);

  void request_neighbors(double cutoff);
  void initialize_partitions(const Box& box);
  Candidate_List sampled_neighbors(double cutoff) const
  {
    return cutoff <= request_.coverage ? request_.list : Candidate_List{};
  }
  Candidate_List requested_neighbors() const { return request_.list; }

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

  enum class Evaluation { Synchronized, Step, StreamVerlet, Minimization };
  Evaluation step_evaluation(bool nve, bool updates) const;
  void compute(
    Box& box,
    Atom& atom,
    const std::vector<Group>& group,
    Evaluation evaluation = Evaluation::Synchronized);

  const GPU_Vector<double>& apply_pbc(
    const Box& box,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& wrapped_position,
    int* position_image = nullptr,
    gpuStream_t stream = nullptr) const;

#ifdef GPUMD_WPE_ENABLED
  void wpe_process_command(const std::vector<std::string>& tokens, int current_number_of_atoms);
#endif

  void set_temperature_range(
    const double temperature1, const double temperature2, const int number_of_steps);
  void advance_temperature();
  double get_temperature() const { return temperature_; }
  int get_number_of_potentials() const;
  bool is_short_range_nep() const { return is_short_range_nep_; }
  Potential& get_potential(const int index);

private:
  Potential& partition_potential(size_t index, int p);
  void compute_on_partition_streams(Box& box, Evaluation evaluation);
  enum class Partition_Mode { Single, Domain, Spin, Reciprocal, Molecular };
  static Partition_Mode partition_mode(const Potential_Model& model);
  std::string single_gpu_reason(const RunInput& input, const Box& box, Atom& atom);
  class Collective;
  struct Potential_Partitions {
    std::vector<std::unique_ptr<Potential>> copies;
    Collective* collective = nullptr;
  };
  template <class Model>
  class Charge_Partitions;
  class Molecular_Partitions;
  std::unique_ptr<Potential> create_partitioned_potential(
    Partition_Mode mode,
    const Potential_Model& model,
    const std::vector<std::string>& tokens,
    const Box& box,
    Atom& atom,
    const RunInput& input);
  std::unique_ptr<Potential> bind_collective(std::unique_ptr<Collective> potential);
  std::unique_ptr<Potential> create_cached_molecular(Atom& atom);
  std::unique_ptr<Potential> create_spin_partitions(const NEP_Spin_Model_File& file);
  void compute_spin_partitions(Box& box);
  std::unique_ptr<MolecularInput> molecular_input_;
  std::unique_ptr<NEP_Model_File> first_nep_input_;
  std::unique_ptr<Potential> first_domain_potential_;
  MultiGPU* multigpu_ = nullptr;
  std::vector<std::unique_ptr<NEP_Model>> nep_models_;
  std::vector<Potential_Partitions> partitioned_;
  Neighbor_Request request_;
  std::unique_ptr<NeighborManager> fallback_;
  void complete_neighbors(Box& box, int n, const GPU_Vector<double>& position);
  enum class PotentialMode { Unspecified, Sum, Average };
  PotentialMode potential_mode_ = PotentialMode::Unspecified;

#ifdef GPUMD_WPE_ENABLED
  WpeGpumdStageState wpe_stage_state_;
#endif
  double temperature_ = 0;
  double delta_T_ = 0;
  std::vector<std::unique_ptr<Potential>> potentials_;
  std::unique_ptr<Spin_Runtime> spin_runtime_;
  bool is_fcp_ = false;
  bool has_non_nep_ = false;
  bool is_short_range_nep_ = false;

  void prepare_compute(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    int* position_image);
  void average_properties(
    int n,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    gpuStream_t stream);
  void compute_potentials(Force_Input input);
};
