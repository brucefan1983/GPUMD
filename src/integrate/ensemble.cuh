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
#include "multigpu/multigpu.cuh"
#include "thermo.cuh"
#include "utilities/gpu_vector.cuh"
#include <algorithm>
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

template <typename T, bool component_major = false>
class Ensemble_Atom_State
{
public:
  void initialize(MultiGPU* multi, int n, size_t width = 1)
  {
    if (multi)
      initialize(*multi, -1, 0, width);
    else {
      fields_.resize(1);
      if (fields_[0].size() != width * n)
        fields_[0].resize(width * n);
    }
  }
  void update(MultiGPU* multi)
  {
    if (multi)
      update(*multi);
  }

  void initialize(MultiGPU& multi, int group = -1, int grouping_method = 0, size_t width = 1)
  {
    width_ = width;
    label_ = group;
    grouping_method_ = grouping_method;
    ids_.resize(multi.number_of_partitions());
    fields_.resize(multi.number_of_partitions());
    for (int p = 0; p < multi.number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(multi.device_id(p));
      auto& part = multi.partition(p);
      auto& ids = ids_[p];
      ids.resize(size(part));
      for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = global_id(part, i);
      if (fields_[p].size() != width_ * ids.size())
        fields_[p].resize(width_ * ids.size());
    }
  }

  void update(MultiGPU& multi)
  {
    bool changed = false;
    for (int p = 0; p < multi.number_of_partitions() && !changed; ++p) {
      auto& part = multi.partition(p);
      const auto& ids = ids_[p];
      changed = ids.size() != size(part);
      for (size_t i = 0; i < ids.size() && !changed; ++i)
        changed = ids[i] != global_id(part, i);
    }
    if (!changed)
      return;
    multi.synchronize();
    std::vector<T> global(width_ * multi.number_of_atoms()), local;
    for (int p = 0; p < multi.number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(multi.device_id(p));
      local.resize(width_ * ids_[p].size());
      fields_[p].copy_to_host(local.data());
      for (size_t i = 0; i < ids_[p].size(); ++i) {
        if (component_major) {
          for (size_t d = 0; d < width_; ++d)
            global[ids_[p][i] + d * multi.number_of_atoms()] = local[i + d * ids_[p].size()];
        } else
          std::copy_n(local.data() + width_ * i, width_, global.data() + width_ * ids_[p][i]);
      }
    }
    initialize(multi, label_, grouping_method_, width_);
    for (int p = 0; p < multi.number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(multi.device_id(p));
      local.resize(width_ * ids_[p].size());
      for (size_t i = 0; i < ids_[p].size(); ++i) {
        if (component_major) {
          for (size_t d = 0; d < width_; ++d)
            local[i + d * ids_[p].size()] = global[ids_[p][i] + d * multi.number_of_atoms()];
        } else
          std::copy_n(global.data() + width_ * ids_[p][i], width_, local.data() + width_ * i);
      }
      fields_[p].copy_from_host(local.data());
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  std::vector<GPU_Vector<T>>& fields() { return fields_; }
  T* data(int p) { return fields_[p].data(); }
  const std::vector<int>& ids(int p) const { return ids_[p]; }

private:
  size_t size(const MultiGPU::Partition& part) const
  {
    return label_ < 0 ? part.atom.number_of_atoms : part.group[grouping_method_].cpu_size[label_];
  }

  int global_id(const MultiGPU::Partition& part, size_t i) const
  {
    if (label_ < 0)
      return part.cpu_global_id[i];
    const auto& g = part.group[grouping_method_];
    return part.cpu_global_id[g.cpu_contents[g.cpu_size_sum[label_] + i]];
  }

  size_t width_ = 1;
  int label_ = -1;
  int grouping_method_ = 0;
  std::vector<std::vector<int>> ids_;
  std::vector<GPU_Vector<T>> fields_;
};

class Ensemble
{
public:
  void bind(MultiGPU& multigpu)
  {
    multigpu_ = multigpu.number_of_partitions() > 1 ? &multigpu : nullptr;
  }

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
    GPU_Vector<double>& thermo);

  void find_thermo(
    const double volume,
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& potential_per_atom,
    const GPU_Vector<double>& velocity_per_atom,
    const GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& thermo);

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

  struct Local {
    gpu_detail::Device_Guard guard;
    Atom& atom;
    gpuStream_t stream;
    const int* global_id;

    Local(MultiGPU* multi, int p, Atom& global, gpuStream_t default_stream = nullptr)
      : guard(multi ? multi->partition(p).device_id : 0, multi != nullptr),
        atom(multi ? multi->partition(p).atom : global),
        stream(multi ? multi->partition(p).stream.get() : default_stream),
        global_id(multi ? multi->partition(p).global_id.data() : nullptr)
    {
    }
  };

protected:
  MultiGPU* multigpu_ = nullptr;
  int partition_count() const { return multigpu_ ? multigpu_->number_of_partitions() : 1; }

  void scale_positions_npt(Atom& atom, const double* factors);
  void scale_group(int label, double factor);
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
  void initialize_group_com_velocity_workspace(const int number_of_groups);

  void velocity_verlet(
    const bool is_step1,
    const double time_step,
    const std::vector<Group>& group,
    Atom& atom,
    const gpuStream_t stream = nullptr);

#ifdef USE_NEPCG
  void velocity_verlet_cg(
    const bool is_step1, const double time_step, const std::vector<Group>& group, Atom& atom);
#endif

  void velocity_verlet_v(const double time_step, const std::vector<Group>& group, Atom& atom);
  void velocity_verlet_x(const double time_step, const std::vector<Group>& group, Atom& atom);

  void scale_velocity_global(const double factor, GPU_Vector<double>& velocity_per_atom);

  void find_vc_and_ke(
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& velocity_per_atom,
    double* vcx,
    double* vcy,
    double* vcz,
    double* ke);

  void scale_velocity_local(
    const double factor_1,
    const double factor_2,
    const double* vcx,
    const double* vcy,
    const double* vcz,
    const double* ke,
    const std::vector<Group>& group,
    GPU_Vector<double>& velocity_per_atom);
};
