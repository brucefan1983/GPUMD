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
#include "dump/xyz_output.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "model/spatial.cuh"
#include "multigpu/multigpu.cuh"
#include <algorithm>
#include <array>
#include <memory>
#include <vector>

class Force;
class Measure_Sample;

struct Structure_Partition {
  GPU_Vector<double> histogram;
  Structure_Cells cells;
  const MultiGPU::Partition* local = nullptr;
  std::vector<double> host;
};

struct Structure_Data {
  enum Layout { Histogram, Indexed };
  const GPU_Vector<int>& type;
  const GPU_Vector<double>& position;
  Structure_Cells& cells;
  int count;
  const int* centers;
  Structure_Partition* part = nullptr;

  GPU_Vector<double>& histogram(GPU_Vector<double>& single, size_t n) const
  {
    if (!part)
      return single;
    auto& buffer = part->histogram;
    if (buffer.size() != n)
      buffer.resize_reuse(n);
    buffer.fill(0.0);
    return buffer;
  }
  template <typename T>
  void collect(GPU_Vector<T>& buffer, std::vector<T>& counts, std::vector<T>& partial) const
  {
    if (!part) {
      buffer.copy_to_host(counts.data());
      return;
    }
    if (partial.size() < counts.size())
      partial.resize(counts.size());
    buffer.copy_to_host(partial.data());
    for (size_t i = 0; i < counts.size(); ++i)
      counts[i] += partial[i];
  }
  void collect(GPU_Vector<double>& buffer, std::vector<double>& counts) const
  {
    if (part)
      collect(buffer, counts, part->host);
  }

  void
  collect_rows(const GPU_Vector<double>& buffer, std::vector<double>& values, size_t columns) const
  {
    if (buffer.size() != type.size() * columns)
      PRINT_INPUT_ERROR("Unexpected structure output size.");
    if (part) {
      const auto& ids = part->local->cpu_global_id;
      part->host.resize(ids.size() * columns);
      buffer.copy_to_host(part->host.data(), part->host.size());
      for (size_t i = 0; i < ids.size(); ++i)
        std::copy_n(
          part->host.data() + i * columns, columns, values.data() + size_t(ids[i]) * columns);
      return;
    }
    buffer.copy_to_host(values.data());
  }

  void select(const std::vector<Group>& groups, int method, int group)
  {
    if (method < 0)
      return;
    const auto& g = (part ? part->local->group : groups)[method];
    count = g.cpu_size[group];
    centers = g.ids(group);
  }
};

class Sample_Field
{
public:
  Sample_Field(GPU_Vector<double> Atom::* source, std::vector<double> Atom::* host = nullptr)
    : source_(source), host_(host)
  {
  }
  void bind(Measure_Sample* sample) { sample_ = sample; }
  void begin() { valid_ = false; }
  GPU_Vector<double>& source(Atom& atom) const { return atom.*source_; }
  const std::vector<double>* cached(Atom& atom) { return sample_ || valid_ ? &get(atom) : nullptr; }
  const std::vector<double>& read(Atom& atom, std::vector<double>& scratch);
  const std::vector<double>& get(Atom& atom, bool enabled = true);

private:
  using Source = GPU_Vector<double> Atom::*;
  using Host = std::vector<double> Atom::*;
  Source source_;
  Host host_;
  Measure_Sample* sample_ = nullptr;
  bool valid_ = false;
  std::vector<double> data_;
};

class Measure_Sample
{
public:
  void finish_output()
  {
    if (xyz_)
      xyz_->wait();
  }
  XYZ_Output& xyz()
  {
    if (!xyz_)
      xyz_ = std::make_unique<XYZ_Output>();
    return *xyz_;
  }
  void bind(MultiGPU* gpu);
  MultiGPU* multigpu() const { return gpu_; }
  void synchronize()
  {
    if (gpu_)
      gpu_->synchronize();
  }
  void begin();
  void invalidate_forces();
  void gather(GPU_Vector<double> Atom::* source, std::vector<double>& values);
  void set_predicted_charge(bool predicted) { predicted_charge_ = predicted; }
  void copy_types(Atom& atom, std::vector<int>& values);
  const std::vector<float>& charge(Atom& atom, Force& force, bool enabled, bool predicted);
  const std::vector<float>& bec(Force& force, bool enabled);
  const std::vector<double>&
  read(Atom& atom, Sample_Field& field, int components, const Group* group, int label);
  const std::vector<float>& read_charge(Atom& atom, Force& force, const Group* group, int label);
  const std::vector<float>& read_bec(Atom& atom, Force& force, const Group* group, int label);

  void prepare_cells(int n);
  void use_candidates(Candidate_List list)
  {
    if (cells_)
      cells_->candidates = list;
  }
  Structure_Cells& cells() { return *cells_; }

  void prepare_virial(int components);
  const std::vector<double>& virial(GPU_Vector<double>& data, size_t components);
  const std::vector<double>& virial(GPU_Vector<double>& data)
  {
    return virial(data, total_.size());
  }
  Sample_Field position{&Atom::position_per_atom, &Atom::cpu_position_per_atom};
  Sample_Field velocity{&Atom::velocity_per_atom, &Atom::cpu_velocity_per_atom};
  Sample_Field spin{&Atom::spin_per_atom, &Atom::cpu_spin_per_atom};
  Sample_Field spin_velocity{&Atom::spin_velocity_per_atom, &Atom::cpu_spin_velocity_per_atom};
  Sample_Field force{&Atom::force_per_atom};
  Sample_Field mforce{&Atom::mforce_per_atom};
  Sample_Field potential{&Atom::potential_per_atom};
  Sample_Field unwrapped{&Atom::unwrapped_position};
  Sample_Field atom_virial{&Atom::virial_per_atom};
  Sample_Field mass{&Atom::mass, &Atom::cpu_mass};

  double structure_cutoff = 0.0;
  Structure_Data structure_data(
    const Atom& atom, const Box& box, int p, Structure_Data::Layout layout, bool bead = false);

private:
  std::array<Sample_Field*, 10> fields()
  {
    return {
      &position,
      &velocity,
      &spin,
      &spin_velocity,
      &force,
      &mforce,
      &potential,
      &unwrapped,
      &atom_virial,
      &mass};
  }
  GPU_Vector<float>& charge_source(Atom& atom, Force& force) const;
  GPU_Vector<float>& bec_source(Force& force) const;
  GPU_Vector<double> gathered_double_;
  GPU_Vector<float> gathered_float_;
  std::vector<double> scratch_double_;
  std::vector<float> scratch_float_;
  std::unique_ptr<XYZ_Output> xyz_;
  std::unique_ptr<Structure_Cells> cells_;
  MultiGPU* gpu_ = nullptr;
  std::vector<Structure_Partition> parts_;
  size_t virial_ready_ = 0;
  bool charge_ready_ = false;
  bool predicted_charge_ = false;
  bool bec_ready_ = false;
  std::vector<float> charge_;
  std::vector<float> bec_;
  std::vector<double> total_;
  std::vector<GPU_Vector<double>> partial_;
};
