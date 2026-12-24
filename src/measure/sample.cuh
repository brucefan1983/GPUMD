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
#include "structure/structure_partition.cuh"
#include <array>
#include <deque>
#include <memory>
#include <vector>

class Force;
class Measure_Sample;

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
  const std::vector<double>& read(Atom& atom, std::vector<double>& scratch);
  const std::vector<double>& get(Atom& atom, bool enabled = true, int method = -1, int group = -1);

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
  void begin();
  void invalidate_forces();
  bool packed(int method) const { return gpu_ && method >= 0; }
  void copy_types(Atom& atom, std::vector<int>& values);
  void copy_local(int p, GPU_Vector<double>& source, std::vector<double>& values);
  const std::vector<float>&
  charge(Atom& atom, Force& force, bool enabled, bool predicted, int method, int group);
  const std::vector<float>& bec(Force& force, bool enabled, int method, int group);
  GPU_Vector<float>& charge_source(Atom& atom, Force& force) const;
  GPU_Vector<float>& bec_source(Force& force) const;

  void prepare_cells(int n);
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

  const std::vector<double>& get(GPU_Vector<double> Atom::* field, int method = -1, int group = -1);
  const std::vector<float>& get(GPU_Vector<float> Atom::* field, int method, int group);
  double structure_cutoff = 0.0;
  Structure_Data structure_data(const Atom& atom, const Box& box, int p, bool bead = false);
  Structure_Data histogram_data(const Atom& atom, const Box& box, int p, bool bead = false);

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
  std::unique_ptr<XYZ_Output> xyz_;
  MultiGPU* gpu_ = nullptr;
  using Number = GPU_Vector<double> Atom::*;
  using Scalar = GPU_Vector<float> Atom::*;
  struct Field {
    Number number = nullptr;
    Scalar scalar = nullptr;
    int method = -1;
    int group = -1;
    bool valid = false;
    std::vector<double> values;
    std::vector<float> floats;
  };
  Field&
  find(GPU_Vector<double> Atom::* number, GPU_Vector<float> Atom::* scalar, int method, int group);
  template <typename T>
  const std::vector<T>& read_field(
    GPU_Vector<T> Atom::* key,
    Field& field,
    std::vector<T>& values,
    const std::vector<T>* full,
    std::vector<GPU_Vector<T>>& packed,
    std::vector<T>& host);
  std::deque<Field> fields_;
  std::vector<GPU_Vector<double>> packed_double_;
  std::vector<GPU_Vector<float>> packed_float_;
  std::vector<double> host_double_;
  std::vector<float> host_float_;
  std::vector<int> group_index_;
  int method_ = -1;
  std::unique_ptr<Structure_Cells> cells_;
  size_t virial_ready_ = 0;
  bool fields_ready_ = false;
  void wait_for_fields();
  bool charge_ready_ = false;
  bool bec_ready_ = false;
  std::vector<float> bec_;
  bool structure_ready_ = false;
  bool local_structure_ = false;
  std::vector<double> total_;
  std::vector<GPU_Vector<double>> partial_;
  Structure_Sample structure_;
  std::vector<Structure_Partition> parts_;
};
