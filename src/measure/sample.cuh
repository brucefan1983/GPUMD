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
#include "model/spatial.cuh"
#include <array>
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
  void begin() { valid_ = false; }
  GPU_Vector<double>& source(Atom& atom) const { return atom.*source_; }
  const std::vector<double>* cached(Atom& atom) { return valid_ ? &get(atom) : nullptr; }
  const std::vector<double>& read(Atom& atom, std::vector<double>& scratch);
  const std::vector<double>& get(Atom& atom, bool enabled = true);

private:
  using Source = GPU_Vector<double> Atom::*;
  using Host = std::vector<double> Atom::*;
  Source source_;
  Host host_;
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
  void begin();
  void invalidate_forces();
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
    if (search_.cells)
      search_.cells->candidates = list;
  }
  Structure_Cells& cells() { return *search_.cells; }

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
  Spatial_Search search_;
  size_t virial_ready_ = 0;
  bool charge_ready_ = false;
  bool bec_ready_ = false;
  std::vector<float> bec_;
  std::vector<double> total_;
  std::vector<GPU_Vector<double>> partial_;
};
