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
#include "utilities/gpu_scan.cuh"
#include <memory>
#include <vector>

class Box;
class Force;

struct Structure_Cells {
  GPU_Exclusive_Scan scan;
  GPU_Vector<int> counts, offsets, contents;
  static void checked_grid(Box& box, double cutoff, int num_atoms, int bins[3], const char* name);
  void build(
    int n,
    double width,
    const int* bins,
    Box& box,
    const GPU_Vector<double>& position,
    gpuStream_t stream = nullptr);
  void neighbors(
    int n,
    double cutoff,
    Box& box,
    const GPU_Vector<double>& position,
    GPU_Vector<int>& NN,
    GPU_Vector<int>& NL);
};

class Sample_Field
{
public:
  Sample_Field(GPU_Vector<double> Atom::* source, std::vector<double> Atom::* host = nullptr)
    : source_(source), host_(host)
  {
  }

  void begin() { valid_ = false; }
  GPU_Vector<double>& source(Atom& atom) const { return atom.*source_; }
  const std::vector<double>& get(Atom& atom, bool enabled = true);
  const std::vector<double>& read(Atom& atom, std::vector<double>& scratch);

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
  void invalidate_charge();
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

  GPU_Vector<float>& charge_source(Atom& atom, Force& force) const;
  GPU_Vector<float>& bec_source(Force& force) const;
  const std::vector<float>& charge(Atom& atom, Force& force, bool enabled);
  const std::vector<float>& bec(Force& force, bool enabled);

private:
  std::unique_ptr<XYZ_Output> xyz_;
  bool charge_ready_ = false;
  bool bec_ready_ = false;
  std::vector<float> bec_;
  std::unique_ptr<Structure_Cells> cells_;
  size_t virial_ready_ = 0;
  std::vector<double> total_;
  GPU_Vector<double> partial_;
};
