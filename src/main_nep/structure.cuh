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
#include <string>
#include <vector>

class NEP_Parameters;
class Dataset;
struct XYZ_Record;

struct Structure {
  int index_in_file = 0;
  int pbc = 7;
  int num_cell[3];
  int num_atom;
  int has_virial = 0;
  float weight;
  double energy = 0.0;
  double energy_total = 0.0;
  float energy_weight = 1.0f;
  float virial[6];
  float box_original[9];
  float volume;
  float box[18];
  std::vector<int> type;
  std::vector<float> x;
  std::vector<float> y;
  std::vector<float> z;
  std::vector<float> fx;
  std::vector<float> fy;
  std::vector<float> fz;
  std::vector<float> force_weight;
  std::string name;
};

class NEP_Data_Reader
{
public:
  explicit NEP_Data_Reader(NEP_Parameters& para) : para_(para) {}
  virtual ~NEP_Data_Reader() = default;
  bool read_structures(bool is_train, std::vector<Structure>& structures);
  virtual bool uses_grouped_batches() const { return false; }
  virtual void prepare_train(std::vector<Structure>&, int, int&, std::vector<int>&) {}
  virtual void prepare_test(const std::vector<Structure>&, bool) {}
  virtual void prepare_dataset(Dataset&) {}

protected:
  NEP_Parameters& para_;
  virtual void begin_reading() {}
  virtual void read_structure(const XYZ_Record& record, Structure& structure);
  virtual void print_summary(const std::vector<Structure>&) const {}
  void read_geometry(const XYZ_Record& record, Structure& structure) const;
  void read_energy(const XYZ_Record& record, Structure& structure, bool required) const;
};

void read_nep_boundaries(const XYZ_Record& record, Structure& structure, bool allow_slab = false);
void print_nep_boundaries(const std::vector<Structure>& structures);
