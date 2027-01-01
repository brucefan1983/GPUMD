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
#include "nep_batch_data.cuh"
#include <fstream>
#include <string>
#include <vector>

class Dataset;
class NEP_Energy_Parameters;
class NEP_Energy_Reader;
struct Structure;

class EnergyDifference
{
public:
  void prepare_dataset(Dataset& dataset);
  void set_energy_reference(const Dataset& dataset, const std::vector<double>& reference);

  static std::string read_structure_name(
    const std::string& comment_line, const std::string& xyz_filename, const int line_number);
  void read_train(
    NEP_Energy_Parameters& para,
    std::vector<Structure>& structures_train,
    const int batch_size,
    int& num_batches,
    std::vector<int>& batch_sizes,
    const NEP_Energy_Reader& reader);
  void read_test(
    const NEP_Energy_Parameters& para,
    const std::vector<Structure>& structures_test,
    const bool has_test_set,
    const NEP_Energy_Reader& reader);
  double get_rmse_train(Dataset& dataset, const int batch_id, const int device_id);
  double get_rmse_test(Dataset& dataset, const int device_id);

private:
  struct Total_Energy {
    GPU_Vector<double> gpu;
    std::vector<double> cpu;
  };
  NEP_Batch_Data<Total_Energy> total_energy_;

  struct Term {
    std::string name;
    double coefficient;
  };

  struct Entry {
    std::vector<Term> terms;
    int line_number;
    float weight = 1.0f;
  };

  struct Combination {
    int batch;
    std::vector<int> local;
    std::vector<double> coefficient;
    double ref_total_eV;
    float weight;
  };

  std::vector<Entry> entries_;
  std::vector<bool> is_entry_in_train_;
  std::vector<bool> is_entry_in_test_;
  std::vector<Combination> combinations_train_;
  std::vector<Combination> combinations_test_;

  static Entry parse_line(const std::vector<std::string>& tokens, const int line_number);
  static std::vector<Entry> read_entries(std::ifstream& input);
  static std::vector<Combination> resolve(
    const std::vector<Entry>& entries,
    const std::vector<Structure>& structures,
    const NEP_Energy_Parameters& para,
    const std::vector<int>& batch_sizes,
    const char* xyz_filename,
    std::vector<bool>& is_in_set,
    const NEP_Energy_Reader& reader);
  double get_rmse(
    const std::vector<Combination>& combinations,
    Dataset& dataset,
    const int batch_id,
    const int device_id);
};
