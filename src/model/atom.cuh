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
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

constexpr int VIRIAL_ROW_MAJOR[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};

class Box;
class MultiGPU;

class Atom
{
public:
  int number_of_atoms = 0;
  std::vector<std::string> type_symbols;
  std::vector<int> cpu_type;
  std::vector<int> cpu_type_size;
  std::vector<double> cpu_mass;
  std::vector<float> cpu_charge;
  std::vector<double> cpu_position_per_atom;
  std::vector<double> cpu_velocity_per_atom;
  std::vector<int> spin_type_active;
  std::vector<double> cpu_spin_per_atom;
  std::vector<double> cpu_spin_velocity_per_atom;
  GPU_Vector<int> type;
  GPU_Vector<double> mass;
  GPU_Vector<float> charge;
  GPU_Vector<double> position_per_atom;
  GPU_Vector<int> position_image;
  GPU_Vector<double> unwrapped_position;
  GPU_Vector<double> velocity_per_atom;
  GPU_Vector<double> spin_per_atom;
  GPU_Vector<double> spin_velocity_per_atom;
  GPU_Vector<double> mforce_per_atom;
  GPU_Vector<double> force_per_atom;
  GPU_Vector<double> heat_per_atom;
  GPU_Vector<double> virial_per_atom;
  GPU_Vector<double> potential_per_atom;
  GPU_Vector<float> model_charge;
  GPU_Vector<float> model_bec;
  MultiGPU* partitions = nullptr;
  bool has_spin = false;
  bool spin_velocity_initialized = false;
  int number_of_beads = 0;
  std::vector<GPU_Vector<double>> position_beads;
  std::vector<GPU_Vector<double>> velocity_beads;
  std::vector<GPU_Vector<double>> force_beads;
  std::vector<GPU_Vector<double>> potential_beads;
  std::vector<GPU_Vector<double>> virial_beads;

  static double default_mass(const std::string& symbol);
  int get_type(const std::string& symbol) const;
  const std::string& get_symbol(int n) const { return type_symbols[cpu_type[n]]; }
  std::vector<int> map_types(const std::vector<std::string>& symbols) const;
  int number_of_type(const std::string& symbol) const;
  void update_type_size();
  void print_type_size() const;
  void enable_unwrapped_position();
  void update_unwrapped_position(const Box& box, gpuStream_t stream = nullptr);
};
