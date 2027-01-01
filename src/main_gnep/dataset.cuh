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
#include "structure.cuh"
#include "utilities/gpu_vector.cuh"
#include <array>
#include <memory>
#include <vector>
class Parameters;

struct GNEPNeighbors {
  GPU_Vector<int> NN_radial;  // radial neighbor number
  GPU_Vector<int> NL_radial;  // radial neighbor list
  GPU_Vector<int> NN_angular; // angular neighbor number
  GPU_Vector<int> NL_angular; // angular neighbor list
  GPU_Vector<float> x12_radial;
  GPU_Vector<float> y12_radial;
  GPU_Vector<float> z12_radial;
  GPU_Vector<float> x12_angular;
  GPU_Vector<float> y12_angular;
  GPU_Vector<float> z12_angular;

  void resize(size_t atoms, size_t radial, size_t angular);
};

class Dataset
{
public:
  Dataset() = default;
  ~Dataset();

  std::unique_ptr<GNEPNeighbors> neighbors;
  cudaGraphExec_t training_graph = nullptr;
  int device_id = -1;
  int Nc;                      // number of configurations
  int N;                       // total number of atoms (sum of Na[])
  int max_Na;                  // number of atoms in the largest configuration
  int max_NN_radial;           // radial neighbor list size
  int max_NN_angular;          // angular neighbor list size
  float sum_energy_ref = 0.0f; // sum of reference energy for Nc
  int sum_virial_Nc;           // sum of configurations with virial
  bool all_type;               // whether include all types for structures

  GPU_Vector<int> Na;          // number of atoms in each configuration
  GPU_Vector<int> Na_sum;      // prefix sum of Na
  std::vector<int> Na_cpu;     // number of atoms in each configuration
  std::vector<int> Na_sum_cpu; // prefix sum of Na_cpu
  GPU_Vector<int> batch_idx;   // configuration index for each atom

  GPU_Vector<int> type;           // atom type (0, 1, 2, 3, ...)
  GPU_Vector<int> type_sum;       // prefix sum of type
  GPU_Vector<float> r;            // position
  GPU_Vector<float> box;          // (expanded) box and inverse box (18 components)
  GPU_Vector<float> box_original; // (original) box (9 components)
  GPU_Vector<int> num_cell;       // number of cells in the expanded box (3 components)

  GPU_Vector<float> energy;      // calculated energy in GPU
  GPU_Vector<float> virial;      // calculated virial in GPU
  GPU_Vector<float> force;       // calculated force in GPU
  std::vector<float> energy_cpu; // calculated energy in CPU
  std::vector<float> virial_cpu; // calculated virial in CPU
  std::vector<std::array<char, 48>> force_reference_text;
  std::vector<float> force_cpu; // calculated force in CPU

  GPU_Vector<float> energy_ref_gpu;       // reference energy in GPU
  GPU_Vector<float> virial_ref_gpu;       // reference virial in GPU
  GPU_Vector<float> force_ref_gpu;        // reference force in GPU
  GPU_Vector<float> temperature_ref_gpu;  // reference temperature in GPU
  std::vector<float> energy_ref_cpu;      // reference energy in CPU
  std::vector<float> virial_ref_cpu;      // reference virial in CPU
  std::vector<float> force_ref_cpu;       // reference force in CPU
  std::vector<float> weight_cpu;          // configuration weight in CPU
  GPU_Vector<float> weight_gpu;           // configuration weight in GPU
  std::vector<float> temperature_ref_cpu; // reference temeprature in CPU

  GPU_Vector<float> type_weight_gpu; // relative force weight for different atom types (GPU)

  GPU_Vector<float> error_gpu; // Per-configuration energy, virial, then force errors.
  std::vector<float> error_cpu;
  GPU_Vector<float> diff_gpu_e; // error in energy (before squared)
  GPU_Vector<float> diff_gpu_v; // error in virial (before squared)
  std::vector<int> has_virial;
  GPU_Vector<int> has_virial_gpu;

  std::vector<Structure> structures;

  void print_summary(const Parameters& para) const;
  void
  construct(Parameters& para, std::vector<Structure>& structures, int n1, int n2, int device_id);
  void collect_errors(const Parameters& para, bool use_weight);
  float energy_error(int n) const { return error_cpu[n]; }
  float virial_error(int n) const { return has_virial[n] ? error_cpu[Nc + n] : 0.0f; }
  float force_error(int n) const { return error_cpu[2 * Nc + n]; }

private:
  int min_NN_radial_;
  int min_NN_angular_;
  void copy_structures(std::vector<Structure>& structures_input, int n1, int n2);
  void find_virial_labels();
  void find_Na();
  void initialize_gpu_data(Parameters& para);
  void find_neighbor(Parameters& para);
};
