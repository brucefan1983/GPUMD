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
#include <vector>
class NEP_Parameters;

class Dataset
{
public:
  int batch_index;
  int device_id;
  int Nc;
  int N;
  int max_Na;
  int max_NN_radial;
  int max_NN_angular;
  int total_NN_radial;
  int total_NN_angular;

  GPU_Vector<int> Na;
  GPU_Vector<int> Na_sum;
  std::vector<int> Na_cpu;
  std::vector<int> Na_sum_cpu;

  GPU_Vector<int> type;
  GPU_Vector<float> r;
  GPU_Vector<float> box;
  GPU_Vector<float> box_original;
  GPU_Vector<int> num_cell;
  GPU_Vector<int> pbc;

  GPU_Vector<int> NN_radial;
  GPU_Vector<int> NN_angular;
  GPU_Vector<int> NN_radial_sum;
  GPU_Vector<int> NN_angular_sum;

  GPU_Vector<double> energy;
  GPU_Vector<float> virial;
  GPU_Vector<float> force;
  std::vector<double> energy_cpu;
  std::vector<float> virial_cpu;
  std::vector<float> force_cpu;

  GPU_Vector<float> energy_weight_gpu;
  GPU_Vector<double> energy_ref_gpu;
  GPU_Vector<float> virial_ref_gpu;
  GPU_Vector<float> force_ref_gpu;
  std::vector<float> energy_weight_cpu;
  std::vector<double> energy_ref_cpu;
  std::vector<float> virial_ref_cpu;
  std::vector<float> force_ref_cpu;
  std::vector<float> weight_cpu;

  GPU_Vector<float> force_weight_gpu;

  std::vector<double> energy_error_cpu;
  GPU_Vector<double> energy_error_gpu;
  std::vector<float> error_cpu;
  GPU_Vector<float> error_gpu;

  std::vector<bool> has_type;

  std::vector<Structure> structures;

  void construct(
    NEP_Parameters& para,
    std::vector<Structure>& structures,
    int n1,
    int n2,
    int device_id,
    int batch_index);
  void set_energy_reference(const std::vector<double>& reference);
  std::vector<float> get_rmse_force(NEP_Parameters& para, const bool use_weight, int device_id);
  std::vector<double> get_rmse_energy(
    NEP_Parameters& para,
    double& energy_shift_per_structure,
    const bool use_weight,
    const bool do_shift,
    int device_id);
  std::vector<float> get_rmse_virial(
    NEP_Parameters& para, const bool use_weight, int device_id, int num_components = 6);

private:
  void copy_structures(std::vector<Structure>& structures_input, int n1, int n2);
  void find_has_type(NEP_Parameters& para);
  void find_Na();
  void initialize_gpu_data(NEP_Parameters& para);
  void find_neighbor(NEP_Parameters& para);
};

class NEP_Neighbor
{
public:
  GPU_Vector<int> NL_radial;
  GPU_Vector<int> NL_angular;
  GPU_Vector<float> x12_radial;
  GPU_Vector<float> y12_radial;
  GPU_Vector<float> z12_radial;
  GPU_Vector<float> x12_angular;
  GPU_Vector<float> y12_angular;
  GPU_Vector<float> z12_angular;

  void prepare(NEP_Parameters& para, Dataset& dataset, int device_id);

private:
  GPU_Vector<float> rc_radial_;
  GPU_Vector<float> rc_angular_;
  const Dataset* neighbor_dataset_ = nullptr;
};
