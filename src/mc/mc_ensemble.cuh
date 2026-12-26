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
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "nep_energy.cuh"
#include "utilities/gpu_vector.cuh"
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

class MC_Ensemble
{
public:
  MC_Ensemble(
    const std::vector<std::string>& tokens,
    const std::string& potential_file_name,
    const std::string& column_description =
      "num_MD_steps  acceptance_ratio [species_concentrations]");
  virtual ~MC_Ensemble(void);

  virtual void compute(
    int md_step,
    double temperature,
    Atom& atom,
    Box& box,
    std::vector<Group>& group,
    int grouping_method,
    int group_id) = 0;

protected:
  int num_steps_mc_ = 0;
  std::mt19937 rng_;

  std::ofstream mc_output_;

  GPU_Vector<int> NN_radial_;
  GPU_Vector<int> NN_angular_;
  GPU_Vector<int> type_after_;
  GPU_Vector<int> local_type_before_;
  GPU_Vector<int> local_type_after_;
  GPU_Vector<int> t2_radial_before_;
  GPU_Vector<int> t2_radial_after_;
  GPU_Vector<int> t2_angular_before_;
  GPU_Vector<int> t2_angular_after_;
  GPU_Vector<float> x12_radial_;
  GPU_Vector<float> y12_radial_;
  GPU_Vector<float> z12_radial_;
  GPU_Vector<float> x12_angular_;
  GPU_Vector<float> y12_angular_;
  GPU_Vector<float> z12_angular_;
  GPU_Vector<float> pe_before_;
  GPU_Vector<float> pe_after_;

  NEP_Energy nep_energy_;

  void allocate_swap_workspace();
  void prepare_swap(const Atom& atom, const Box& box);
  float compute_energy_difference(
    const Atom& atom, const Box& box, int num_local_atoms, const int* local_atoms);
  bool check_if_small_box(const double rc, const Box& box);
};
