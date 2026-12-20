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
#include "force/potential.cuh"
#include "utilities/gpu_vector.cuh"
#include <stdio.h>
#include <vector>

class MultiGPU;

template <typename I, typename F>
struct FCP_Clusters {
  I atom[6], index;
  F xij, yij, zij, weight, phi;
};

struct FCP_Data {
  FCP_Clusters<GPU_Vector<int>, GPU_Vector<float>> clusters[7];
  GPU_Vector<float> u, r0, pfv;
  GPU_Vector<double> total_force;
  std::vector<int> ids;
  int owned = 0;
};

class FCP : public Potential
{
public:
  FCP(FILE* fid, const int num_types, const int N, const Box& box, bool distributed = false);
  virtual ~FCP(void);
  double partition_cutoff() const override;
  void compute_partitions(MultiGPU& devices, Box& box);
  void compute(
    const int number_of_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;

protected:
  int order_, heat_order_, number2_, number3_, number4_, number5_, number6_;
  char file_path_[200];
  FCP_Clusters<std::vector<int>, std::vector<float>> model_[7];
  std::vector<float> r0_;
  std::vector<FCP_Data> partitions_;
  void finish_order(int order);
  void prepare_partition(FCP_Data& data, int owned, GPU_Vector<int>& ids);
  void compute_raw(
    FCP_Data& data,
    int local,
    int owned,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);
  void read_r0(const int N, std::vector<float>& r0);
  void read_fc2(const int N, const Box& box, const std::vector<float>& r0);
  void read_fc3(const int N, const Box& box, const std::vector<float>& r0);
  void read_fc4(const int N);
  void read_fc5(const int N);
  void read_fc6(const int N);
};
