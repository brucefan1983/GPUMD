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
#include <string>
#include <vector>

std::vector<std::string> fcp_parameter_files(const char* filename);

class MultiGPU;

struct Host_Clusters {
  std::vector<int> atom[6], index;
  std::vector<float> phi, weight, xij, yij, zij;
};

struct FCP_Clusters {
  GPU_Vector<int> atom[6], index;
  GPU_Vector<float> phi, weight, xij, yij, zij;
};

struct FCP_Data {
  FCP_Clusters clusters[7];
  GPU_Vector<float> u, r0, pfv;
  std::vector<int> ids;
  int owned = 0;
};

class FCP : public Potential
{
public:
  FCP(FILE* fid, const int num_types, const int N, const Box& box, bool distributed = false);
  virtual ~FCP(void);
  double partition_cutoff() const override;
  void compute_partitions(MultiGPU& devices, Box& box, bool rebuilt);
  void compute(const Force_Input& input) override;

protected:
  int heat_order_;
  std::string file_path_;
  Host_Clusters model_[7];
  std::vector<float> r0_;
  std::vector<FCP_Data> partitions_;
  std::vector<GPU_Vector<double>> partial_forces_;
  std::vector<int> local_index_;
  std::vector<float> local_r0_;
  void prepare_partition(FCP_Data& data);
  void compute_raw(FCP_Data& data, const Force_Domain& domain, double* total_force);
  void read_r0(const int N, std::vector<float>& r0);
};
