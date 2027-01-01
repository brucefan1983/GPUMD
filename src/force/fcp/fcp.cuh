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

struct FCP_Clusters {
  GPU_Vector<int> atom[6], index;
  GPU_Vector<float> phi, weight, xij, yij, zij;
};

struct FCP_Data {
  FCP_Clusters clusters[7];
  GPU_Vector<float> u, pfv;
  GPU_Vector<double> r0, total_force;
};

class FCP : public Potential
{
public:
  FCP(FILE* fid, const int num_types, const int N, const Box& box);
  virtual ~FCP(void);
  void compute(const Force_Input& input) override;

protected:
  int heat_order_;
  std::string file_path_;
  FCP_Data fcp_data_;
  void compute_raw(FCP_Data& data, const Force_Domain& domain);
  void read_r0(const int N, std::vector<double>& r0);
};
