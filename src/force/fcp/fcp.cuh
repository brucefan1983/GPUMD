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

struct FCP_Data {
  GPU_Vector<int> i2, j2, index2;
  GPU_Vector<int> i3, j3, k3, index3;
  GPU_Vector<int> i4, j4, k4, l4, index4;
  GPU_Vector<int> i5, j5, k5, l5, m5, index5;
  GPU_Vector<int> i6, j6, k6, l6, m6, n6, index6;
  GPU_Vector<float> u, r0, pfv, xij2, yij2, zij2, xij3, yij3, zij3;
  GPU_Vector<float> phi2, phi3, phi4, phi5, phi6;
  GPU_Vector<float> weight4, weight5, weight6;
};

class FCP : public Potential
{
public:
  FCP(FILE* fid, const int num_types, const int N, const Box& box);
  virtual ~FCP(void);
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
  FCP_Data fcp_data_;
  GPU_Vector<double> total_force_;
  void read_r0(const int N, std::vector<float>& r0);
  void read_fc2(const int N, const Box& box, const std::vector<float>& r0);
  void read_fc3(const int N, const Box& box, const std::vector<float>& r0);
  void read_fc4(const int N);
  void read_fc5(const int N);
  void read_fc6(const int N);
};
