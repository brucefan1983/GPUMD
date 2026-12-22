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
#include "utilities/gpu_scan.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
class Box;
struct Force_Domain;

class DFTD3
{
public:
  struct DFTD3_Para {
    float s6 = 0.0;
    float s8 = 0.0;
    float a1 = 0.0;
    float a2 = 0.0;
    int damping = 0; // 0: BJ damping, 1: zero damping, D3(0)
    float sr6 = 0.0;
    float sr8 = 1.0;
    int atomic_number[94];
  };

  DFTD3_Para dftd3_para;

  float rc_radial = 15.0;
  float rc_angular = 10.0;

  struct ExpandedBox {
    int num_cells[3];
    float h[18];
  };

  void compute(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
  void compute(const Force_Domain& domain);
  void compute_large_box(const Force_Domain& domain);

  void initialize(
    std::string& ex_functional,
    const float rc_radial,
    const float rc_angular,
    const int num_types,
    const int* atomic_numbers,
    const std::string& damping = "bj");

private:
  struct Cell_List {
    int bins[3];
    GPU_Vector<int> count;
    GPU_Vector<int> sum;
    GPU_Vector<int> contents;

    void update(const Force_Domain& domain, Box& box, double cutoff, GPU_Exclusive_Scan& scan);
  };

  Cell_List radial_;
  Cell_List angular_;
  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<float> cn_w_;
  GPU_Vector<float> cn_dw_;
  GPU_Vector<float> c6_ref_;
  GPU_Vector<float> dc6_sum_;
  GPU_Vector<float> dc8_sum_;
  GPU_Vector<int> NN_radial_;
  GPU_Vector<int> NL_radial_;
  GPU_Vector<int> NN_angular_;
  GPU_Vector<int> NL_angular_;
  GPU_Vector<float> r12_;
  GPU_Vector<int> overflow_atom_;
  bool elements_checked_ = false;
  void prepare(const Force_Domain& domain);
  void check_elements(const Force_Domain& domain);
  void compute_small_box(const Force_Domain& domain, const ExpandedBox& ebox);
};
