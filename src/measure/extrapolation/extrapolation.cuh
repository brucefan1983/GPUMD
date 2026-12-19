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

#ifdef USE_HIP
#include <hipblas/hipblas.h>
#else
#include <cublas_v2.h>
#endif
#include "force/force.cuh"
#include "measure/action.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "nep_extrapolation.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdio.h>
#include <string>
#include <vector>

class Extrapolation : public Action
{
public:
  Extrapolation(const std::vector<std::string>& tokens);

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void post_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    Atom& atom,
    Box& box) override;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

  FILE* f;
  std::vector<double> cpu_gamma;
  Atom* atom;
  Box* box;
  int B_size_per_atom;
  int check_interval = 1;
  int dump_interval = 1;
  int last_dump = 0;
  double gamma_low = 0;
  double gamma_high = 1e100;
  double max_gamma; // global maximum
  std::string asi_file_name;
  std::string nep_file_name;

private:
  struct Workspace {
    std::vector<GPU_Vector<double>> asi;
    GPU_Vector<double> gamma_full, gamma;
    GPU_Vector<double*> blas_A, blas_x, blas_y;
    std::vector<double*> cpu_blas_A, cpu_blas_x, cpu_blas_y;
    gpublasHandle_t handle;
  };

  NEP_Measurement<NEP_Extrapolation> models_;
  std::vector<Workspace> workspaces_;
  void prepare_projection(int p, int n, const int* ids);
  void project(Workspace& workspace, int n);
  void load_asi();
  void dump();
  void calculate_gamma();
};
