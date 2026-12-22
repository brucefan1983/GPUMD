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
#include "force/nep/nep_neighbor.cuh"
#include "utilities/common.cuh"

class Atom;
class NEP_Model_File;

NEP_Model_File read_nep_measurement(const char* file_potential);

struct NEP_Measurement_Parameters {
  float rc_radial_max = 0.0f;
  float rc_radial[NUM_ELEMENTS];
  float rc_angular[NUM_ELEMENTS];
  int MN_radial = 200;
  int smooth_cutoff = 1;
  int MN_angular = 100;
  int n_max_radial = 0;
  int n_max_angular = 0;
  int L_max = 0;
  int dim_angular;
  int has_q_222 = 0;
  int has_q_1111 = 0;
  int has_q_112 = 0;
  int has_q_123 = 0;
  int has_q_233 = 0;
  int has_q_134 = 0;
  int num_L;
  int basis_size_radial = 8;
  int basis_size_angular = 8;
  int num_types_sq = 0;
  int num_c_radial = 0;
  int num_types = 0;
  void initialize(const NEP_Model_File& model);
};

struct NEP_Measurement_Data {
  GPU_Vector<float> Fp, sum_fxyz, parameters;
  GPU_Vector<int> NN_radial, NL_radial, NN_angular, NL_angular;
  GPU_Vector<int> type;
  GPU_Vector<NEP_Neighbor_Error> neighbor_error;
  NeighborManager neighbor;
  void initialize(
    const NEP_Model_File& model,
    const NEP_Measurement_Parameters& params,
    const Atom& atom,
    const char* type_error);
};
