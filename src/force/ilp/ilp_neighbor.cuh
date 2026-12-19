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

/*----------------------------------------------------------------------------80
Major contributors:
  Hekai Bu: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once
#include "force/neighbor.cuh"

constexpr int MAX_TYPE_ILP_NEP = 7;
constexpr int MAX_ILP_NEIGHBOR_CBN = 3;
constexpr int MAX_ILP_NEIGHBOR_TMD = 6;

struct ILP_Normal_Para {
  float cutoff_sq[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP] = {};
  bool tmd[MAX_TYPE_ILP_NEP] = {};
};

struct ILP_Neighbor_Status {
  int inter, intra;
  int normal_limit, atom, missing;

  __host__ __device__ bool overflow() const { return inter || intra; }
  void check() const;
};

struct ILP_Data {
  ILP_Normal_Para normal;
  GPU_Vector<int> NN, NL, reduce_NL;
  GPU_Vector<int> ilp_NN, ilp_NL, ilp_reverse;
  NeighborManager manager;
  GPU_Vector<float> f12x, f12y, f12z;
  GPU_Vector<float> f12x_ilp_neigh, f12y_ilp_neigh, f12z_ilp_neigh;

  void initialize(int n, int normal_capacity, double rc);
  void grow(int required);
  void build_reverse(const int* intra_NN, const int* intra_NL, ILP_Neighbor_Status* status);
  void find_normal_neighbors(
    const Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const int* sublayer,
    const int* radial_NN,
    const int* radial_NL,
    ILP_Neighbor_Status* status);
};

struct ILP_Intra_Data {
  GPU_Vector<int> NN, NL;
  GPU_Vector<double> f12x, f12y, f12z;
  GPU_Vector<ILP_Neighbor_Status> status;

  double inter_cutoff_sq, intra_cutoff_sq, candidate_radius;
  void initialize(ILP_Data& ilp, int n, int normal_capacity, double rc, double intra_rc);
  void update(
    ILP_Data& ilp,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const int* layer,
    const int* sublayer);
};
