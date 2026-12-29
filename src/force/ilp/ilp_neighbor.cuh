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
#include "force/potential.cuh"

constexpr int MAX_TYPE_ILP_NEP = 7;
constexpr int MAX_ILP_NEIGHBOR_CBN = 3;
constexpr int MAX_ILP_NEIGHBOR_TMD = 6;

struct ILP_Normal_Para {
  float cutoff_sq[MAX_TYPE_ILP_NEP][MAX_TYPE_ILP_NEP] = {};
  float max_cutoff_sq = 0.0f;
  bool tmd[MAX_TYPE_ILP_NEP] = {};
};

struct ILP_Neighbor_Status {
  int inter, intra;
  int normal_limit, atom, missing;

  __host__ __device__ bool overflow() const { return inter || intra; }
  void check() const;
};

struct ILP_Layers {
  const int* layer;
  const int* sublayer;
  const int* global_id;
};

struct ILP_Data {
  ILP_Normal_Para normal;
  GPU_Vector<int> NN, NL, reduce_NL;
  GPU_Vector<int> ilp_NN, ilp_NL, ilp_reverse;
  GPU_Vector<float> f12x, f12y, f12z;
  GPU_Vector<float> f12x_ilp_neigh, f12y_ilp_neigh, f12z_ilp_neigh;

  double inter_cutoff_sq;

  void set_cutoffs(int i, int j, double normal_rc, double inter_rc, double& rc);
  void initialize(int n, int normal_capacity, double rc, double intra_rc);
  void resize_inter(int slots);
  template <typename Parameters, typename Kernel>
  void compute_interlayer(
    const Force_Domain& domain, const Parameters& parameters, Kernel gpu_find_force)
  {
    const int n = domain.num_owned;
    gpu_find_force<<<(domain.num_centers - 1) / 128 + 1, 128, 0, domain.stream>>>(
      parameters,
      domain.num_centers,
      n,
      domain.box,
      NN.data(),
      NL.data(),
      ilp_NN.data(),
      ilp_NL.data(),
      domain.type,
      domain.position,
      domain.position + domain.position_stride,
      domain.position + 2 * domain.position_stride,
      domain.force,
      domain.force + n,
      domain.force + 2 * n,
      domain.virial,
      domain.potential,
      f12x.data(),
      f12y.data(),
      f12z.data(),
      f12x_ilp_neigh.data(),
      f12y_ilp_neigh.data(),
      f12z_ilp_neigh.data());
    GPU_CHECK_KERNEL
    reduce_forces(domain);
  }
  void build_reverse(
    const Force_Domain& domain,
    const int* intra_NN,
    const int* intra_NL,
    ILP_Neighbor_Status* status);

private:
  void reduce_forces(const Force_Domain& domain);
  double max_normal_rc_ = 0.0;
};

struct ILP_Intra_Data {
  GPU_Vector<int> NN, NL;
  GPU_Vector<double> f12x, f12y, f12z;
  GPU_Vector<ILP_Neighbor_Status> status;

  double intra_cutoff_sq;
  void initialize(ILP_Data& ilp, int n, int normal_capacity, double rc, double intra_rc);
  void update(
    ILP_Data& ilp,
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const ILP_Layers& layers);
  void sum_forces(const Force_Domain& domain) const
  {
    Potential::find_properties_many_body(
      domain, NN.data(), NL.data(), f12x.data(), f12y.data(), f12z.data());
  }
};
