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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once

#include "force/long_range/ewald.cuh"
#include "force/long_range/nep_slab.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include <vector>

class RunInput;

struct Charge_Options {
  bool use_pppm = true;
  bool need_bec = false;
  bool need_peratom_virial = false;
  double spacing;
  void initialize(const RunInput& input, float cutoff, bool has_charge);
};

struct Charge_Para {
  float alpha;
  float two_alpha_over_sqrt_pi;
};

struct Charge_ZBL {
  bool enabled = false;
  float rc_inner = 1.0f;
  float rc_outer = 2.0f;
  int atomic_numbers[NUM_ELEMENTS];
};

struct NEP_Charge_Data {
  GPU_Vector<float> f12x;
  GPU_Vector<float> f12y;
  GPU_Vector<float> f12z;
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<int> NN_radial;
  GPU_Vector<int> NL_radial;
  GPU_Vector<int> NN_angular;
  GPU_Vector<int> NL_angular;
  GPU_Vector<float> D_real;
  GPU_Vector<float> charge;
  GPU_Vector<float> charge_derivative;
  GPU_Vector<float> C6;
  GPU_Vector<float> C6_derivative;
  GPU_Vector<float> D_C6;
  GPU_Vector<float> bec;

  template <class ParaMB>
  void resize(
    size_t num_atoms, const ParaMB& paramb, int dim, bool has_charge, bool has_vdw, bool need_bec)
  {
    if (has_charge) {
      D_real.resize(num_atoms);
      charge.resize(num_atoms);
      charge_derivative.resize(num_atoms * dim);
      if (need_bec) {
        bec.resize(num_atoms * 9);
      }
    }
    if (has_vdw) {
      C6.resize(num_atoms);
      C6_derivative.resize(num_atoms * dim);
      D_C6.resize(num_atoms);
    }

    f12x.resize(num_atoms * paramb.MN_angular);
    f12y.resize(num_atoms * paramb.MN_angular);
    f12z.resize(num_atoms * paramb.MN_angular);
    NN_radial.resize(num_atoms);
    NL_radial.resize(num_atoms * paramb.MN_radial);
    NN_angular.resize(num_atoms);
    NL_angular.resize(num_atoms * paramb.MN_angular);
    Fp.resize(num_atoms * dim);
    sum_fxyz.resize(
      num_atoms * (paramb.n_max_angular + 1) * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
  }
};

struct Charge_Neighbors {
  NEP_Small_Box_Data small;
  GPU_Vector<NEP_Neighbor_Error> error;
  std::vector<int> cpu_radial;
  std::vector<int> cpu_angular;
  int calls[2] = {};

  void initialize(int n, bool check);
  void report(
    const Force_Domain& domain,
    GPU_Vector<int>& radial,
    GPU_Vector<int>& angular,
    int radial_limit,
    int angular_limit,
    int& step);

  template <class ParaMB>
  void prepare(
    const ParaMB& paramb,
    const Force_Domain& domain,
    const Candidate_List& candidates,
    NEP_Charge_Data& data)
  {
    static int num_calls = 0;
    auto* check = domain.stream ? nullptr : error.data();
    find_nep_neighbors_large_box(paramb, domain, candidates, data, check);
    if (check)
      check_nep_neighbors(error);
    report(
      domain,
      data.NN_radial,
      data.NN_angular,
      paramb.MN_radial,
      paramb.MN_angular,
      domain.stream ? calls[0] : num_calls);
  }

  template <class ParaMB>
  void prepare(
    const ParaMB& paramb, const Force_Domain& domain, const NEP_Expanded_Box& ebox, int capacity)
  {
    static int num_calls = 0;
    const int n = domain.num_owned;
    auto limits = paramb;
    if (capacity > 0) {
      limits.MN_radial = capacity;
      limits.MN_angular = capacity;
    }
    small.resize(n, limits.MN_radial, limits.MN_angular);
    auto* check = domain.stream ? nullptr : error.data();
    find_nep_neighbors_small_box(limits, domain, ebox, small, check);
    if (check)
      check_nep_neighbors(error);
    report(
      domain,
      small.NN_radial,
      small.NN_angular,
      paramb.MN_radial,
      paramb.MN_angular,
      domain.stream ? calls[1] : num_calls);
  }
};

struct Charge_Workspace {
  NEP_Charge_Data data;
  Charge_Neighbors neighbors;
  Ewald ewald;
  NEP_Slab slab;
};

template <class Model>
inline void compute_single_charge(
  const Model& model,
  typename Model::Workspace& work,
  NeighborManager& neighbors,
  Box& box,
  const GPU_Vector<double>& position,
  const Force_Domain& domain,
  bool has_charge)
{
  const int n = domain.num_owned;
  if (has_charge) {
    if (!box.pbc_x || !box.pbc_y)
      PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
    if (!box.pbc_z)
      work.slab.prepare(domain);
  } else if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for vdW NEP models.");
  }
  NEP_Expanded_Box ebox;
  if (get_nep_expanded_box(n, model.cutoff(), box, ebox)) {
    neighbors.invalidate();
    model.compute_small_box(domain, ebox, work);
  } else {
    neighbors.update(n, box, position, domain.stream);
    model.compute_large_box(domain, candidate_list(neighbors, n), work);
  }
}
