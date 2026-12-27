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
#include "force/nep/nep_model.cuh"
#include "force/potential.cuh"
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

struct Charge_Weights {
  GPU_Vector<float> parameters;
  GPU_Vector<double> energy_reference;

  void upload(const NEP_Model_File& model)
  {
    const int count = model.layout.number_of_variables;
    parameters.resize(count + model.layout.dim);
    parameters.copy_from_host(model.parameters.data(), model.parameters.size());
    parameters.copy_from_host(model.q_scaler.data(), model.q_scaler.size(), count);
    energy_reference.assign(model.energy_reference);
  }
};

struct Charge_ZBL {
  bool enabled = false;
  bool use_typewise_cutoff = false;
  float typewise_cutoff_factor = 0.0f;
  float rc_inner = 1.0f;
  float rc_outer = 2.0f;
  int atomic_numbers[NUM_ELEMENTS];

  void initialize(const NEP_Model_File& model, bool verbose)
  {
    enabled = model.enable_zbl;
    use_typewise_cutoff = model.use_typewise_cutoff_zbl;
    typewise_cutoff_factor = model.typewise_cutoff_zbl_factor;
    rc_inner = model.zbl_rc_inner;
    rc_outer = model.zbl_rc_outer;
    if (!enabled || !verbose)
      return;
    if (use_typewise_cutoff) {
      printf(
        "    has the universal ZBL with typewise cutoff with a factor of %g.\n",
        typewise_cutoff_factor);
    } else {
      printf(
        "    has the universal ZBL with inner cutoff %g A and outer cutoff %g A.\n",
        rc_inner,
        rc_outer);
    }
  }
};

struct NEP_Charge_Data : NEP_Force_Data {
  GPU_Vector<float> D_real;
  GPU_Vector<float> charge;
  GPU_Vector<float> charge_derivative;
  GPU_Vector<float> C6;
  GPU_Vector<float> C6_derivative;
  GPU_Vector<float> D_C6;
  GPU_Vector<float> bec;

  template <class ParaMB>
  void reserve(
    size_t num_atoms,
    const ParaMB& paramb,
    int dim,
    bool has_charge,
    bool has_vdw,
    bool need_bec,
    bool large_box = true)
  {
    if (large_box) {
      reserve_neighbors(num_atoms, paramb.MN_radial, paramb.MN_angular);
      if (num_atoms <= (has_charge ? charge.size() : C6.size()))
        return;
      num_atoms = NN_radial.size();
    }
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

    reserve_descriptors(num_atoms, dim, paramb.n_max_angular, paramb.L_max);
  }
};

struct Charge_Neighbors {
  NEP_Small_Box_Data small;
  GPU_Vector<NEP_Neighbor_Error> stream_error;
  NEP_Neighbor_Report report;
  int calls[2] = {};

  template <class ParaMB>
  void check(const ParaMB& paramb, const Force_Domain& domain, NEP_Charge_Data& data)
  {
    static int num_calls = 0;
    check_nep_stream(domain, stream_error);
    report.write(
      domain,
      data.NN_radial,
      data.NN_angular,
      paramb.MN_radial,
      paramb.MN_angular,
      domain.stream ? calls[0] : num_calls);
  }

  template <class ParaMB>
  void prepare(const ParaMB& paramb, const Force_Domain& domain, const NEP_Expanded_Box& ebox)
  {
    static int num_calls = 0;
    const int n = domain.num_owned;
    small.resize(n, paramb.MN_radial, paramb.MN_angular);
    find_nep_neighbors_small_box(
      paramb, domain, ebox, small, nep_neighbor_error_buffer(domain, stream_error));
    check_nep_stream(domain, stream_error);
    report.write(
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

  void finish_charge(const Force_Domain& domain);
};

inline void check_charge_boundaries(const Box& box, bool has_charge)
{
  if (has_charge) {
    if (!box.pbc_x || !box.pbc_y)
      PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
  } else if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for vdW NEP models.");
  }
}

template <class Model>
inline void compute_single_charge(
  const Model& model,
  typename Model::Workspace& work,
  NeighborManager& neighbors,
  const Force_Input& input)
{
  const auto domain = input.domain();
  const int n = domain.num_owned;
  auto& box = input.box;
  check_charge_boundaries(box, model.has_charge());
  if (!box.pbc_z)
    work.slab.prepare(domain);
  NEP_Expanded_Box ebox;
  if (get_nep_expanded_box(n, model.cutoff(), box, ebox)) {
    neighbors.invalidate();
    model.compute_small_box(domain, ebox, work);
  } else {
    model.compute_large_box(domain, input.neighbors(neighbors), work);
  }
}
