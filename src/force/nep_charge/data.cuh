#pragma once

#include "utilities/gpu_vector.cuh"
#include <vector>

struct NEP_Charge_Data {
  GPU_Vector<float> f12x;
  GPU_Vector<float> f12y;
  GPU_Vector<float> f12z;
  GPU_Vector<float> Fp;
  GPU_Vector<float> sum_fxyz;
  GPU_Vector<double> energy_reference;
  GPU_Vector<int> NN_radial;
  GPU_Vector<int> NL_radial;
  GPU_Vector<int> NN_angular;
  GPU_Vector<int> NL_angular;
  GPU_Vector<float> parameters;
  std::vector<int> cpu_NN_radial;
  std::vector<int> cpu_NN_angular;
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
