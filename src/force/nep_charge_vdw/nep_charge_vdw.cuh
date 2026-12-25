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
#include "force/long_range/ewald.cuh"
#include "force/long_range/nep_slab.cuh"
#include "force/long_range/pppm_vdw.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "force/nep_charge/data.cuh"
#include "force/potential.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"

class RunInput;

class NEP_Charge_VDW_Model
{
public:
  struct ParaMB {
    bool use_typewise_cutoff_zbl = false;
    bool has_charge = false;
    int smooth_cutoff = 1;
    float typewise_cutoff_zbl_factor = 0.0f;
    float rc_radial = 0.0f; // maximum radial cutoff
    float rc_radial_type[NUM_ELEMENTS];
    float rc_angular_type[NUM_ELEMENTS];
    int MN_radial = 200;
    int MN_angular = 100;
    int n_max_radial = 0;  // n_radial = 0, 1, 2, ..., n_max_radial
    int n_max_angular = 0; // n_angular = 0, 1, 2, ..., n_max_angular
    int L_max = 0;         // l = 0, 1, 2, ..., L_max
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
  };

  struct ANN {
    int dim = 0;                   // dimension of the descriptor
    int num_neurons1 = 0;          // number of neurons in the 1st hidden layer
    int num_para = 0;              // number of parameters
    int num_para_ann = 0;          // number of parameters for the ANN part
    const float* w0[NUM_ELEMENTS]; // weight from the input layer to the hidden layer
    const float* b0[NUM_ELEMENTS]; // bias for the hidden layer
    const float* w1[NUM_ELEMENTS]; // weight from the hidden layer to the output layer
    const float* sqrt_epsilon_inf; // sqrt(epsilon_inf) related to BEC
    const float* b1;               // bias for the output layer
    const float* c;
    const float* q_scaler;
    const double* energy_reference = nullptr;
    float c6_ref_sqrt[NUM_ELEMENTS]; // reference amplitudes for the vdW ANN output
  };

  struct Workspace : Charge_Workspace {
    PPPM_VDW pppm;
    Ewald dispersion{Ewald::Channel::Dispersion};
  };

  NEP_Charge_VDW_Model(const char* filename, const RunInput& input);
  void initialize(Workspace& work, int n, const RunInput& input) const;
  bool has_charge() const { return paramb_.has_charge; }
  float cutoff() const { return paramb_.rc_radial; }
  int max_neighbors() const { return paramb_.MN_radial; }
  void compute_large_box(
    const Force_Domain& domain, const Candidate_List& candidates, Workspace& work) const;
  void compute_small_box(
    const Force_Domain& domain, const NEP_Expanded_Box& ebox, Workspace& work) const;
  const Charge_Options& options() const { return options_; }
  float alpha() const { return charge_para_.alpha; }
  float slab_cutoff() const { return full_rc_radial_; }
  bool has_dispersion() const { return true; }
  const Charge_Weights& weights() const { return weights_; }
  ANN make_ann(const Charge_Weights& weights) const;
  void find_neighbors(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    NEP_Charge_Data& data,
    NEP_Neighbor_Error* error) const;
  void compute_descriptors(const Force_Domain& domain, const ANN& ann, NEP_Charge_Data& data) const;
  void
  compute_bec(const Force_Domain& domain, const ANN& ann, NEP_Charge_Data& data, float* bec) const;
  void compute_charge_terms(const Force_Domain& domain, NEP_Charge_Data& data) const;
  void compute_forces(const Force_Domain& domain, const ANN& ann, NEP_Charge_Data& data) const;

private:
  Charge_Options options_;
  Charge_Weights weights_;
  ParaMB paramb_{};
  ANN annmb_{};
  Charge_ZBL zbl_{};
  Charge_Para charge_para_{};
  float full_rc_radial_;
  void find_force_kspace(const Force_Domain& domain, Workspace& work) const;
};

class NEP_Charge_VDW : public Potential
{
public:
  NEP_Charge_VDW(const char* file_potential, const int num_atoms, const RunInput& run_input);
  NEP_Charge_VDW(const NEP_Charge_VDW_Model& model, int n, const RunInput& input);
  void reset_state() override { neighbor_manager_.invalidate(); }
  virtual ~NEP_Charge_VDW(void);
  void compute(const Force_Input& input) override;

  GPU_Vector<float>& get_charge_reference() override;

  GPU_Vector<float>& get_bec_reference() override;

private:
  void initialize(int n, const RunInput& input);
  std::unique_ptr<const NEP_Charge_VDW_Model> owned_model_;
  const NEP_Charge_VDW_Model& model_;
  NEP_Charge_VDW_Model::Workspace workspace_;
  NeighborManager neighbor_manager_;
};
