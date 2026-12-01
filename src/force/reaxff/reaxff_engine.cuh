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
  GPUMD ReaxFF contributors: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once

#include "force/neighbor.cuh"
#include "model/box.cuh"
#include "reaxff_ffield.cuh"
#include "reaxff_gpu_utils.cuh"
#include "reaxff_types.cuh"
#include "utilities/gpu_vector.cuh"

namespace reaxff
{

template <typename real>
class ReaxFFEngine
{
public:
  ReaxFFEngine(
    const ForceFieldHost& ff_host,
    int num_atoms,
    double rc,
    bool need_peratom_virial,
    const std::vector<float>& init_charges);
  ~ReaxFFEngine() = default;

  void compute(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);

  GPU_Vector<float>& get_charge_reference() { return charge_float_; }

private:
  double rc_ = 10.0;
  int num_atoms_ = 0;
  bool need_peratom_virial_ = false;
  bool has_torsions_ = true;
  bool has_hbonds_ = true;

  ForceFieldTyped<real> ff_typed_;
  DeviceParamsT<real> d_params_{};

  GPU_Vector<SingleBodyParamsT<real>> d_sbp_;
  GPU_Vector<TwoBodyParamsT<real>> d_tbp_;
  GPU_Vector<ThreeBodyHeaderT<real>> d_thbp_;
  GPU_Vector<FourBodyHeaderT<real>> d_fbp_;
  GPU_Vector<HBondParamsT<real>> d_hbp_;
  GPU_Vector<LRTableEntryT<real>> d_lr_table_;

  GPU_Vector<int> cand_NN_;
  GPU_Vector<int> cand_NL_;
  GPU_Vector<double> cand_x0_;
  GPU_Vector<double> cand_y0_;
  GPU_Vector<double> cand_z0_;
  GPU_Exclusive_Scan cand_scan_;
  GPU_Vector<int> cand_cell_count_;
  GPU_Vector<int> cand_cell_count_sum_;
  GPU_Vector<int> cand_cell_contents_;
  GPU_Vector<int> cand_flag_;
  int cand_cap_ = 0;
  bool cand_initialized_ = false;

  GPU_Vector<int> bond_num_;
  GPU_Vector<BondDataT<real>> bond_list_;
  GPU_Vector<AtomBondStateT<real>> atom_state_;
  GPU_Vector<real> dE_dBOp_arr_;
  GPU_Vector<real> dE_dBOp_pi_arr_;
  GPU_Vector<real> dE_dBOp_pi2_arr_;
  GPU_Vector<real> dE_dBOp_r_arr_;
  GPU_Vector<real> dE_dBOp_pi_r_arr_;
  GPU_Vector<real> dE_dBOp_pi2_r_arr_;
  GPU_Vector<int> overflow_flags_; // [0]=QEq nbrs, [1]=bonds, [2]=hbonds

  GPU_Vector<int> hbond_num_;
  GPU_Vector<int> hbond_list_;

  GPU_Vector<real> pe_tmp_;
  GPU_Vector<real> f_tmp_;
  GPU_Vector<real> v_tmp_;

  GPU_Vector<real> charge_;
  GPU_Vector<float> charge_float_;
  GPU_Vector<int> qeq_H_nn_;
  GPU_Vector<int> qeq_H_nbr_;
  GPU_Vector<real> qeq_H_val_;
  GPU_Vector<real> qeq_H_diag_;
  GPU_Vector<real> qeq_H_diag_inv_;
  GPU_Vector<real> qeq_s_;
  GPU_Vector<real> qeq_t_;
  GPU_Vector<real> qeq_s_hist_;
  GPU_Vector<real> qeq_t_hist_;
  GPU_Vector<real> qeq_r_s_;
  GPU_Vector<real> qeq_r_t_;
  GPU_Vector<real> qeq_d_s_;
  GPU_Vector<real> qeq_d_t_;
  GPU_Vector<real> qeq_q_s_;
  GPU_Vector<real> qeq_q_t_;
  GPU_Vector<real> qeq_z_s_;
  GPU_Vector<real> qeq_z_t_;
  GPU_Vector<real> qeq_adj_b_;   // 3 * N (only populated when need_peratom_virial_)
  GPU_Vector<real> qeq_adj_lam_; // 3 * N (only populated when need_peratom_virial_)
  GPU_Vector<double> qeq_scalars_;
  int qeq_hist_count_ = 0;

  void upload_parameters();
  void allocate_buffers(int num_atoms);
  void update_candidate_neighbors(Box& box, const GPU_Vector<double>& position);

  void solve_qeq(
    Box& box,
    bool is_small_box,
    const ExpandedBox& ebox,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& NN,
    const GPU_Vector<int>& NL);

  void solve_qeq_virial_adjoint(
    Box& box,
    bool is_small_box,
    const ExpandedBox& ebox,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position);

  void compute_bond_orders(
    Box& box,
    bool is_small_box,
    const ExpandedBox& ebox,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& NN,
    const GPU_Vector<int>& NL);

  void compute_bonded_terms(
    Box& box,
    bool is_small_box,
    const ExpandedBox& ebox,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position);

  void compute_bond_order_forces();

  void compute_nonbonded_and_flush(
    Box& box,
    bool is_small_box,
    const ExpandedBox& ebox,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& NN,
    const GPU_Vector<int>& NL,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);
};

} // namespace reaxff
