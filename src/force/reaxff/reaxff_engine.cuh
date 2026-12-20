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

class MultiGPU;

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
    const std::vector<float>& init_charges);
  ~ReaxFFEngine() = default;

  void compute(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);

  static void compute_partitions(MultiGPU& devices, Box& box, ReaxFFEngine<real>** engines);

  GPU_Vector<float>& get_charge_reference() { return charge_float_; }

private:
  friend struct ReaxFFExchange;
  GPU_Vector<unsigned char> owner_buffer_;
  GPU_Vector<unsigned char> ghost_buffer_;
  GPU_Vector<int> partition_NL_;
  std::vector<int> history_ids_;
  double rc_ = 10.0;
  int num_atoms_ = 0;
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

  NeighborManager neighbor_manager_;

  GPU_Vector<int> bond_num_;
  GPU_Vector<BondDataT<real>> bond_list_;
  GPU_Vector<AtomBondStateT<real>> atom_state_;
  GPU_Vector<real> dE_dBOp_arr_;
  GPU_Vector<real> dE_dBOp_pi_arr_;
  GPU_Vector<real> dE_dBOp_pi2_arr_;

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
  GPU_Vector<double> qeq_scalars_;
  int qeq_hist_count_ = 0;

  void upload_parameters();
  void clear_properties();
  void initialize_buffers(int num_atoms);
  void sort_partition_neighbors(const int* id);
  static void migrate_history(MultiGPU& devices, ReaxFFEngine<real>** engines);
  static void compute_partition_bonds(MultiGPU& devices, Box& box, ReaxFFEngine<real>** engines);

  static void solve_qeq(
    MultiGPU* devices,
    ReaxFFEngine<real>** engines,
    Box& box,
    const GPU_Vector<int>* type = nullptr,
    const GPU_Vector<double>* position = nullptr);

  void compute_bond_orders(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& NN,
    const GPU_Vector<int>& NL,
    bool distributed = false);

  void correct_bond_orders(const GPU_Vector<int>& type, int centers);

  void compute_bonded_terms(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    int num_owned = -1,
    const int* id = nullptr);

  void compute_bond_order_forces(int num_owned = -1, const int* id = nullptr);
  void compute_bond_forces(int num_owned, const int* id);

  void compute_nonbonded_and_flush(
    int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& NN,
    const GPU_Vector<int>& NL,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);
};

} // namespace reaxff
