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
ReaxFF interface for GPUMD

Major contributors:
  Benrui Tang: Initial implementation.
------------------------------------------------------------------------------*/

#include "model/atom.cuh"
#include "reaxff.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/run_input.cuh"
#include <cstdio>

namespace reaxff
{

template <typename real>
ReaxFFEngine<real>::ReaxFFEngine(
  const ForceFieldHost& ff_host,
  int num_atoms,
  double rc,
  bool need_peratom_virial,
  const std::vector<float>& init_charges)
  : rc_(rc),
    need_peratom_virial_(need_peratom_virial),
    ff_typed_(convert_force_field<real>(ff_host))
{
  upload_parameters();
  allocate_buffers(num_atoms);
  neighbor_manager_.initialize(rc_, num_atoms, ff_typed_.ctrl.max_nbrs);

  if (static_cast<int>(init_charges.size()) == num_atoms) {
    std::vector<real> q_real(num_atoms);
    for (int i = 0; i < num_atoms; ++i) {
      q_real[i] = static_cast<real>(init_charges[i]);
    }
    charge_.copy_from_host(q_real.data());
    charge_float_.copy_from_host(init_charges.data());
  }
}

template <typename real>
void ReaxFFEngine<real>::upload_parameters()
{
  d_sbp_.resize(ff_typed_.sbp.size());
  d_sbp_.copy_from_host(ff_typed_.sbp.data());

  d_tbp_.resize(ff_typed_.tbp.size());
  d_tbp_.copy_from_host(ff_typed_.tbp.data());

  d_thbp_.resize(ff_typed_.thbp.size());
  d_thbp_.copy_from_host(ff_typed_.thbp.data());

  d_fbp_.resize(ff_typed_.fbp.size());
  d_fbp_.copy_from_host(ff_typed_.fbp.data());

  d_hbp_.resize(ff_typed_.hbp.size());
  d_hbp_.copy_from_host(ff_typed_.hbp.data());

  if (!ff_typed_.lr_table.empty()) {
    d_lr_table_.resize(ff_typed_.lr_table.size());
    d_lr_table_.copy_from_host(ff_typed_.lr_table.data());
    d_params_.lr_table = d_lr_table_.data();
  } else {
    d_params_.lr_table = nullptr;
  }

  d_params_.num_ff_types = ff_typed_.num_ff_types;
  d_params_.num_gpumd_types = ff_typed_.num_gpumd_types;
  for (int i = 0; i < MAX_GPUMD_TYPES; ++i) {
    d_params_.type_map[i] = ff_typed_.type_map[i];
  }
  for (int i = 0; i < MAX_GLOBAL_PARAMS; ++i) {
    d_params_.gp[i] = ff_typed_.gp[i];
  }
  d_params_.ctrl = ff_typed_.ctrl;

  d_params_.sbp = d_sbp_.data();
  d_params_.tbp = d_tbp_.data();
  d_params_.thbp = d_thbp_.data();
  d_params_.fbp = d_fbp_.data();
  d_params_.hbp = d_hbp_.data();

  has_torsions_ = false;
  has_hbonds_ = false;
  const int ng = ff_typed_.num_gpumd_types;
  const int nf = ff_typed_.num_ff_types;
  for (int a = 0; a < ng; ++a) {
    const int ta = ff_typed_.type_map[a];
    for (int b = 0; b < ng; ++b) {
      const int tb = ff_typed_.type_map[b];
      for (int c = 0; c < ng; ++c) {
        const int tc = ff_typed_.type_map[c];
        if (
          ff_typed_.ctrl.hbond_cut > real(0.0) &&
          ff_typed_.hbp[(ta * nf + tb) * nf + tc].r0_hb > real(0.0)) {
          has_hbonds_ = true;
        }
        for (int d = 0; d < ng; ++d) {
          const int td = ff_typed_.type_map[d];
          if (ff_typed_.fbp[((ta * nf + tb) * nf + tc) * nf + td].cnt > 0) {
            has_torsions_ = true;
          }
        }
      }
    }
  }

  // Release host parameter tables after GPU upload (ctrl metadata stays in ff_typed_.ctrl)
  ff_typed_.sbp.clear();
  ff_typed_.sbp.shrink_to_fit();
  ff_typed_.tbp.clear();
  ff_typed_.tbp.shrink_to_fit();
  ff_typed_.thbp.clear();
  ff_typed_.thbp.shrink_to_fit();
  ff_typed_.fbp.clear();
  ff_typed_.fbp.shrink_to_fit();
  ff_typed_.hbp.clear();
  ff_typed_.hbp.shrink_to_fit();
  ff_typed_.lr_table.clear();
  ff_typed_.lr_table.shrink_to_fit();
}

template <typename real>
void ReaxFFEngine<real>::allocate_buffers(int num_atoms)
{
  num_atoms_ = num_atoms;
  const size_t N = static_cast<size_t>(num_atoms);
  const size_t max_b = static_cast<size_t>(d_params_.ctrl.max_bonds);
  const size_t max_hb = static_cast<size_t>(d_params_.ctrl.max_hbonds);
  const size_t max_nb = static_cast<size_t>(d_params_.ctrl.max_nbrs);

  bond_num_.resize(N, 0);
  bond_list_.resize(N * max_b);
  atom_state_.resize(N);
  dE_dBOp_arr_.resize(N * max_b, real(0.0));
  dE_dBOp_pi_arr_.resize(N * max_b, real(0.0));
  dE_dBOp_pi2_arr_.resize(N * max_b, real(0.0));
  if (need_peratom_virial_) {
    dE_dBOp_r_arr_.resize(N * max_b * 3, real(0.0));
    dE_dBOp_pi_r_arr_.resize(N * max_b * 3, real(0.0));
    dE_dBOp_pi2_r_arr_.resize(N * max_b * 3, real(0.0));
  }

  if (has_hbonds_) {
    hbond_num_.resize(N, 0);
    hbond_list_.resize(N * max_hb, 0);
  }

  pe_tmp_.resize(N, real(0.0));
  f_tmp_.resize(N * 3, real(0.0));
  v_tmp_.resize(N * 9, real(0.0));

  charge_.resize(N, real(0.0));
  charge_float_.resize(N, 0.0f);

  if (d_params_.ctrl.qeq_flag != 0) {
    qeq_H_nn_.resize(N, 0);
    qeq_H_nbr_.resize(N * max_nb, 0);
    qeq_H_val_.resize(N * max_nb, real(0.0));
    qeq_H_diag_.resize(N, real(1.0));
    qeq_H_diag_inv_.resize(N, real(1.0));
    qeq_s_.resize(N, real(0.0));
    qeq_t_.resize(N, real(0.0));
    qeq_s_hist_.resize(N * QEQ_HIST_LEN, real(0.0));
    qeq_t_hist_.resize(N * QEQ_HIST_LEN, real(0.0));
    qeq_r_s_.resize(N, real(0.0));
    qeq_r_t_.resize(N, real(0.0));
    qeq_d_s_.resize(N, real(0.0));
    qeq_d_t_.resize(N, real(0.0));
    qeq_q_s_.resize(N, real(0.0));
    qeq_q_t_.resize(N, real(0.0));
    qeq_z_s_.resize(N, real(0.0));
    qeq_z_t_.resize(N, real(0.0));
    if (need_peratom_virial_) {
      qeq_adj_b_.resize(N * 3, real(0.0));
      qeq_adj_lam_.resize(N * 3, real(0.0));
    }
    qeq_scalars_.resize(24, 0.0);
  }
}

template <typename real>
void ReaxFFEngine<real>::compute(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  if (N != num_atoms_) {
    allocate_buffers(N);
    neighbor_manager_.initialize(rc_, N, ff_typed_.ctrl.max_nbrs);
    qeq_hist_count_ = 0;
  }

  const double volume = box.get_volume();
  const double tx = volume / box.get_area(0);
  const double ty = volume / box.get_area(1);
  const double tz = volume / box.get_area(2);
  const double min_thickness = 2.0 * (rc_ + 1.0);
  if (
    (box.pbc_x && tx < min_thickness) || (box.pbc_y && ty < min_thickness) ||
    (box.pbc_z && tz < min_thickness)) {
    char msg[256];
    std::snprintf(
      msg,
      sizeof(msg),
      "ReaxFF requires a box thickness >= %.2f A in each periodic direction. "
      "Actual thicknesses (x, y, z): (%.2f, %.2f, %.2f) A.",
      min_thickness,
      tx,
      ty,
      tz);
    PRINT_INPUT_ERROR(msg);
  }

  neighbor_manager_.update(N, box, position);
  const GPU_Vector<int>& NN = neighbor_manager_.get_candidate_NN();
  const GPU_Vector<int>& NL = neighbor_manager_.get_candidate_NL();

  CHECK(gpuMemset(pe_tmp_.data(), 0, sizeof(real) * N));
  CHECK(gpuMemset(f_tmp_.data(), 0, sizeof(real) * 3 * N));
  CHECK(gpuMemset(v_tmp_.data(), 0, sizeof(real) * 9 * N));

  if (d_params_.ctrl.qeq_flag) {
    solve_qeq(box, type, position, NN, NL);
    if (need_peratom_virial_) {
      solve_qeq_virial_adjoint(box, type, position);
    }
  }

  compute_bond_orders(box, type, position, NN, NL);
  compute_bonded_terms(box, type, position);
  compute_bond_order_forces();
  compute_nonbonded_and_flush(box, type, position, NN, NL, potential, force, virial);
}

template class ReaxFFEngine<float>;
template class ReaxFFEngine<double>;

} // namespace reaxff

namespace
{

std::string get_parent_dir(const std::string& path)
{
  const auto pos = path.find_last_of("/\\");
  if (pos == std::string::npos) {
    return "";
  }
  return path.substr(0, pos);
}

bool check_need_peratom_virial(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (tokens.empty()) {
      continue;
    }
    if (
      tokens[0] == "compute_hac" || tokens[0] == "compute_hnemd" ||
      tokens[0] == "compute_hnemdec" || tokens[0] == "compute_shc" || tokens[0] == "compute_gkma" ||
      tokens[0] == "compute_hnema" || tokens[0] == "dump_shock_nemd") {
      return true;
    }
    if (tokens[0] == "compute") {
      for (const auto& token : tokens) {
        if (token == "virial" || token == "jp") {
          return true;
        }
      }
    }
    if (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf") {
      for (const auto& token : tokens) {
        if (token == "virial") {
          return true;
        }
      }
    }
  }
  return false;
}

} // namespace

ReaxFF::ReaxFF(
  FILE* fid,
  int num_types,
  const Atom& atom,
  const std::string& potential_file,
  const RunInput& run_input)
{
  reaxff::ForceFieldHost ff_host;
  std::string err;
  if (!reaxff::parse_wrapper_and_ffield(
        fid, num_types, get_parent_dir(potential_file), ff_host, err)) {
    PRINT_INPUT_ERROR(err.c_str());
  }

  for (const auto& line : run_input.lines()) {
    if (!line.tokens.empty() && line.tokens[0] == "add_efield") {
      PRINT_INPUT_ERROR("ReaxFF not support add_efield keyword.\n");
    }
  }
  const bool need_peratom_virial = check_need_peratom_virial(run_input);

  printf(
    "Use %d-element ReaxFF potential (%s precision):\n",
    num_types,
    ff_host.use_double ? "double" : "single");
  printf("  ffield file     = %s\n", ff_host.ffield_path.c_str());
  printf("  elements        =");
  for (int n = 0; n < num_types; ++n) {
    printf(" %s(ff:%d)", ff_host.gpumd_symbols[n].c_str(), ff_host.type_map[n] + 1);
  }
  printf("\n");
  printf(
    "  nonb_cut        = %.4f A (taper low = %.4f A), bond_cut = %.4f A, hbond_cut = %.4f A\n",
    ff_host.ctrl.nonb_cut,
    ff_host.ctrl.nonb_low,
    ff_host.ctrl.bond_cut,
    ff_host.ctrl.hbond_cut);
  printf(
    "  vdw_type        = %d, lgvdw = %d, bo_cut = %.6f, tabulate = %d\n",
    ff_host.ctrl.vdw_type,
    ff_host.ctrl.lgflag,
    ff_host.ctrl.bo_cut,
    ff_host.ctrl.tab_size);
  printf(
    "  QEq             = %s (tol = %.1e, maxiter = %d, check_freq = %d, per-atom virial = %s)\n",
    ff_host.ctrl.qeq_flag ? "enabled" : "fixed charges from model.xyz",
    ff_host.ctrl.qeq_tol,
    ff_host.ctrl.qeq_maxiter,
    ff_host.ctrl.qeq_check_freq,
    need_peratom_virial ? "exact adjoint" : "total/fast");

  rc = ff_host.ctrl.nonb_cut;
  if (ff_host.ctrl.hbond_cut > rc) {
    rc = ff_host.ctrl.hbond_cut;
  }
  if (ff_host.ctrl.bond_cut > rc) {
    rc = ff_host.ctrl.bond_cut;
  }

  if (ff_host.use_double) {
    engine_fp64_.reset(new reaxff::ReaxFFEngine<double>(
      ff_host, atom.number_of_atoms, rc, need_peratom_virial, atom.cpu_charge));
  } else {
    engine_fp32_.reset(new reaxff::ReaxFFEngine<float>(
      ff_host, atom.number_of_atoms, rc, need_peratom_virial, atom.cpu_charge));
  }
}

ReaxFF::~ReaxFF() = default;

void ReaxFF::compute(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  const std::vector<Group>&,
  const float)
{
  if (engine_fp64_) {
    engine_fp64_->compute(N, box, type, position, potential, force, virial);
  } else {
    engine_fp32_->compute(N, box, type, position, potential, force, virial);
  }
}

GPU_Vector<float>& ReaxFF::get_charge_reference()
{
  if (engine_fp64_) {
    return engine_fp64_->get_charge_reference();
  }
  return engine_fp32_->get_charge_reference();
}
