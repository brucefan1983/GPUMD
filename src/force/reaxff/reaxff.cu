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

#include "model/atom.cuh"
#include "reaxff.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/run_input.cuh"
#include <cstdio>

namespace reaxff
{

namespace
{

constexpr double REAXFF_CAND_SKIN = 1.0;

__global__ void gpu_check_cand_displacement(
  const int N,
  const Box box,
  const double threshold_sq,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const double* __restrict__ g_x0,
  const double* __restrict__ g_y0,
  const double* __restrict__ g_z0,
  int* g_flag)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N)
    return;
  double dx = g_x[n] - g_x0[n];
  double dy = g_y[n] - g_y0[n];
  double dz = g_z[n] - g_z0[n];
  apply_mic(box, dx, dy, dz);
  if (dx * dx + dy * dy + dz * dz > threshold_sq) {
    *g_flag = 1;
  }
}

__global__ void gpu_build_reaxff_candidates(
  const Box box,
  const int N,
  const int cand_cap,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* g_NN,
  int* g_NL,
  int* g_max_needed,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N)
    return;

  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  int cell_id, cell_id_x, cell_id_y, cell_id_z;
  find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

  int z_begin, z_end, y_begin, y_end, x_begin, x_end;
  get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
  get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
  get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

  int count = 0;
  for (int k = z_begin; k < z_end; ++k) {
    for (int j = y_begin; j < y_end; ++j) {
      for (int i = x_begin; i < x_end; ++i) {
        int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
        if (cell_id_x + i < 0)
          neighbor_cell += nx;
        else if (cell_id_x + i >= nx)
          neighbor_cell -= nx;
        if (cell_id_y + j < 0)
          neighbor_cell += ny * nx;
        else if (cell_id_y + j >= ny)
          neighbor_cell -= ny * nx;
        if (cell_id_z + k < 0)
          neighbor_cell += nz * ny * nx;
        else if (cell_id_z + k >= nz)
          neighbor_cell -= nz * ny * nx;

        const int num_atoms_cell = cell_counts[neighbor_cell];
        const int cell_offset = cell_count_sum[neighbor_cell];
        for (int m = 0; m < num_atoms_cell; ++m) {
          const int n2 = cell_contents[cell_offset + m];
          if (n2 == n1)
            continue;
          double x12 = x[n2] - x1;
          double y12 = y[n2] - y1;
          double z12 = z[n2] - z1;
          apply_mic(box, x12, y12, z12);
          const double d2 = x12 * x12 + y12 * y12 + z12 * z12;
          if (d2 < cutoff_square) {
            if (count < cand_cap) {
              g_NL[static_cast<size_t>(N) * count + n1] = n2;
            }
            ++count;
          }
        }
      }
    }
  }
  g_NN[n1] = (count <= cand_cap) ? count : cand_cap;
  if (count > cand_cap) {
    atomicMax(g_max_needed, count);
  }
}

} // namespace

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
        if (ff_typed_.hbp[(ta * nf + tb) * nf + tc].r0_hb > real(0.0)) {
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
}

template <typename real>
void ReaxFFEngine<real>::allocate_buffers(int num_atoms)
{
  num_atoms_ = num_atoms;
  const size_t N = static_cast<size_t>(num_atoms);
  const size_t max_b = static_cast<size_t>(ff_typed_.ctrl.max_bonds);
  const size_t max_hb = static_cast<size_t>(ff_typed_.ctrl.max_hbonds);
  const size_t max_nb = static_cast<size_t>(ff_typed_.ctrl.max_nbrs);

  bond_num_.resize(N, 0);
  bond_list_.resize(N * max_b);
  atom_state_.resize(N);
  dE_dBOp_arr_.resize(N * max_b, real(0.0));
  dE_dBOp_pi_arr_.resize(N * max_b, real(0.0));
  dE_dBOp_pi2_arr_.resize(N * max_b, real(0.0));
  dE_dBOp_r_arr_.resize(N * max_b * 3, real(0.0));
  dE_dBOp_pi_r_arr_.resize(N * max_b * 3, real(0.0));
  dE_dBOp_pi2_r_arr_.resize(N * max_b * 3, real(0.0));
  overflow_flags_.resize(3, 0);

  hbond_num_.resize(N, 0);
  hbond_list_.resize(N * max_hb, 0);

  pe_tmp_.resize(N, real(0.0));
  f_tmp_.resize(N * 3, real(0.0));
  v_tmp_.resize(N * 9, real(0.0));

  charge_.resize(N, real(0.0));
  charge_float_.resize(N, 0.0f);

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

  const double rc_skin = rc_ + REAXFF_CAND_SKIN;
  const double ratio = (rc_ > 0.0) ? (rc_skin / rc_) : 1.0;
  cand_cap_ = std::max(1, static_cast<int>(ff_typed_.ctrl.max_nbrs * ratio * ratio * ratio));
  cand_NN_.resize(N, 0);
  cand_NL_.resize(static_cast<size_t>(N) * cand_cap_, 0);
  cand_x0_.resize(N, 0.0);
  cand_y0_.resize(N, 0.0);
  cand_z0_.resize(N, 0.0);
  cand_cell_contents_.resize(N, 0);
  cand_flag_.resize(1, 0);
  cand_initialized_ = false;
}

template <typename real>
void ReaxFFEngine<real>::update_candidate_neighbors(Box& box, const GPU_Vector<double>& position)
{
  const int N = num_atoms_;
  const int block_size = 256;
  const int grid_size = (N + block_size - 1) / block_size;
  const double* x = position.data();
  const double* y = position.data() + N;
  const double* z = position.data() + 2 * N;

  if (cand_initialized_) {
    bool box_changed =
      (box.pbc_x != cand_pbc_[0]) || (box.pbc_y != cand_pbc_[1]) || (box.pbc_z != cand_pbc_[2]);
    for (int i = 0; i < 9 && !box_changed; ++i) {
      if (box.cpu_h[i] != cand_h_[i])
        box_changed = true;
    }
    if (!box_changed) {
      CHECK(gpuMemset(cand_flag_.data(), 0, sizeof(int)));
      const double thr_sq = 0.25 * REAXFF_CAND_SKIN * REAXFF_CAND_SKIN;
      gpu_check_cand_displacement<<<grid_size, block_size>>>(
        N,
        box,
        thr_sq,
        x,
        y,
        z,
        cand_x0_.data(),
        cand_y0_.data(),
        cand_z0_.data(),
        cand_flag_.data());
      GPU_CHECK_KERNEL
      int need_rebuild = 0;
      cand_flag_.copy_to_host(&need_rebuild, 1);
      if (!need_rebuild)
        return;
    }
  }

  const double rc_skin = rc_ + REAXFF_CAND_SKIN;
  const double rc_cell = 0.5 * rc_skin;
  const double rc_inv = 2.0 / rc_skin;
  const double cutoff_sq = rc_skin * rc_skin;

  int num_bins[3];
  box.get_num_bins(rc_cell, num_bins);
  find_cell_list(
    rc_cell,
    num_bins,
    box,
    position,
    cand_scan_,
    cand_cell_count_,
    cand_cell_count_sum_,
    cand_cell_contents_);

  while (true) {
    CHECK(gpuMemset(cand_flag_.data(), 0, sizeof(int)));
    gpu_build_reaxff_candidates<<<grid_size, block_size>>>(
      box,
      N,
      cand_cap_,
      cand_cell_count_.data(),
      cand_cell_count_sum_.data(),
      cand_cell_contents_.data(),
      cand_NN_.data(),
      cand_NL_.data(),
      cand_flag_.data(),
      x,
      y,
      z,
      num_bins[0],
      num_bins[1],
      num_bins[2],
      rc_inv,
      cutoff_sq);
    GPU_CHECK_KERNEL

    int max_needed = 0;
    cand_flag_.copy_to_host(&max_needed, 1);
    if (max_needed > cand_cap_) {
      cand_cap_ = std::max(cand_cap_ * 2, max_needed);
      cand_NL_.resize(static_cast<size_t>(N) * cand_cap_, 0);
      continue;
    }
    break;
  }

  CHECK(gpuMemcpy(cand_x0_.data(), x, sizeof(double) * N, gpuMemcpyDeviceToDevice));
  CHECK(gpuMemcpy(cand_y0_.data(), y, sizeof(double) * N, gpuMemcpyDeviceToDevice));
  CHECK(gpuMemcpy(cand_z0_.data(), z, sizeof(double) * N, gpuMemcpyDeviceToDevice));
  for (int i = 0; i < 9; ++i)
    cand_h_[i] = box.cpu_h[i];
  cand_pbc_[0] = box.pbc_x;
  cand_pbc_[1] = box.pbc_y;
  cand_pbc_[2] = box.pbc_z;
  cand_initialized_ = true;
}

template <typename real>
void ReaxFFEngine<real>::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  const int N = static_cast<int>(type.size());
  if (N != num_atoms_) {
    allocate_buffers(N);
    qeq_hist_count_ = 0;
  }

  const double volume = box.get_volume();
  const double tx = volume / box.get_area(0);
  const double ty = volume / box.get_area(1);
  const double tz = volume / box.get_area(2);
  const double min_thickness = 2.0 * (rc_ + REAXFF_CAND_SKIN);
  if (
    (box.pbc_x && tx < min_thickness) || (box.pbc_y && ty < min_thickness) ||
    (box.pbc_z && tz < min_thickness)) {
    char msg[256];
    std::snprintf(
      msg,
      sizeof(msg),
      "ReaxFF requires periodic box thickness >= %.2f A (2*(rc+skin)); got (%.2f, %.2f, %.2f) A. "
      "Please replicate the simulation cell.",
      min_thickness,
      tx,
      ty,
      tz);
    PRINT_INPUT_ERROR(msg);
  }

  update_candidate_neighbors(box, position);
  const GPU_Vector<int>& NN = cand_NN_;
  const GPU_Vector<int>& NL = cand_NL_;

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
      PRINT_INPUT_ERROR("ReaxFF does not currently support add_efield.\n");
    }
  }
  const bool need_peratom_virial = check_need_peratom_virial(run_input);

  printf(
    "Use %d-element ReaxFF potential (%s precision):\n",
    num_types,
    ff_host.use_double ? "double/FP64" : "single/FP32");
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

ReaxFF::~ReaxFF(void) {}

void ReaxFF::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  if (engine_fp64_) {
    engine_fp64_->compute(box, type, position, potential, force, virial);
  } else {
    engine_fp32_->compute(box, type, position, potential, force, virial);
  }
}

GPU_Vector<float>& ReaxFF::get_charge_reference()
{
  if (engine_fp64_) {
    return engine_fp64_->get_charge_reference();
  }
  return engine_fp32_->get_charge_reference();
}
