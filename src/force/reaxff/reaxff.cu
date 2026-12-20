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
#include "reaxff_exchange.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/run_input.cuh"
#include <cstdio>

namespace reaxff
{

template <typename real>
ReaxFFEngine<real>::ReaxFFEngine(
  const ForceFieldHost& ff_host, int num_atoms, double rc, const std::vector<float>& init_charges)
  : rc_(rc), ff_typed_(convert_force_field<real>(ff_host))
{
  upload_parameters();
  if (!num_atoms)
    return;
  initialize_buffers(num_atoms);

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
void ReaxFFEngine<real>::initialize_buffers(int num_atoms)
{
  neighbor_manager_.initialize(rc_, num_atoms, ff_typed_.ctrl.max_nbrs);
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
    if (history_ids_.empty()) {
      qeq_s_hist_.resize(N * QEQ_HIST_LEN, real(0.0));
      qeq_t_hist_.resize(N * QEQ_HIST_LEN, real(0.0));
    }
    qeq_r_s_.resize(N, real(0.0));
    qeq_r_t_.resize(N, real(0.0));
    qeq_d_s_.resize(N, real(0.0));
    qeq_d_t_.resize(N, real(0.0));
    qeq_q_s_.resize(N, real(0.0));
    qeq_q_t_.resize(N, real(0.0));
    qeq_z_s_.resize(N, real(0.0));
    qeq_z_t_.resize(N, real(0.0));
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
    initialize_buffers(N);
    qeq_hist_count_ = 0;
  }

  const double volume = box.get_volume();
  const double tx = volume / box.get_area(0);
  const double ty = volume / box.get_area(1);
  const double tz = volume / box.get_area(2);
  const double min_thickness = 2.0 * (rc_ + NEIGHBOR_SKIN);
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

  clear_properties();

  if (d_params_.ctrl.qeq_flag) {
    ReaxFFEngine<real>* engine = this;
    solve_qeq(nullptr, &engine, box, &type, &position);
  }

  compute_bond_orders(box, type, position, NN, NL);
  compute_bonded_terms(box, type, position);
  compute_bond_order_forces();
  compute_nonbonded_and_flush(N, box, type, position, NN, NL, potential, force, virial);
}

template <typename real>
void ReaxFFEngine<real>::clear_properties()
{
  const int N = num_atoms_;
  CHECK(gpuMemset(pe_tmp_.data(), 0, sizeof(real) * N));
  CHECK(gpuMemset(f_tmp_.data(), 0, sizeof(real) * 3 * N));
  CHECK(gpuMemset(v_tmp_.data(), 0, sizeof(real) * 9 * N));
}

template <typename real>
void ReaxFFEngine<real>::migrate_history(MultiGPU& devices, ReaxFFEngine<real>** engines)
{
  const int count = devices.number_of_partitions();
  const int steps = engines[0]->qeq_hist_count_;
  std::vector<real> history;
  std::vector<real> local;
  for (int p = 0; p < count; ++p) {
    auto& e = *engines[p];
    const auto& ids = e.history_ids_;
    if (!steps || ids.empty() || ids == devices.partition(p).cpu_global_id)
      continue;
    if (history.empty())
      history.resize(size_t(devices.number_of_atoms()) * 2 * steps);
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const size_t n = ids.size();
    local.resize(n * 2 * steps);
    e.qeq_s_hist_.copy_to_host(local.data(), n * steps);
    e.qeq_t_hist_.copy_to_host(local.data() + n * steps, n * steps);
    for (size_t i = 0; i < n; ++i)
      for (int k = 0; k < 2 * steps; ++k)
        history[size_t(ids[i]) * 2 * steps + k] = local[k * n + i];
  }
  for (int p = 0; p < count; ++p) {
    auto& e = *engines[p];
    const auto& ids = devices.partition(p).cpu_global_id;
    if (ids == e.history_ids_)
      continue;
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const size_t n = ids.size();
    e.history_ids_ = ids;
    e.qeq_s_hist_.resize(n * QEQ_HIST_LEN, real(0.0));
    e.qeq_t_hist_.resize(n * QEQ_HIST_LEN, real(0.0));
    if (steps && n) {
      local.resize(n * 2 * steps);
      for (size_t i = 0; i < n; ++i)
        for (int k = 0; k < 2 * steps; ++k)
          local[k * n + i] = history[size_t(ids[i]) * 2 * steps + k];
      e.qeq_s_hist_.copy_from_host(local.data(), n * steps);
      e.qeq_t_hist_.copy_from_host(local.data() + n * steps, n * steps);
    }
  }
}

template <typename real>
static __global__ void gpu_load_charges(int n, const float* input, real* charges)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    charges[i] = input[i];
}

template <typename real>
void ReaxFFEngine<real>::compute_partitions(
  MultiGPU& devices, Box& box, ReaxFFEngine<real>** engines)
{
  const int count = devices.number_of_partitions();
  const bool qeq = engines[0]->d_params_.ctrl.qeq_flag != 0;
  if (qeq)
    migrate_history(devices, engines);
  real* charges[MultiGPU::max_partitions] = {};
  real* forces[MultiGPU::max_partitions] = {};
  real* virials[MultiGPU::max_partitions] = {};
  for (int p = 0; p < count; ++p) {
    auto& part = devices.partition(p);
    auto& e = *engines[p];
    const int n = part.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    if (e.num_atoms_ != part.num_local)
      e.initialize_buffers(part.num_local);
    e.neighbor_manager_.update(part.num_local, box, part.local_position);
    e.sort_partition_neighbors(part.local_id.data());
    e.clear_properties();
    charges[p] = e.charge_.data();
    forces[p] = e.f_tmp_.data();
    virials[p] = e.v_tmp_.data();
    if (!qeq) {
      gpu_load_charges<<<(n - 1) / 128 + 1, 128>>>(n, part.atom.charge.data(), charges[p]);
      GPU_CHECK_KERNEL
    }
  }
  if (qeq)
    solve_qeq(&devices, engines, box);
  ReaxFFExchange exchange(devices, engines);
  exchange.forward_values(charges);
  compute_partition_bonds(devices, box, engines);
  exchange.reverse_values(forces, 3);
  exchange.reverse_values(virials, 9);
  for (int p = 0; p < count; ++p) {
    auto& part = devices.partition(p);
    auto& atom = part.atom;
    auto& e = *engines[p];
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    if (qeq)
      atom.charge.copy_from_device(e.charge_float_.data());
    e.compute_nonbonded_and_flush(
      n,
      box,
      part.local_type,
      part.local_position,
      e.neighbor_manager_.get_candidate_NN(),
      e.partition_NL_,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom);
  }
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

} // namespace

ReaxFF::ReaxFF(
  FILE* fid,
  int num_types,
  const Atom& atom,
  const std::string& potential_file,
  const RunInput& run_input,
  MultiGPU* devices)
{
  reaxff::ForceFieldHost ff_host;
  std::string err;
  if (!reaxff::parse_wrapper_and_ffield(
        fid, num_types, get_parent_dir(potential_file), ff_host, err)) {
    PRINT_INPUT_ERROR(err.c_str());
  }

  if (run_input.contains("add_efield")) {
    PRINT_INPUT_ERROR("ReaxFF does not support add_efield.");
  }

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
    "  QEq             = %s (tol = %.1e, maxiter = %d, check_freq = %d)\n",
    ff_host.ctrl.qeq_flag ? "enabled" : "fixed charges from model.xyz",
    ff_host.ctrl.qeq_tol,
    ff_host.ctrl.qeq_maxiter,
    ff_host.ctrl.qeq_check_freq);
  printf("  virial          = total/fast (per-atom values are not exact for heat current)\n");

  rc = ff_host.ctrl.nonb_cut;
  if (ff_host.ctrl.hbond_cut > rc) {
    rc = ff_host.ctrl.hbond_cut;
  }
  if (ff_host.ctrl.bond_cut > rc) {
    rc = ff_host.ctrl.bond_cut;
  }

  const int count = devices ? devices->number_of_partitions() : 1;
  const int n = devices ? 0 : atom.number_of_atoms;
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(devices ? devices->device_id(p) : 0, devices != nullptr);
    if (ff_host.use_double)
      engine_fp64_.emplace_back(new reaxff::ReaxFFEngine<double>(ff_host, n, rc, atom.cpu_charge));
    else
      engine_fp32_.emplace_back(new reaxff::ReaxFFEngine<float>(ff_host, n, rc, atom.cpu_charge));
  }
}

template <typename real>
static void compute_reaxff_partitions(
  MultiGPU& devices,
  Box& box,
  const std::vector<std::unique_ptr<reaxff::ReaxFFEngine<real>>>& models)
{
  reaxff::ReaxFFEngine<real>* engines[MultiGPU::max_partitions];
  for (int p = 0; p < devices.number_of_partitions(); ++p)
    engines[p] = models[p].get();
  reaxff::ReaxFFEngine<real>::compute_partitions(devices, box, engines);
}

void ReaxFF::compute_partitions(MultiGPU& devices, Box& box)
{
  if (!engine_fp64_.empty())
    compute_reaxff_partitions(devices, box, engine_fp64_);
  else
    compute_reaxff_partitions(devices, box, engine_fp32_);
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
  if (!engine_fp64_.empty()) {
    engine_fp64_.front()->compute(N, box, type, position, potential, force, virial);
  } else {
    engine_fp32_.front()->compute(N, box, type, position, potential, force, virial);
  }
}

GPU_Vector<float>& ReaxFF::get_charge_reference()
{
  if (!engine_fp64_.empty()) {
    return engine_fp64_.front()->get_charge_reference();
  }
  return engine_fp32_.front()->get_charge_reference();
}
