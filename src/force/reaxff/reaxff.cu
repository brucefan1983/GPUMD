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
  : rc_(rc)
{
  upload_parameters(convert_force_field<real>(ff_host));
  if (!num_atoms) {
    CHECK(gpuStreamSynchronize(nullptr));
    return;
  }
  initialize_buffers(num_atoms, nullptr);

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
void ReaxFFEngine<real>::upload_parameters(const ForceFieldTyped<real>& ff)
{
  d_sbp_.assign(ff.sbp);
  d_tbp_.assign(ff.tbp);
  d_thbp_.assign(ff.thbp);
  d_fbp_.assign(ff.fbp);
  d_hbp_.assign(ff.hbp);
  d_lr_table_.assign(ff.lr_table);

  d_params_ = ff.make_host_view();
  d_params_.sbp = d_sbp_.data();
  d_params_.tbp = d_tbp_.data();
  d_params_.thbp = d_thbp_.data();
  d_params_.fbp = d_fbp_.data();
  d_params_.hbp = d_hbp_.data();
  d_params_.lr_table = d_lr_table_.data();

  has_torsions_ = false;
  has_hbonds_ = false;
  const int ng = ff.num_gpumd_types;
  const int nf = ff.num_ff_types;
  for (int a = 0; a < ng; ++a) {
    const int ta = ff.type_map[a];
    for (int b = 0; b < ng; ++b) {
      const int tb = ff.type_map[b];
      for (int c = 0; c < ng; ++c) {
        const int tc = ff.type_map[c];
        if (ff.ctrl.hbond_cut > real(0.0) && ff.hbp[(ta * nf + tb) * nf + tc].r0_hb > real(0.0)) {
          has_hbonds_ = true;
        }
        for (int d = 0; d < ng; ++d) {
          const int td = ff.type_map[d];
          if (ff.fbp[((ta * nf + tb) * nf + tc) * nf + td].cnt > 0) {
            has_torsions_ = true;
          }
        }
      }
    }
  }
}

template <typename real>
void ReaxFFEngine<real>::initialize_buffers(int num_atoms, gpuStream_t stream, bool distributed)
{
  if (!distributed) {
    neighbor_manager_.initialize(rc_, num_atoms, d_params_.ctrl.max_nbrs);
    qeq_hist_count_ = 0;
  }
  num_atoms_ = num_atoms;
  const size_t N = static_cast<size_t>(num_atoms);
  const size_t max_b = static_cast<size_t>(d_params_.ctrl.max_bonds);
  const size_t max_hb = static_cast<size_t>(d_params_.ctrl.max_hbonds);
  const size_t max_nb = static_cast<size_t>(d_params_.ctrl.max_nbrs);

  bond_num_.resize_reuse(N);
  bond_list_.resize_reuse(N * max_b);
  atom_state_.resize_reuse(N);
  dE_dBOp_arr_.resize_reuse(N * max_b);
  dE_dBOp_pi_arr_.resize_reuse(N * max_b);
  dE_dBOp_pi2_arr_.resize_reuse(N * max_b);

  if (has_hbonds_) {
    hbond_num_.resize_reuse(N);
    hbond_list_.resize_reuse(N * max_hb);
  }

  pe_tmp_.resize_reuse(N);
  f_tmp_.resize_reuse(N * 3);
  v_tmp_.resize_reuse(N * 9);

  charge_.resize_reuse(N);
  charge_float_.resize_reuse(N);
  if (!distributed) {
    charge_.fill_async(real(0.0), stream);
    charge_float_.fill_async(0.0f, stream);
  }

  if (d_params_.ctrl.qeq_flag != 0) {
    qeq_H_nn_.resize_reuse(N);
    qeq_H_nbr_.resize_reuse(N * max_nb);
    qeq_H_val_.resize_reuse(N * max_nb);
    qeq_H_diag_.resize_reuse(N);
    qeq_H_diag_inv_.resize_reuse(N);
    qeq_s_.resize_reuse(N);
    qeq_t_.resize_reuse(N);
    if (!distributed) {
      qeq_history_.initialize(nullptr, num_atoms, 2 * QEQ_HIST_LEN);
      qeq_history_.fields()[0].fill_async(real(0.0), stream);
    }
    qeq_r_s_.resize_reuse(N);
    qeq_r_t_.resize_reuse(N);
    qeq_d_s_.resize_reuse(N);
    qeq_d_t_.resize_reuse(N);
    qeq_q_s_.resize_reuse(N);
    qeq_q_t_.resize_reuse(N);
    qeq_z_s_.resize_reuse(N);
    qeq_z_t_.resize_reuse(N);
  }
}

template <typename real>
void ReaxFFEngine<real>::compute(const Force_Input& input)
{
  const int N = input.number_of_atoms;
  auto& box = input.box;
  if (N != num_atoms_)
    initialize_buffers(N, input.stream);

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

  neighbor_manager_.update(N, box, input.position, input.stream);
  const auto candidates = candidate_list(neighbor_manager_, N);
  const auto domain = input.domain();
  clear_properties(domain.stream);
  if (d_params_.ctrl.qeq_flag) {
    ReaxFFEngine<real>* engine = this;
    solve_qeq(nullptr, &engine, box, &domain);
  }
  compute_bond_orders(domain, candidates);
  correct_bond_orders(domain);
  compute_bonded_terms(domain);
  compute_bond_order_forces(domain);
  compute_bond_forces(domain);
  compute_nonbonded_and_flush(domain, candidates);
}

template <typename real>
void ReaxFFEngine<real>::clear_properties(gpuStream_t stream)
{
  const int N = num_atoms_;
  CHECK(gpuMemsetAsync(pe_tmp_.data(), 0, sizeof(real) * N, stream));
  CHECK(gpuMemsetAsync(f_tmp_.data(), 0, sizeof(real) * 3 * N, stream));
  CHECK(gpuMemsetAsync(v_tmp_.data(), 0, sizeof(real) * 9 * N, stream));
}

template <typename real>
void ReaxFFEngine<real>::migrate_history(MultiGPU& devices)
{
  if (qeq_history_.fields().empty()) {
    qeq_history_.initialize(devices, -1, 0, 2 * QEQ_HIST_LEN);
    for (int p = 0; p < devices.number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(devices.device_id(p));
      qeq_history_.fields()[p].fill_async(real(0.0), devices.stream(p));
    }
  } else {
    qeq_history_.update(devices);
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
  MultiGPU& devices, Box& box, ReaxFFEngine<real>** engines, bool rebuilt)
{
  const int count = devices.number_of_partitions();
  const bool qeq = engines[0]->d_params_.ctrl.qeq_flag != 0;
  if (qeq && rebuilt)
    engines[0]->migrate_history(devices);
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
      e.initialize_buffers(part.num_local, part.stream.get(), true);
    e.clear_properties(part.stream.get());
    charges[p] = e.charge_.data();
    forces[p] = e.f_tmp_.data();
    virials[p] = e.v_tmp_.data();
    if (!qeq) {
      gpu_load_charges<<<(n - 1) / 128 + 1, 128, 0, part.stream.get()>>>(
        n, part.atom.charge.data(), charges[p]);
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
      atom.charge.copy_from_device_async(e.charge_float_.data(), part.stream.get());
    e.compute_nonbonded_and_flush(
      part.force_domain(box), candidate_list(part.neighbor_manager, part.num_local));
  }
}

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

std::vector<std::string> reaxff_parameter_files(const char* filename)
{
  FILE* fid = my_fopen(filename, "r");
  int num_types;
  const int count = std::fscanf(fid, "%*s%d", &num_types);
  PRINT_SCANF_ERROR(count, 1, "Reading error for ReaxFF potential.");
  reaxff::ForceFieldHost ff;
  std::string err;
  const bool valid = reaxff::parse_wrapper(fid, num_types, get_parent_dir(filename), ff, err);
  std::fclose(fid);
  if (!valid)
    PRINT_INPUT_ERROR(err.c_str());
  return {ff.ffield_path};
}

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
  bool rebuilt,
  const std::vector<std::unique_ptr<reaxff::ReaxFFEngine<real>>>& models)
{
  reaxff::ReaxFFEngine<real>* engines[MultiGPU::max_partitions];
  for (int p = 0; p < devices.number_of_partitions(); ++p)
    engines[p] = models[p].get();
  reaxff::ReaxFFEngine<real>::compute_partitions(devices, box, engines, rebuilt);
}

void ReaxFF::compute_partitions(const Force_Batch& batch)
{
  auto& devices = batch.devices;
  auto& box = batch.box;
  const bool rebuilt = batch.rebuilt;
  if (!engine_fp64_.empty())
    compute_reaxff_partitions(devices, box, rebuilt, engine_fp64_);
  else
    compute_reaxff_partitions(devices, box, rebuilt, engine_fp32_);
}

ReaxFF::~ReaxFF() = default;

void ReaxFF::compute(const Force_Input& input)
{
  if (!engine_fp64_.empty()) {
    engine_fp64_.front()->compute(input);
  } else {
    engine_fp32_.front()->compute(input);
  }
}

void ReaxFF::reset_state()
{
  for (auto& engine : engine_fp32_)
    engine->reset_state();
  for (auto& engine : engine_fp64_)
    engine->reset_state();
}

GPU_Vector<float>& ReaxFF::get_charge_reference()
{
  if (!engine_fp64_.empty()) {
    return engine_fp64_.front()->get_charge_reference();
  }
  return engine_fp32_.front()->get_charge_reference();
}
