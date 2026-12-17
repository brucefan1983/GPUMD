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
#include "reaxff_qeq_partition.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/run_input.cuh"
#include <cstdio>

namespace reaxff
{

template <typename real>
ReaxFFEngine<real>::ReaxFFEngine(
  const ForceFieldHost& ff_host, int num_atoms, double rc, const std::vector<float>& init_charges)
  : ReaxFFEngine(ff_host)
{
  rc_ = rc;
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
ReaxFFEngine<real>::ReaxFFEngine(const ForceFieldHost& ff_host)
  : ff_typed_(convert_force_field<real>(ff_host))
{
  upload_parameters();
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
void ReaxFFEngine<real>::allocate_force_buffers(int num_atoms)
{
  const size_t N = static_cast<size_t>(num_atoms);
  const size_t max_b = static_cast<size_t>(d_params_.ctrl.max_bonds);
  const size_t max_hb = static_cast<size_t>(d_params_.ctrl.max_hbonds);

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
}

template <typename real>
void ReaxFFEngine<real>::allocate_buffers(int num_atoms)
{
  allocate_force_buffers(num_atoms);
  num_atoms_ = num_atoms;
  const size_t N = num_atoms;
  const size_t max_nb = d_params_.ctrl.max_nbrs;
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
    qeq_scalars_.resize(24, 0.0);
  }
}

static void check_box(Box& box, double rc)
{
  const double volume = box.get_volume();
  const double tx = volume / box.get_area(0);
  const double ty = volume / box.get_area(1);
  const double tz = volume / box.get_area(2);
  const double min_thickness = 2.0 * (rc + NEIGHBOR_SKIN);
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

  check_box(box, rc_);
  neighbor_manager_.update(N, box, position);
  const GPU_Vector<int>& NN = neighbor_manager_.get_candidate_NN();
  const GPU_Vector<int>& NL = neighbor_manager_.get_candidate_NL();

  CHECK(gpuMemset(pe_tmp_.data(), 0, sizeof(real) * N));
  CHECK(gpuMemset(f_tmp_.data(), 0, sizeof(real) * 3 * N));
  CHECK(gpuMemset(v_tmp_.data(), 0, sizeof(real) * 9 * N));

  if (d_params_.ctrl.qeq_flag) {
    solve_qeq(box, type, position, NN, NL);
  }

  compute_bond_orders(box, type, position, NN, NL);
  compute_bonded_terms(box, type, position);
  compute_bond_order_forces();
  compute_nonbonded_and_flush(
    box,
    type,
    position,
    d_params_.ctrl.qeq_flag ? qeq_H_nn_ : NN,
    d_params_.ctrl.qeq_flag ? qeq_H_nbr_ : NL,
    potential,
    force,
    virial,
    N,
    charge_.data());
}

template class ReaxFFEngine<float>;
template class ReaxFFEngine<double>;

namespace
{
template <typename real>
__global__ void cast_charges(int n, const float* input, real* output)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    output[i] = real(input[i]);
}

template <typename real>
double partition_cutoff(const ForceFieldHost& ff, double rc)
{
  const auto params = convert_force_field<real>(ff);
  const auto p = params.make_host_view();
  const real r = real(0.4 * rc - 0.01);
  if (p.ctrl.bond_cut <= r)
    return rc;
  const double wide = std::max(rc, 2.5 * (double(p.ctrl.bond_cut) + 0.01));
  if (r <= real(0) || !(p.ctrl.bo_cut > real(0)))
    return wide;
  for (int i = 0; i < p.num_gpumd_types; ++i) {
    for (int j = 0; j < p.num_gpumd_types; ++j) {
      const auto& pair = p.tbp[p.idx2(p.map_type(i), p.map_type(j))];
      real s, pi, pi2, ds, dpi, dpi2;
      if (!(eval_uncorrected_bo(r, pair, real(0.5) * p.ctrl.bo_cut, s, pi, pi2, ds, dpi, dpi2) <=
            real(0)))
        return wide;
    }
  }
  return rc;
}
} // namespace

template <typename real>
class PartitionReaxFF
{
  using Engine = ReaxFFEngine<real>;
  Partition& partition_;
  int direction_;
  double rc_;
  PartitionRequirements requirements_;
  std::unique_ptr<PartitionQEq<real>> qeq_;
  std::unique_ptr<Engine> engines_[Partition::max_partitions];
  GPU_Vector<float> charges_;
  size_t generation_ = 0;

  struct LocalCharges {
    PartitionReaxFF& model;
    GPU_Vector<float>& operator()(int p) { return model.engines_[p]->charge_float_; }
  };

  void remap(Partition::Step& step)
  {
    for (int p = 0; p < step.num_partitions(); ++p) {
      const auto& layout = step.layout(p);
      if (!layout.num_owned())
        continue;
      const int device = step.device(p);
      CHECK(gpuSetDevice(device));
      Engine& e = *engines_[p];
      e.stream_ = step.stream(p);
      e.num_atoms_ = layout.num_centers();
      const size_t n = e.num_atoms_;
      if (e.bond_num_.size() < n) {
        const size_t capacity = Partition::grow_capacity(e.bond_num_.size(), n, step.num_atoms());
        e.allocate_force_buffers(capacity);
        if (!qeq_) {
          e.charge_.resize(capacity);
          e.charge_float_.resize(capacity);
        }
      }
      const size_t local = layout.num_local();
      if (e.global_id_.size() < local) {
        e.global_id_.resize(Partition::grow_capacity(e.global_id_.size(), local, step.num_atoms()));
      }
    }
    auto transfer = step.transfer();
    for (int p = transfer.first(); p >= 0; p = transfer.next(p)) {
      auto& d = transfer.data(p);
      const auto& layout = d.layout;
      d.wait_local();
      int start = 0;
      for (const auto& slice :
           {layout.owned,
            layout.inner_left,
            layout.inner_right,
            layout.outer_left,
            layout.outer_right}) {
        if (start < slice.local_end) {
          const int* ids = step.order() + (start + slice.global_offset);
          int* dest = engines_[p]->global_id_.data() + start;
          const size_t bytes = sizeof(int) * (slice.local_end - start);
          if (d.device)
            d.send(dest, ids, bytes);
          else
            CHECK(gpuMemcpyAsync(dest, ids, bytes, gpuMemcpyDeviceToDevice, d.transfer));
        }
        start = slice.local_end;
      }
    }
    if (!qeq_) {
      step.scatter_centers(charges_, LocalCharges{*this});
      for (int p = 0; p < step.num_partitions(); ++p) {
        if (!step.layout(p).num_owned())
          continue;
        CHECK(gpuSetDevice(step.device(p)));
        Engine& e = *engines_[p];
        cast_charges<<<(e.num_atoms_ + 127) / 128, 128, 0, e.stream_>>>(
          e.num_atoms_, e.charge_float_.data(), e.charge_.data());
        GPU_CHECK_KERNEL
      }
      CHECK(gpuSetDevice(0));
    }
    generation_ = step.generation();
  }

  void compute_step(Partition::Step& step, Box& box)
  {
    if (generation_ != step.generation())
      remap(step);
    if (qeq_)
      qeq_->solve(step, box);
    for (int p = 0; p < step.num_partitions(); ++p) {
      const int owned = step.layout(p).num_owned();
      if (!owned)
        continue;
      const auto local = step.local(p);
      const auto& a = local.atoms;
      const auto& nb = local.neighbors;
      Engine& e = *engines_[p];
      e.pe_tmp_.fill_async(real(0), e.stream_);
      e.f_tmp_.fill_async(real(0), e.stream_);
      e.v_tmp_.fill_async(real(0), e.stream_);
      e.compute_bond_orders(box, a.type, a.position, nb.NN, nb.NL);
      e.compute_bonded_terms(box, a.type, a.position);
      e.compute_bond_order_forces();
      e.compute_nonbonded_and_flush(
        box,
        a.type,
        a.position,
        qeq_ ? qeq_->counts(p) : nb.NN,
        qeq_ ? qeq_->neighbors(p) : nb.NL,
        a.potential,
        a.force,
        a.virial,
        owned,
        qeq_ ? qeq_->charge(p).data() : e.charge_.data());
    }
    CHECK(gpuSetDevice(0));
    if (qeq_)
      step.gather_owned(*qeq_, charges_);
  }

public:
  PartitionReaxFF(
    Partition& partition,
    int direction,
    double rc,
    PartitionRequirements requirements,
    const ForceFieldHost& ff,
    const Atom& atom)
    : partition_(partition), direction_(direction), rc_(rc), requirements_(requirements)
  {
    CHECK(gpuSetDevice(0));
    charges_.resize(atom.number_of_atoms, 0.0f);
    if (atom.cpu_charge.size() == charges_.size())
      charges_.copy_from_host(atom.cpu_charge.data());
    if (ff.ctrl.qeq_flag)
      qeq_.reset(new PartitionQEq<real>(ff));
    for (int p = 0; p < partition_.num_partitions(); ++p) {
      partition_.set_device(p);
      engines_[p].reset(new Engine(ff));
      engines_[p]->max_bo_distance_ = real(0.4 * requirements.cutoff);
    }
    partition_.set_device(0);
  }

  GPU_Vector<float>& charge() { return charges_; }

  void compute(int n, Box& box, const AtomArrays& arrays)
  {
    check_box(box, rc_);
    if (size_t(n) != charges_.size()) {
      if (!qeq_)
        PRINT_INPUT_ERROR("ReaxFF fixed charges require an unchanged atom count.");
      charges_.resize(n);
    }
    Partition::Step step(partition_, n, box, arrays, direction_, requirements_);
    compute_step(step, box);
    step.collect();
  }
};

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
  Partition& partition,
  int direction)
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

  if (partition.num_partitions() > 1) {
    const double cutoff = ff_host.use_double ? reaxff::partition_cutoff<double>(ff_host, rc)
                                             : reaxff::partition_cutoff<float>(ff_host, rc);
    const PartitionRequirements requirements{cutoff, 3};
    printf(
      "  ReaxFF partitions = %d, depth = 3, cutoff = %.5f A\n", partition.num_partitions(), cutoff);
    if (ff_host.use_double)
      split_fp64_.reset(
        new reaxff::PartitionReaxFF<double>(partition, direction, rc, requirements, ff_host, atom));
    else
      split_fp32_.reset(
        new reaxff::PartitionReaxFF<float>(partition, direction, rc, requirements, ff_host, atom));
    return;
  }
  if (ff_host.use_double) {
    engine_fp64_.reset(
      new reaxff::ReaxFFEngine<double>(ff_host, atom.number_of_atoms, rc, atom.cpu_charge));
  } else {
    engine_fp32_.reset(
      new reaxff::ReaxFFEngine<float>(ff_host, atom.number_of_atoms, rc, atom.cpu_charge));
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
  if (split_fp64_) {
    split_fp64_->compute(N, box, {type, position, potential, force, virial});
  } else if (split_fp32_) {
    split_fp32_->compute(N, box, {type, position, potential, force, virial});
  } else if (engine_fp64_) {
    engine_fp64_->compute(N, box, type, position, potential, force, virial);
  } else {
    engine_fp32_->compute(N, box, type, position, potential, force, virial);
  }
}

GPU_Vector<float>& ReaxFF::get_charge_reference()
{
  if (split_fp64_)
    return split_fp64_->charge();
  if (split_fp32_)
    return split_fp32_->charge();
  if (engine_fp64_) {
    return engine_fp64_->get_charge_reference();
  }
  return engine_fp32_->get_charge_reference();
}
