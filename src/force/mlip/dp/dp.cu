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
The class dealing with the Deep Potential(DP).

Major contributors:
  Ke Xu: Initial DP support and periodic-image force corrections.
  Hekai Bu: DP interface rewrite with ghost-atom handling.
  Ming-Yu Guo: PyTorch models, GPU edge inference, and triclinic-cell support.
  Ming-Yu Guo: Canonical-graph buffers and removal of the unused ghost-atom path.
  Ming-Yu Guo: Reuse DP device buffers across force evaluations.
  Ming-Yu Guo: Share the FP32 and FP64 edge-list kernels.
  Ming-Yu Guo: Reject partial periodicity for long-range DP models.
  Benrui Tang: External MLIP layout and NeighborManager integration.
------------------------------------------------------------------------------*/

#include "dp.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#define BLOCK_SIZE_FORCE 128

DP::DP(const MLIP_Config& config)
{
  set_dp_coeff();
  initialize_dp(config.require_model(), config.device_id);
}

void DP::reset_state()
{
  Potential::reset_state();
  neighbor_manager_.invalidate();
}

void DP::initialize_dp(const char* filename_dp, int device_id)
{
  int num_gpus;
  CHECK(gpuGetDeviceCount(&num_gpus));
  printf("\nInitialize deep potential by the file: %s and %d gpu(s).\n\n", filename_dp, num_gpus);
  deep_pot_.init(filename_dp, device_id);
  rc = deep_pot_.cutoff();
  int numb_types = deep_pot_.numb_types();
  int numb_types_spin = deep_pot_.numb_types_spin();
  int dim_fparam = deep_pot_.dim_fparam();
  int dim_aparam = deep_pot_.dim_aparam();

  std::string type_map_str;
  deep_pot_.get_type_map(type_map_str);

  printf("---------------------------------------------------------------\n");
  printf("  ++ cutoff: %f ++ \n", rc);
  printf("  ++ numb_types: %d ++ \n", numb_types);
  printf("  ++ numb_types_spin: %d ++ \n", numb_types_spin);
  printf("  ++ dim_fparam: %d ++ \n", dim_fparam);
  printf("  ++ dim_aparam: %d ++ \n", dim_aparam);
  printf("  ++ %s ++\n", type_map_str.c_str());
  printf("---------------------------------------------------------------\n");
}

void DP::set_dp_coeff(void)
{
  ener_unit_cvt_factor_ = 1; // 1.0 / 8.617343e-5;
  dist_unit_cvt_factor_ = 1; // gpumd: angstrom, dp: angstrom;
  force_unit_cvt_factor_ = ener_unit_cvt_factor_ / dist_unit_cvt_factor_;
  virial_unit_cvt_factor_ = 1; // ener_unit_cvt_factor_
}

namespace
{
double cross_norm(double u0, double u1, double u2, double v0, double v1, double v2)
{
  double c0 = u1 * v2 - u2 * v1;
  double c1 = u2 * v0 - u0 * v2;
  double c2 = u0 * v1 - u1 * v0;
  return sqrt(c0 * c0 + c1 * c1 + c2 * c2);
}

template <typename T>
void grow_gpu(GPU_Vector<T>& values, const size_t count)
{
  if (values.size() < count) {
    values.resize(count);
  }
}

void dp_pack_box(const Box& box, double cell[9])
{
  cell[0] = box.cpu_h[0];
  cell[1] = box.cpu_h[3];
  cell[2] = box.cpu_h[6];
  cell[3] = box.cpu_h[1];
  cell[4] = box.cpu_h[4];
  cell[5] = box.cpu_h[7];
  cell[6] = box.cpu_h[2];
  cell[7] = box.cpu_h[5];
  cell[8] = box.cpu_h[8];
}

static __global__ void gpu_dp_pack_positions_aos(
  const int N,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  double* __restrict__ pos_aos)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    pos_aos[3 * i + 0] = x[i];
    pos_aos[3 * i + 1] = y[i];
    pos_aos[3 * i + 2] = z[i];
  }
}

void dp_pack_positions_aos(const int N, const GPU_Vector<double>& pos_soa, double* d_pos_aos)
{
  if (N <= 0) {
    return;
  }
  const int grid = (N - 1) / BLOCK_SIZE_FORCE + 1;
  gpu_dp_pack_positions_aos<<<grid, BLOCK_SIZE_FORCE>>>(
    N, pos_soa.data(), pos_soa.data() + N, pos_soa.data() + 2 * N, d_pos_aos);
  GPU_CHECK_KERNEL
}

static __global__ void gpu_dp_add_results(
  const int N,
  const double* __restrict__ e,
  const double* __restrict__ f,
  const double* __restrict__ v,
  double* __restrict__ energy,
  double* __restrict__ force,
  double* __restrict__ virial,
  const double e_factor,
  const double f_factor,
  const double v_factor)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const size_t n = static_cast<size_t>(N);
    energy[i] += e_factor * e[i];
    force[i] += f_factor * f[3 * i + 0];
    force[n + i] += f_factor * f[3 * i + 1];
    force[2 * n + i] += f_factor * f[3 * i + 2];
    const double* vi = v + static_cast<size_t>(i) * 9;
    // DP per-atom virial is column-major [xx, yx, zx, xy, yy, zy, xz, yz, zz].
    // GPUMD virial is [xx, yy, zz, xy, xz, yz, yx, zx, zy].
    virial[0 * n + i] += v_factor * vi[0];
    virial[1 * n + i] += v_factor * vi[4];
    virial[2 * n + i] += v_factor * vi[8];
    virial[3 * n + i] += v_factor * vi[3];
    virial[4 * n + i] += v_factor * vi[6];
    virial[5 * n + i] += v_factor * vi[7];
    virial[6 * n + i] += v_factor * vi[1];
    virial[7 * n + i] += v_factor * vi[2];
    virial[8 * n + i] += v_factor * vi[5];
  }
}

void dp_add_results(
  const Force_Input& input,
  const double* e,
  const double* f,
  const double* v,
  const double e_factor,
  const double f_factor,
  const double v_factor)
{
  const int N = input.number_of_atoms;
  if (N <= 0) {
    return;
  }
  const int grid = (N - 1) / BLOCK_SIZE_FORCE + 1;
  gpu_dp_add_results<<<grid, BLOCK_SIZE_FORCE>>>(
    N,
    e,
    f,
    v,
    input.potential.data(),
    input.force.data(),
    input.virial.data(),
    e_factor,
    f_factor,
    v_factor);
  GPU_CHECK_KERNEL
}

// Materialize the compact edge schema from GPUMD's neighbor list (NN, NL).
// For each local atom n1 and each of its NN[n1] neighbors n2, emit one edge
// (src = n2, dst = n1) with minimum-image bond vector r(n2) - r(n1).
// Displacement stays in double precision and is converted when stored.
template <typename Vec>
static __global__ void dp_fill_edges(
  const int N,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const int* __restrict__ edge_offset,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const Box box,
  const int nedge,
  int* edge_index,
  Vec* edge_vec)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int count = NN[n1];
    const int base = edge_offset[n1];
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[static_cast<size_t>(c) * N + n1];
      double x12 = x[n2] - x1;
      double y12 = y[n2] - y1;
      double z12 = z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      const size_t e = static_cast<size_t>(base + c);
      edge_index[e] = n2;
      edge_index[static_cast<size_t>(nedge) + e] = n1;
      edge_vec[e * 3 + 0] = static_cast<Vec>(x12);
      edge_vec[e * 3 + 1] = static_cast<Vec>(y12);
      edge_vec[e * 3 + 2] = static_cast<Vec>(z12);
    }
  }
}

// Build the compact canonical graph ABI used by compressed DPA4C artifacts.
static __global__ void dp_fill_canonical_edges(
  const int N,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const int* __restrict__ edge_offset,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const Box box,
  int* source,
  float* edge_vec,
  int* source_count)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int count = NN[n1];
    const int base = edge_offset[n1];
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[static_cast<size_t>(c) * N + n1];
      double x12 = x[n2] - x1;
      double y12 = y[n2] - y1;
      double z12 = z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      const int edge = base + c;
      source[edge] = n2;
      edge_vec[edge * 3] = static_cast<float>(x12);
      edge_vec[edge * 3 + 1] = static_cast<float>(y12);
      edge_vec[edge * 3 + 2] = static_cast<float>(z12);
      atomicAdd(source_count + n2, 1);
    }
  }
}

static __global__ void dp_prepare_canonical_nodes(
  const int N,
  const int nedge,
  const int* __restrict__ type,
  const int* __restrict__ destination_offset,
  std::int64_t* model_type,
  std::int64_t* destination_row_ptr)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    model_type[n1] = static_cast<std::int64_t>(type[n1]);
    destination_row_ptr[n1] = static_cast<std::int64_t>(destination_offset[n1]);
  }
  if (n1 == N - 1) {
    destination_row_ptr[N] = static_cast<std::int64_t>(nedge);
  }
}

static __global__ void dp_prepare_canonical_source_rows(
  const int N,
  const int nedge,
  const int* __restrict__ source_offset,
  std::int64_t* source_row_ptr,
  int* source_cursor)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int offset = source_offset[n1];
    source_row_ptr[n1] = static_cast<std::int64_t>(offset);
    source_cursor[n1] = offset;
  }
  if (n1 == N - 1) {
    source_row_ptr[N] = static_cast<std::int64_t>(nedge);
  }
}

static __global__ void dp_build_canonical_source_order(
  const int nedge, const int* __restrict__ source, int* source_cursor, std::int64_t* source_order)
{
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge < nedge) {
    const int position = atomicAdd(source_cursor + source[edge], 1);
    source_order[position] = static_cast<std::int64_t>(edge);
  }
}

static __global__ void dp_fill_canonical_guards(
  const int edge_begin,
  const int edge_storage,
  int* source,
  float* edge_vec,
  std::int64_t* source_order)
{
  const int edge = edge_begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (edge < edge_storage) {
    source[edge] = 0;
    edge_vec[edge * 3] = 0.0f;
    edge_vec[edge * 3 + 1] = 0.0f;
    edge_vec[edge * 3 + 2] = 0.0f;
    source_order[edge] = static_cast<std::int64_t>(edge);
  }
}

} // namespace

void DP::compute_gpu_edges(const Force_Input& input)
{
  const int N = input.number_of_atoms;
  Box& box = input.box;
  const auto& type = input.type;
  const auto& position_per_atom = input.position;
  const int grid_size = (N - 1) / BLOCK_SIZE_FORCE + 1;

  if (neighbor_manager_.get_candidate_stride() != static_cast<size_t>(N)) {
    neighbor_manager_.initialize_auto(rc, N);
  }
  neighbor_manager_.check_cutoff(rc);
  const Candidate_List candidates = input.neighbors(neighbor_manager_);
  if (nn_local_.size() != static_cast<size_t>(N)) {
    nn_local_.resize(N);
  }
  const size_t needed_nl = static_cast<size_t>(N) * candidates.max_neighbors;
  if (nl_local_.size() != needed_nl) {
    nl_local_.resize(needed_nl);
  }
  find_local_neighbor(input.domain(), candidates, rc, nn_local_, nl_local_);

  grow_gpu(dp_atom_energy_gpu_, static_cast<size_t>(N));
  grow_gpu(dp_force_rowmajor_, static_cast<size_t>(N) * 3);
  grow_gpu(dp_atom_virial_gpu_, static_cast<size_t>(N) * 9);

  const auto total = thrust::reduce(
    thrust::device, nn_local_.data(), nn_local_.data() + N, 0LL, thrust::plus<long long>());
  if (total > INT_MAX / 3) {
    PRINT_INPUT_ERROR("DP graph exceeds the 32-bit edge index limit.");
  }
  const int nedge = static_cast<int>(total);
  grow_gpu(dp_edge_offset_, static_cast<size_t>(N));
  edge_scan_.run(nn_local_.data(), dp_edge_offset_.data(), N, nullptr);

  if (deep_pot_.uses_canonical_graph_inference()) {
    const int edge_storage = nedge < 2 ? 2 : nedge;
    if (
      deepmd_compat::canonical_index_width(static_cast<std::int64_t>(N)) != DP_CANONICAL_INDEX32) {
      PRINT_INPUT_ERROR("DP canonical graph source indices do not fit in 32 bits.");
    }
    grow_gpu(dp_edge_index_, static_cast<size_t>(edge_storage));
    grow_gpu(dp_edge_vec_, static_cast<size_t>(3 * edge_storage));
    grow_gpu(dp_position_gpu_trans_, static_cast<size_t>(N));
    grow_gpu(dp_position_gpu_, static_cast<size_t>(N + 1));
    grow_gpu(e_f_v_gpu_, static_cast<size_t>(N + 1));
    grow_gpu(source_order_, static_cast<size_t>(edge_storage));
    grow_gpu(source_count_, static_cast<size_t>(N));
    grow_gpu(source_cursor_, static_cast<size_t>(N));

    auto* model_type = reinterpret_cast<std::int64_t*>(dp_position_gpu_trans_.data());
    auto* destination_row_ptr = reinterpret_cast<std::int64_t*>(dp_position_gpu_.data());
    auto* source_row_ptr = reinterpret_cast<std::int64_t*>(e_f_v_gpu_.data());
    int* source = dp_edge_index_.data();
    float* edge_vec = dp_edge_vec_.data();

    dp_prepare_canonical_nodes<<<grid_size, BLOCK_SIZE_FORCE>>>(
      N, nedge, type.data(), dp_edge_offset_.data(), model_type, destination_row_ptr);
    GPU_CHECK_KERNEL
    CHECK(gpuMemset(source_count_.data(), 0, sizeof(int) * N));
    if (nedge > 0) {
      dp_fill_canonical_edges<<<grid_size, BLOCK_SIZE_FORCE>>>(
        N,
        nn_local_.data(),
        nl_local_.data(),
        dp_edge_offset_.data(),
        position_per_atom.data(),
        position_per_atom.data() + N,
        position_per_atom.data() + N * 2,
        box,
        source,
        edge_vec,
        source_count_.data());
      GPU_CHECK_KERNEL
    }
    edge_scan_.run(source_count_.data(), dp_edge_offset_.data(), N, nullptr);
    dp_prepare_canonical_source_rows<<<grid_size, BLOCK_SIZE_FORCE>>>(
      N, nedge, dp_edge_offset_.data(), source_row_ptr, source_cursor_.data());
    GPU_CHECK_KERNEL
    if (nedge > 0) {
      const int edge_grid = (nedge - 1) / BLOCK_SIZE_FORCE + 1;
      dp_build_canonical_source_order<<<edge_grid, BLOCK_SIZE_FORCE>>>(
        nedge, source, source_cursor_.data(), source_order_.data());
      GPU_CHECK_KERNEL
    }
    if (edge_storage > nedge) {
      const int guard_grid = (edge_storage - nedge - 1) / BLOCK_SIZE_FORCE + 1;
      dp_fill_canonical_guards<<<guard_grid, BLOCK_SIZE_FORCE>>>(
        nedge, edge_storage, source, edge_vec, source_order_.data());
      GPU_CHECK_KERNEL
    }

    double* d_coord = nullptr;
    double host_box[9];
    const double* box_ptr = nullptr;
    if (deep_pot_.has_long_range()) {
      const bool periodic = box.pbc_x && box.pbc_y && box.pbc_z;
      const bool open = !box.pbc_x && !box.pbc_y && !box.pbc_z;
      if (!periodic && !open) {
        char message[160];
        snprintf(
          message,
          sizeof(message),
          "DP long-range inference cannot represent partial periodicity (pbc = %d %d %d).",
          box.pbc_x,
          box.pbc_y,
          box.pbc_z);
        PRINT_INPUT_ERROR(message);
      }
      grow_gpu(canonical_coord_, static_cast<size_t>(N) * 3);
      dp_pack_positions_aos(N, position_per_atom, canonical_coord_.data());
      d_coord = canonical_coord_.data();
      if (periodic) {
        dp_pack_box(box, host_box);
        box_ptr = host_box;
      }
    }

    deep_pot_.compute_canonical_graph_gpu(
      dp_atom_energy_gpu_.data(),
      dp_force_rowmajor_.data(),
      nullptr,
      dp_atom_virial_gpu_.data(),
      model_type,
      reinterpret_cast<const std::uint32_t*>(source),
      DP_CANONICAL_INDEX32,
      edge_vec,
      destination_row_ptr,
      source_row_ptr,
      source_order_.data(),
      d_coord,
      nullptr,
      nullptr,
      box_ptr,
      static_cast<std::int64_t>(N),
      static_cast<std::int64_t>(N),
      static_cast<std::int64_t>(edge_storage),
      nullptr);
  } else {
    grow_gpu(dp_position_gpu_trans_, static_cast<size_t>(N) * 3);
    dp_pack_positions_aos(N, position_per_atom, dp_position_gpu_trans_.data());
    const int* edge_index_ptr = nullptr;
    if (nedge > 0) {
      grow_gpu(dp_edge_index_, static_cast<size_t>(nedge) * 2);
      edge_index_ptr = dp_edge_index_.data();
    }
    if (deep_pot_.uses_fp32_edge_vectors()) {
      const float* edge_vec_ptr = nullptr;
      if (nedge > 0) {
        grow_gpu(dp_edge_vec_, static_cast<size_t>(nedge) * 3);
        dp_fill_edges<float><<<grid_size, BLOCK_SIZE_FORCE>>>(
          N,
          nn_local_.data(),
          nl_local_.data(),
          dp_edge_offset_.data(),
          position_per_atom.data(),
          position_per_atom.data() + N,
          position_per_atom.data() + N * 2,
          box,
          nedge,
          dp_edge_index_.data(),
          dp_edge_vec_.data());
        GPU_CHECK_KERNEL
        edge_vec_ptr = dp_edge_vec_.data();
      }
      const std::vector<double> no_param;
      deep_pot_.compute_edges_gpu(
        dp_atom_energy_gpu_.data(),
        dp_force_rowmajor_.data(),
        dp_atom_virial_gpu_.data(),
        dp_position_gpu_trans_.data(),
        type.data(),
        edge_index_ptr,
        edge_vec_ptr,
        N,
        nedge,
        no_param,
        no_param);
    } else {
      const double* edge_vec_ptr = nullptr;
      if (nedge > 0) {
        grow_gpu(dp_edge_vec64_, static_cast<size_t>(nedge) * 3);
        dp_fill_edges<double><<<grid_size, BLOCK_SIZE_FORCE>>>(
          N,
          nn_local_.data(),
          nl_local_.data(),
          dp_edge_offset_.data(),
          position_per_atom.data(),
          position_per_atom.data() + N,
          position_per_atom.data() + N * 2,
          box,
          nedge,
          dp_edge_index_.data(),
          dp_edge_vec64_.data());
        GPU_CHECK_KERNEL
        edge_vec_ptr = dp_edge_vec64_.data();
      }
      deep_pot_.compute_edges_gpu(
        dp_atom_energy_gpu_.data(),
        dp_force_rowmajor_.data(),
        dp_atom_virial_gpu_.data(),
        dp_position_gpu_trans_.data(),
        type.data(),
        edge_index_ptr,
        edge_vec_ptr,
        N,
        nedge);
    }
  }

  dp_add_results(
    input,
    dp_atom_energy_gpu_.data(),
    dp_force_rowmajor_.data(),
    dp_atom_virial_gpu_.data(),
    ener_unit_cvt_factor_,
    force_unit_cvt_factor_,
    virial_unit_cvt_factor_);
}

void DP::compute(const Force_Input& input)
{
  if (input.number_of_atoms <= 0) {
    return;
  }
  check_mlip_single_system(input);

  const int number_of_atoms = input.number_of_atoms;
  Box& box = input.box;
  const auto& type = input.type;
  const auto& position_per_atom = input.position;

  if (!box.is_small_box(rc + NEIGHBOR_SKIN) && deep_pot_.supports_device_edge_inference()) {
    compute_gpu_edges(input);
    return;
  }

  neighbor_manager_.invalidate();

  grow_gpu(dp_position_gpu_trans_, static_cast<size_t>(number_of_atoms) * 3);
  dp_position_cpu_.resize(static_cast<size_t>(number_of_atoms) * 3);
  dp_pack_positions_aos(number_of_atoms, position_per_atom, dp_position_gpu_trans_.data());
  dp_position_gpu_trans_.copy_to_host(
    dp_position_cpu_.data(), static_cast<size_t>(number_of_atoms) * 3);

  type_cpu_.resize(number_of_atoms);
  CHECK(
    gpuMemcpy(type_cpu_.data(), type.data(), sizeof(int) * number_of_atoms, gpuMemcpyDeviceToHost));

  double dp_h[9];
  for (int i = 0; i < 9; ++i) {
    dp_h[i] = box.cpu_h[i];
  }

  if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
    if (box.is_orthogonal) {
      double xmin = 1e30, xmax = -1e30;
      double ymin = 1e30, ymax = -1e30;
      double zmin = 1e30, zmax = -1e30;
      for (int i = 0; i < number_of_atoms; ++i) {
        double x = dp_position_cpu_[i * 3];
        double y = dp_position_cpu_[i * 3 + 1];
        double z = dp_position_cpu_[i * 3 + 2];
        if (x < xmin)
          xmin = x;
        if (x > xmax)
          xmax = x;
        if (y < ymin)
          ymin = y;
        if (y > ymax)
          ymax = y;
        if (z < zmin)
          zmin = z;
        if (z > zmax)
          zmax = z;
      }

      double shift_x = 0.0, shift_y = 0.0, shift_z = 0.0;

      if (box.pbc_x == 0) {
        double extent = xmax - xmin;
        double needed = extent + 4.0 * rc;
        if (needed > dp_h[0]) {
          double scale = needed / dp_h[0];
          dp_h[0] *= scale;
        }
        shift_x = dp_h[0] * 0.5 - (xmin + xmax) * 0.5;
      }
      if (box.pbc_y == 0) {
        double extent = ymax - ymin;
        double needed = extent + 4.0 * rc;
        if (needed > dp_h[4]) {
          double scale = needed / dp_h[4];
          dp_h[4] *= scale;
        }
        shift_y = dp_h[4] * 0.5 - (ymin + ymax) * 0.5;
      }
      if (box.pbc_z == 0) {
        double extent = zmax - zmin;
        double needed = extent + 4.0 * rc;
        if (needed > dp_h[8]) {
          double scale = needed / dp_h[8];
          dp_h[8] *= scale;
        }
        shift_z = dp_h[8] * 0.5 - (zmin + zmax) * 0.5;
      }

      for (int i = 0; i < number_of_atoms; ++i) {
        dp_position_cpu_[i * 3] += shift_x;
        dp_position_cpu_[i * 3 + 1] += shift_y;
        dp_position_cpu_[i * 3 + 2] += shift_z;
      }
    } else {
      for (int i = 0; i < number_of_atoms; ++i) {
        double x = dp_position_cpu_[i * 3];
        double y = dp_position_cpu_[i * 3 + 1];
        double z = dp_position_cpu_[i * 3 + 2];
        dp_position_cpu_[i * 3] = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
        dp_position_cpu_[i * 3 + 1] = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
        dp_position_cpu_[i * 3 + 2] = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
      }

      double smin[3] = {1e30, 1e30, 1e30};
      double smax[3] = {-1e30, -1e30, -1e30};
      for (int i = 0; i < number_of_atoms; ++i) {
        for (int d = 0; d < 3; ++d) {
          double s = dp_position_cpu_[i * 3 + d];
          if (s < smin[d])
            smin[d] = s;
          if (s > smax[d])
            smax[d] = s;
        }
      }

      double volume = fabs(
        dp_h[0] * (dp_h[4] * dp_h[8] - dp_h[5] * dp_h[7]) +
        dp_h[1] * (dp_h[5] * dp_h[6] - dp_h[3] * dp_h[8]) +
        dp_h[2] * (dp_h[3] * dp_h[7] - dp_h[4] * dp_h[6]));
      double area_x = cross_norm(dp_h[1], dp_h[4], dp_h[7], dp_h[2], dp_h[5], dp_h[8]);
      double area_y = cross_norm(dp_h[2], dp_h[5], dp_h[8], dp_h[0], dp_h[3], dp_h[6]);
      double area_z = cross_norm(dp_h[0], dp_h[3], dp_h[6], dp_h[1], dp_h[4], dp_h[7]);

      int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
      double thickness[3] = {volume / area_x, volume / area_y, volume / area_z};

      for (int d = 0; d < 3; ++d) {
        if (pbc[d] == 0) {
          double frac_extent = smax[d] - smin[d];
          double cart_extent = frac_extent * thickness[d];
          double needed = cart_extent + 4.0 * rc;
          if (needed > thickness[d]) {
            double scale = needed / thickness[d];
            dp_h[d] *= scale;
            dp_h[d + 3] *= scale;
            dp_h[d + 6] *= scale;
            thickness[d] = needed;
            for (int i = 0; i < number_of_atoms; ++i) {
              dp_position_cpu_[i * 3 + d] /= scale;
            }
            smin[d] /= scale;
            smax[d] /= scale;
          }
          double frac_center = (smin[d] + smax[d]) * 0.5;
          double shift = 0.5 - frac_center;
          for (int i = 0; i < number_of_atoms; ++i) {
            dp_position_cpu_[i * 3 + d] += shift;
          }
        }
      }

      for (int i = 0; i < number_of_atoms; ++i) {
        double sx = dp_position_cpu_[i * 3];
        double sy = dp_position_cpu_[i * 3 + 1];
        double sz = dp_position_cpu_[i * 3 + 2];
        dp_position_cpu_[i * 3] = dp_h[0] * sx + dp_h[1] * sy + dp_h[2] * sz;
        dp_position_cpu_[i * 3 + 1] = dp_h[3] * sx + dp_h[4] * sy + dp_h[5] * sz;
        dp_position_cpu_[i * 3 + 2] = dp_h[6] * sx + dp_h[7] * sy + dp_h[8] * sz;
      }
    }
  }

  if (fallback_box_.size() != 9) {
    fallback_box_.assign(9, 0.0);
  }
  fallback_box_[0] = dp_h[0];
  fallback_box_[1] = dp_h[3];
  fallback_box_[2] = dp_h[6];
  fallback_box_[3] = dp_h[1];
  fallback_box_[4] = dp_h[4];
  fallback_box_[5] = dp_h[7];
  fallback_box_[6] = dp_h[2];
  fallback_box_[7] = dp_h[5];
  fallback_box_[8] = dp_h[8];

  dp_ene_all_.resize(1, 0.0);
  dp_ene_atom_.resize(number_of_atoms, 0.0);
  dp_force_.resize(number_of_atoms * 3, 0.0);
  dp_vir_all_.resize(9, 0.0);
  dp_vir_atom_.resize(number_of_atoms * 9, 0.0);

  deep_pot_.compute(
    dp_ene_all_,
    dp_force_,
    dp_vir_all_,
    dp_ene_atom_,
    dp_vir_atom_,
    dp_position_cpu_,
    type_cpu_,
    fallback_box_);

  grow_gpu(e_f_v_gpu_, static_cast<size_t>(number_of_atoms) * (1 + 3 + 9));
  e_f_v_gpu_.copy_from_host(dp_ene_atom_.data(), number_of_atoms, 0);
  e_f_v_gpu_.copy_from_host(dp_force_.data(), number_of_atoms * 3, number_of_atoms);
  e_f_v_gpu_.copy_from_host(dp_vir_atom_.data(), number_of_atoms * 9, number_of_atoms * 4);

  const double* output = e_f_v_gpu_.data();
  dp_add_results(
    input,
    output,
    output + number_of_atoms,
    output + 4ULL * number_of_atoms,
    ener_unit_cvt_factor_,
    force_unit_cvt_factor_,
    virial_unit_cvt_factor_);
}

std::unique_ptr<Potential> create_dp_potential(const MLIP_Config& config)
{
  return std::make_unique<DP>(config);
}
