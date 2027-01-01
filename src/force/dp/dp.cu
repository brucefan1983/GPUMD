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
  Ke Xu: Initial DP support and periodic-image force corrections.
  Hekai Bu: DP interface rewrite with ghost-atom handling.
  Ming-Yu Guo: PyTorch models, GPU edge inference, and triclinic-cell support.
  Ming-Yu Guo: Canonical-graph buffers and removal of the unused ghost-atom path.
  Ming-Yu Guo: Reuse DP device buffers across force evaluations.
  Ming-Yu Guo: Share the FP32 and FP64 edge-list kernels.
  Ming-Yu Guo: Reject partial periodicity for long-range DP models.
------------------------------------------------------------------------------*/

#ifdef USE_DEEPMD
#include "dp.cuh"
#include "force/neighbor.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#define BLOCK_SIZE_FORCE 128
#define MAX_NEIGH_NUM_DP 512

DP::DP(const char* filename_dp, int num_atoms)
{
  set_dp_coeff();

  initialize_dp(filename_dp);

  dp_neighbor_.initialize(rc, num_atoms, MAX_NEIGH_NUM_DP);
  dp_NN_local_.resize(num_atoms);
  dp_NL_local_.resize(dp_neighbor_.NL.size());
  type_cpu_.resize(num_atoms);
}

void DP::initialize_dp(const char* filename_dp)
{
  int num_gpus;
  CHECK(gpuGetDeviceCount(&num_gpus));
  printf("\nInitialize deep potential by the file: %s and %d gpu(s).\n\n", filename_dp, num_gpus);
  deep_pot_.init(filename_dp, 0);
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

DP::~DP(void) {}

void DP::set_dp_coeff(void)
{
  ener_unit_cvt_factor_ = 1;
  dist_unit_cvt_factor_ = 1;
  force_unit_cvt_factor_ = ener_unit_cvt_factor_ / dist_unit_cvt_factor_;
  virial_unit_cvt_factor_ = 1;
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

static __global__ void dp_position_transpose(const double* position, double* position_trans, int N)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    position_trans[n1 * 3] = position[n1];
    position_trans[n1 * 3 + 1] = position[n1 + N];
    position_trans[n1 * 3 + 2] = position[n1 + 2 * N];
  }
}

static __global__ void transpose_and_update_unit_no_ghost(
  const double* e_f_v_in,
  double* e_out,
  double* f_out,
  double* v_out,
  double e_factor,
  double f_factor,
  double v_factor,
  const int N)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int f_in_offset = N;
    const int v_in_offset = N * 4;
    e_out[n1] = e_f_v_in[n1] * e_factor;

    double fx = e_f_v_in[f_in_offset + n1 * 3];
    double fy = e_f_v_in[f_in_offset + n1 * 3 + 1];
    double fz = e_f_v_in[f_in_offset + n1 * 3 + 2];

    f_out[n1] = fx * f_factor;
    f_out[n1 + N] = fy * f_factor;
    f_out[n1 + N * 2] = fz * f_factor;

    double vxx = e_f_v_in[v_in_offset + n1 * 9] * v_factor;
    double vyy = e_f_v_in[v_in_offset + n1 * 9 + 4] * v_factor;
    double vzz = e_f_v_in[v_in_offset + n1 * 9 + 8] * v_factor;
    double vxy = e_f_v_in[v_in_offset + n1 * 9 + 3] * v_factor;
    double vxz = e_f_v_in[v_in_offset + n1 * 9 + 6] * v_factor;
    double vyz = e_f_v_in[v_in_offset + n1 * 9 + 7] * v_factor;
    double vyx = e_f_v_in[v_in_offset + n1 * 9 + 1] * v_factor;
    double vzx = e_f_v_in[v_in_offset + n1 * 9 + 2] * v_factor;
    double vzy = e_f_v_in[v_in_offset + n1 * 9 + 5] * v_factor;

    v_out[n1] = vxx;
    v_out[n1 + N] = vyy;
    v_out[n1 + N * 2] = vzz;
    v_out[n1 + N * 3] = vxy;
    v_out[n1 + N * 4] = vxz;
    v_out[n1 + N * 5] = vyz;
    v_out[n1 + N * 6] = vyx;
    v_out[n1 + N * 7] = vzx;
    v_out[n1 + N * 8] = vzy;
  }
}

static __global__ void dp_compact_duplicate_neighbors(const int N, const int nloc, int* NN, int* NL)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < nloc) {
    const int count = NN[n1];
    int count_unique = 0;
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[static_cast<size_t>(c) * N + n1];
      bool duplicate = false;
      for (int u = 0; u < count_unique; ++u) {
        if (NL[static_cast<size_t>(u) * N + n1] == n2) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) {
        NL[static_cast<size_t>(count_unique++) * N + n1] = n2;
      }
    }
    NN[n1] = count_unique;
  }
}

template <typename Vec>
static __global__ void dp_fill_edges(
  const int N,
  const int nloc,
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
  if (n1 < nloc) {
    const int count = NN[n1];
    const int base = edge_offset[n1];
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[c * N + n1];
      double x12 = x[n2] - x1;
      double y12 = y[n2] - y1;
      double z12 = z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      const int e = base + c;
      edge_index[e] = n2;
      edge_index[nedge + e] = n1;
      edge_vec[e * 3] = static_cast<Vec>(x12);
      edge_vec[e * 3 + 1] = static_cast<Vec>(y12);
      edge_vec[e * 3 + 2] = static_cast<Vec>(z12);
    }
  }
}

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

static __global__ void dp_scatter_outputs(
  const int nloc,
  const double* __restrict__ atom_energy,
  const double* __restrict__ force_rm,
  const double* __restrict__ atom_virial,
  const double e_factor,
  const double f_factor,
  const double v_factor,
  double* potential,
  double* force,
  double* virial)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < nloc) {
    potential[n1] = atom_energy[n1] * e_factor;

    force[n1] = force_rm[n1 * 3] * f_factor;
    force[n1 + nloc] = force_rm[n1 * 3 + 1] * f_factor;
    force[n1 + nloc * 2] = force_rm[n1 * 3 + 2] * f_factor;

    const double* v = atom_virial + n1 * 9;
    virial[n1] = v[0] * v_factor;
    virial[n1 + nloc] = v[4] * v_factor;
    virial[n1 + nloc * 2] = v[8] * v_factor;
    virial[n1 + nloc * 3] = v[3] * v_factor;
    virial[n1 + nloc * 4] = v[6] * v_factor;
    virial[n1 + nloc * 5] = v[7] * v_factor;
    virial[n1 + nloc * 6] = v[1] * v_factor;
    virial[n1 + nloc * 7] = v[2] * v_factor;
    virial[n1 + nloc * 8] = v[5] * v_factor;
  }
}

}

void DP::compute_gpu_edges(const Force_Input& input)
{
  const int N = input.number_of_atoms;
  auto& box = input.box;
  const auto& position_per_atom = input.position;
  const int grid_size = (N - 1) / BLOCK_SIZE_FORCE + 1;

  dp_neighbor_.find_neighbor_global(N, rc, box, position_per_atom);
  dp_neighbor_.find_local_neighbor_from_global(
    N, rc, box, position_per_atom, dp_NN_local_, dp_NL_local_);

  int num_bins[3];
  box.get_num_bins(0.5 * (rc + NEIGHBOR_SKIN), num_bins);
  const bool wrapped_cells_alias = (box.pbc_x && num_bins[0] < 5) ||
                                   (box.pbc_y && num_bins[1] < 5) || (box.pbc_z && num_bins[2] < 5);
  if (wrapped_cells_alias) {
    dp_compact_duplicate_neighbors<<<grid_size, BLOCK_SIZE_FORCE>>>(
      N, N, dp_NN_local_.data(), dp_NL_local_.data());
    GPU_CHECK_KERNEL
  }

  grow_gpu(dp_edge_offset_, static_cast<size_t>(N));
  edge_scan_.run(dp_NN_local_.data(), dp_edge_offset_.data(), N, nullptr);
  const int nedge = thrust::reduce(
    thrust::device, dp_NN_local_.data(), dp_NN_local_.data() + N, 0, thrust::plus<int>());

  grow_gpu(dp_atom_energy_gpu_, static_cast<size_t>(N));
  grow_gpu(dp_force_rowmajor_, static_cast<size_t>(N) * 3);
  grow_gpu(dp_atom_virial_gpu_, static_cast<size_t>(N) * 9);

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
    float* edge_vec = reinterpret_cast<float*>(dp_edge_vec_.data());

    dp_prepare_canonical_nodes<<<grid_size, BLOCK_SIZE_FORCE>>>(
      N, nedge, input.type.data(), dp_edge_offset_.data(), model_type, destination_row_ptr);
    GPU_CHECK_KERNEL
    CHECK(gpuMemset(source_count_.data(), 0, sizeof(int) * N));
    if (nedge > 0) {
      dp_fill_canonical_edges<<<grid_size, BLOCK_SIZE_FORCE>>>(
        N,
        dp_NN_local_.data(),
        dp_NL_local_.data(),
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
      dp_position_transpose<<<grid_size, BLOCK_SIZE_FORCE>>>(
        position_per_atom.data(), canonical_coord_.data(), N);
      GPU_CHECK_KERNEL
      d_coord = canonical_coord_.data();
      if (periodic) {
        host_box[0] = box.cpu_h[0];
        host_box[1] = box.cpu_h[3];
        host_box[2] = box.cpu_h[6];
        host_box[3] = box.cpu_h[1];
        host_box[4] = box.cpu_h[4];
        host_box[5] = box.cpu_h[7];
        host_box[6] = box.cpu_h[2];
        host_box[7] = box.cpu_h[5];
        host_box[8] = box.cpu_h[8];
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
    dp_position_transpose<<<grid_size, BLOCK_SIZE_FORCE>>>(
      position_per_atom.data(), dp_position_gpu_trans_.data(), N);
    GPU_CHECK_KERNEL
    const bool edge_fp32 = deep_pot_.uses_fp32_edge_vectors();
    if (nedge > 0) {
      grow_gpu(dp_edge_index_, static_cast<size_t>(2 * nedge));
      grow_gpu(dp_edge_vec_, static_cast<size_t>(3 * nedge));
      if (edge_fp32) {
        dp_fill_edges<float><<<grid_size, BLOCK_SIZE_FORCE>>>(
          N,
          N,
          dp_NN_local_.data(),
          dp_NL_local_.data(),
          dp_edge_offset_.data(),
          position_per_atom.data(),
          position_per_atom.data() + N,
          position_per_atom.data() + N * 2,
          box,
          nedge,
          dp_edge_index_.data(),
          reinterpret_cast<float*>(dp_edge_vec_.data()));
      } else {
        dp_fill_edges<double><<<grid_size, BLOCK_SIZE_FORCE>>>(
          N,
          N,
          dp_NN_local_.data(),
          dp_NL_local_.data(),
          dp_edge_offset_.data(),
          position_per_atom.data(),
          position_per_atom.data() + N,
          position_per_atom.data() + N * 2,
          box,
          nedge,
          dp_edge_index_.data(),
          dp_edge_vec_.data());
      }
      GPU_CHECK_KERNEL
    }
    if (edge_fp32) {
      const std::vector<double> no_param;
      deep_pot_.compute_edges_gpu(
        dp_atom_energy_gpu_.data(),
        dp_force_rowmajor_.data(),
        dp_atom_virial_gpu_.data(),
        dp_position_gpu_trans_.data(),
        input.type.data(),
        dp_edge_index_.data(),
        nedge > 0 ? reinterpret_cast<const float*>(dp_edge_vec_.data()) : nullptr,
        N,
        nedge,
        no_param,
        no_param);
    } else {
      deep_pot_.compute_edges_gpu(
        dp_atom_energy_gpu_.data(),
        dp_force_rowmajor_.data(),
        dp_atom_virial_gpu_.data(),
        dp_position_gpu_trans_.data(),
        input.type.data(),
        dp_edge_index_.data(),
        dp_edge_vec_.data(),
        N,
        nedge);
    }
  }

  dp_scatter_outputs<<<grid_size, BLOCK_SIZE_FORCE>>>(
    N,
    dp_atom_energy_gpu_.data(),
    dp_force_rowmajor_.data(),
    dp_atom_virial_gpu_.data(),
    ener_unit_cvt_factor_,
    force_unit_cvt_factor_,
    virial_unit_cvt_factor_,
    input.potential.data(),
    input.force.data(),
    input.virial.data());
  GPU_CHECK_KERNEL
}

void DP::compute(const Force_Input& input)
{
  const int number_of_atoms = input.number_of_atoms;
  const auto& box = input.box;
  if (number_of_atoms <= 0)
    return;
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;

  if (!box.is_small_box(rc + NEIGHBOR_SKIN) && deep_pot_.supports_device_edge_inference()) {
    compute_gpu_edges(input);
    return;
  }

  dp_neighbor_.invalidate();
  {
    grow_gpu(dp_position_gpu_trans_, static_cast<size_t>(number_of_atoms) * 3);
    dp_position_transpose<<<grid_size, BLOCK_SIZE_FORCE>>>(
      input.position.data(), dp_position_gpu_trans_.data(), number_of_atoms);
    GPU_CHECK_KERNEL
    dp_position_cpu_.resize(static_cast<size_t>(number_of_atoms) * 3);
    CHECK(gpuMemcpy(
      dp_position_cpu_.data(),
      dp_position_gpu_trans_.data(),
      sizeof(double) * static_cast<size_t>(number_of_atoms) * 3,
      gpuMemcpyDeviceToHost));

    type_cpu_.resize(number_of_atoms);
    CHECK(gpuMemcpy(
      type_cpu_.data(), input.type.data(), sizeof(int) * number_of_atoms, gpuMemcpyDeviceToHost));

    double dp_h[9];
    for (int i = 0; i < 9; ++i)
      dp_h[i] = box.cpu_h[i];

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

    transpose_and_update_unit_no_ghost<<<grid_size, BLOCK_SIZE_FORCE>>>(
      e_f_v_gpu_.data(),
      input.potential.data(),
      input.force.data(),
      input.virial.data(),
      ener_unit_cvt_factor_,
      force_unit_cvt_factor_,
      virial_unit_cvt_factor_,
      number_of_atoms);
    GPU_CHECK_KERNEL

    return;
  }
}
#endif
