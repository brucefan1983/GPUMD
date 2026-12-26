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
------------------------------------------------------------------------------*/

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

REGISTER_MLIP("dp", DP);

DP::DP(const Config& config)
{
  set_dp_coeff();
  initialize_dp(config.require_model(), config.device_id);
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

// Build the compact canonical graph ABI used by compressed DPA4C artifacts.
// The neighbor list is already destination-major (one contiguous row per
// center), so its exclusive offsets are the destination CSR.  This kernel
// writes the uint32 source row, float32 bond vectors, and per-source counts.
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

void DP::compute_gpu_edges(const Frame& frame)
{
  const int N = frame.N;
  Box& box = frame.box;
  const auto& type = frame.type;
  const auto& position_per_atom = frame.position;
  const int grid_size = (N - 1) / BLOCK_SIZE_FORCE + 1;
  grow_gpu(dp_atom_energy_gpu_, static_cast<size_t>(N));
  grow_gpu(dp_force_rowmajor_, static_cast<size_t>(N) * 3);
  grow_gpu(dp_atom_virial_gpu_, static_cast<size_t>(N) * 9);

  if (deep_pot_.uses_canonical_graph_inference()) {
    const auto list = neighbors(frame);
    const auto total =
      thrust::reduce(thrust::device, list.NN, list.NN + N, 0LL, thrust::plus<long long>());
    if (total > INT_MAX / 3)
      PRINT_INPUT_ERROR("DP canonical graph exceeds the index limit.");
    const int nedge = static_cast<int>(total);
    grow_gpu(dp_edge_offset_, static_cast<size_t>(N));
    edge_scan_.run(list.NN, dp_edge_offset_.data(), N, nullptr);

    // Compact canonical ABI (compressed DPA1 / DPA4C and the same family).
    // Single rank, no domain halo: nall == nloc and the halo exchange is null.
    // Source indices stay 32-bit because the neighbor list itself is int.
    // Source CSR positions are int64. Scratch buffers are reused by width:
    //   dp_position_gpu_trans_  int64 atom type
    //   dp_position_gpu_        int64 destination row pointer
    //   e_f_v_gpu_              int64 source row pointer
    //   dp_edge_index_          uint32 source index
    //   dp_edge_vec_            float32 bond vector
    //   source_order_           int64 source order
    //   canonical_coord_        float64 coordinates, only if the model has a
    //                          long-range module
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
        list.NN,
        list.NL,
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

    // A long-range module reads node positions. Its cell argument is the
    // lattice of a fully periodic system, or null for a fully open system.
    // A slab cannot be represented: the edge list would honor the periodic
    // directions while the long-range module would see no lattice.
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
      mlip::pack_positions_aos(N, position_per_atom, canonical_coord_.data());
      d_coord = canonical_coord_.data();
      if (periodic) {
        mlip::pack_box(box, host_box);
        box_ptr = host_box;
      }
    }

    // Per-atom virial is what GPUMD reduces into the stress, so the source
    // CSR is passed whenever the artifact can consume it. The total virial
    // is left null; GPUMD sums the atomic contribution itself.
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
    mlip::pack_positions_aos(N, position_per_atom, dp_position_gpu_trans_.data());
    if (deep_pot_.uses_fp32_edge_vectors()) {
      const auto graph = edges<float>(frame);
      const std::vector<double> no_param;
      deep_pot_.compute_edges_gpu(
        dp_atom_energy_gpu_.data(),
        dp_force_rowmajor_.data(),
        dp_atom_virial_gpu_.data(),
        dp_position_gpu_trans_.data(),
        type.data(),
        graph.edge_index,
        graph.edge_vector,
        N,
        graph.num_edges,
        no_param,
        no_param);
    } else {
      const auto graph = edges<double>(frame);
      deep_pot_.compute_edges_gpu(
        dp_atom_energy_gpu_.data(),
        dp_force_rowmajor_.data(),
        dp_atom_virial_gpu_.data(),
        dp_position_gpu_trans_.data(),
        type.data(),
        graph.edge_index,
        graph.edge_vector,
        N,
        graph.num_edges);
    }
  }
  add_results(
    frame,
    dp_atom_energy_gpu_.data(),
    dp_force_rowmajor_.data(),
    dp_atom_virial_gpu_.data(),
    mlip::Virial::ColumnMajor,
    {ener_unit_cvt_factor_, force_unit_cvt_factor_, virial_unit_cvt_factor_});
}

void DP::evaluate(const Frame& frame)
{
  const int number_of_atoms = frame.N;
  Box& box = frame.box;
  const auto& type = frame.type;
  const auto& position_per_atom = frame.position;

  if (!box.is_small_box(rc + NEIGHBOR_SKIN) && deep_pot_.supports_device_edge_inference()) {
    compute_gpu_edges(frame);
    return;
  }

  invalidate_neighbors();
  // Always use DeePMD's internal neighbor list construction (bypass path).
  // This avoids ghost atom construction which causes force inconsistency
  // for message-passing networks on both bulk and slab systems.
  //
  // For non-periodic directions, we inflate the box and center atoms so that
  // DeePMD's internal PBC won't create spurious periodic images in those directions.
  // DeePMD's C++ API only supports box=all-zero (cluster) or box=non-zero (full PBC).
  // We choose the latter and ensure non-periodic directions have sufficient vacuum.
  {
    mlip::pack_positions_aos_host(
      number_of_atoms, position_per_atom, dp_position_cpu_, dp_position_gpu_trans_);

    // Copy types to CPU (type is const, so use gpuMemcpy directly)
    type_cpu_.resize(number_of_atoms);
    CHECK(gpuMemcpy(
      type_cpu_.data(), type.data(), sizeof(int) * number_of_atoms, gpuMemcpyDeviceToHost));

    // Build the box for DeePMD, handling non-periodic directions.
    // For non-periodic directions, inflate box vectors so that the effective
    // thickness in that direction >= atom_extent + 4*rc, preventing DeePMD
    // from finding periodic-image neighbors across the free boundary.
    // We also shift atoms to be centered in the inflated box.
    //
    // Box matrix layout in GPUMD (column-major lattice vectors):
    //   a = (cpu_h[0], cpu_h[3], cpu_h[6])  -- 1st lattice vector
    //   b = (cpu_h[1], cpu_h[4], cpu_h[7])  -- 2nd lattice vector
    //   c = (cpu_h[2], cpu_h[5], cpu_h[8])  -- 3rd lattice vector
    // Thickness of direction d = Volume / Area(d).

    double dp_h[9]; // local copy of box matrix for DeePMD
    for (int i = 0; i < 9; ++i)
      dp_h[i] = box.cpu_h[i];

    if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
      if (box.is_orthogonal) {
        // Orthogonal box: use simple Cartesian shift approach.
        // pbc_x/y/z directly maps to Cartesian x/y/z axes for orthogonal boxes.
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

        // Apply shifts only to non-periodic directions
        for (int i = 0; i < number_of_atoms; ++i) {
          dp_position_cpu_[i * 3] += shift_x;
          dp_position_cpu_[i * 3 + 1] += shift_y;
          dp_position_cpu_[i * 3 + 2] += shift_z;
        }
      } else {
        // Triclinic box: use fractional coordinate approach.
        // pbc_x/y/z maps to lattice vector a/b/c directions, not Cartesian axes.
        // We must work in fractional space to correctly inflate the right direction.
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

        // Convert back to Cartesian using (possibly inflated) dp_h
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

    // Construct dp_box in DeePMD row-major format from (possibly inflated) dp_h
    // DeePMD box layout: row0=a, row1=b, row2=c (each as x,y,z)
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

    // Allocate output buffers
    dp_ene_all_.resize(1, 0.0);
    dp_ene_atom_.resize(number_of_atoms, 0.0);
    dp_force_.resize(number_of_atoms * 3, 0.0);
    dp_vir_all_.resize(9, 0.0);
    dp_vir_atom_.resize(number_of_atoms * 9, 0.0);

    // Call DeePMD compute WITHOUT neighbor list — DeePMD handles PBC internally
    deep_pot_.compute(
      dp_ene_all_,
      dp_force_,
      dp_vir_all_,
      dp_ene_atom_,
      dp_vir_atom_,
      dp_position_cpu_,
      type_cpu_,
      fallback_box_);

    // Copy results to GPU. The 13*N packed buffer is allocated on first use.
    // Memory layout of e_f_v_gpu_: e1..eN, fx1,fy1,fz1,...fxN,fyN,fzN, vxx1...
    grow_gpu(e_f_v_gpu_, static_cast<size_t>(number_of_atoms) * (1 + 3 + 9));
    e_f_v_gpu_.copy_from_host(dp_ene_atom_.data(), number_of_atoms, 0);
    e_f_v_gpu_.copy_from_host(dp_force_.data(), number_of_atoms * 3, number_of_atoms);
    e_f_v_gpu_.copy_from_host(dp_vir_atom_.data(), number_of_atoms * 9, number_of_atoms * 4);

    const double* output = e_f_v_gpu_.data();
    add_results(
      frame,
      output,
      output + number_of_atoms,
      output + 4ULL * number_of_atoms,
      mlip::Virial::ColumnMajor,
      {ener_unit_cvt_factor_, force_unit_cvt_factor_, virial_unit_cvt_factor_});
  }
}
