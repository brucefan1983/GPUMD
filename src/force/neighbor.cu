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
neighbor list.

Major contributors:
  Zheyong Fan: Initial implementation.
  Hekai Bu: Separate intralayer and interlayer neighbors.
  Yixin Deng: Fixed integer overflow in neighbor-list indexing and allocation.
------------------------------------------------------------------------------*/

#include "neighbor.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

void report_neighbor_error(const char* message)
{
  CHECK(gpuDeviceSynchronize());
  PRINT_INPUT_ERROR(message);
}

static void check_neighbor_array_sizes(
  const int N,
  const GPU_Vector<double>& position_per_atom,
  const GPU_Vector<int>& NN,
  const GPU_Vector<int>& NL)
{
  const auto number_of_atoms = static_cast<size_t>(N);
  if (
    N <= 0 || position_per_atom.size() != 3 * number_of_atoms || NN.size() != number_of_atoms ||
    NL.size() < number_of_atoms || NL.size() % number_of_atoms != 0 ||
    NL.size() / number_of_atoms > std::numeric_limits<int>::max()) {
    PRINT_INPUT_ERROR("Neighbor position and list arrays must match the current atom count.");
  }
}

int get_neighbor_sort_limit()
{
  int device;
  gpuDeviceProp properties;
  CHECK(gpuGetDevice(&device));
  CHECK(gpuGetDeviceProperties(&properties, device));
  return properties.sharedMemPerBlock / sizeof(int);
}

static int
get_sort_capacity(int N, const GPU_Vector<int>& NN, const GPU_Vector<int>& NL, int sort_limit)
{
  if (
    N <= 0 || NN.size() < static_cast<size_t>(N) || NL.size() < NN.size() ||
    NL.size() % NN.size() != 0) {
    PRINT_INPUT_ERROR("Neighbor arrays must provide the same positive capacity for each atom.");
  }
  const size_t capacity = NL.size() / NN.size();
  if (capacity > static_cast<size_t>(sort_limit)) {
    report_neighbor_error("Neighbor sorting exceeds the shared memory limit.");
  }
  return static_cast<int>(capacity);
}

static __device__ void find_cell_id(
  const Box& box,
  const double x,
  const double y,
  const double z,
  const double rc_inv,
  const int nx,
  const int ny,
  const int nz,
  int& cell_id,
  int* status = nullptr)
{
  int cell_id_x, cell_id_y, cell_id_z;
  find_cell_id(box, x, y, z, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id, status);
}

static __global__ void find_cell_counts(
  const Box box,
  const int N,
  int* cell_count,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  int* status = nullptr)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id, status);
    atomicAdd(&cell_count[cell_id], 1);
  }
}

static __global__ void find_cell_contents(
  const Box box,
  const int N,
  int* cell_count,
  const int* cell_count_sum,
  int* cell_contents,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

static __global__ void gpu_find_neighbor_ON1(
  const Box box,
  const int N,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const float cutoff_square,
  const int capacity,
  int* required_capacity)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  int count = 0;
  if (n1 < N) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
      return;
    }
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      const int cz = get_neighbor_cell_index(cell_id_z, k, nz);
      for (int j = y_begin; j < y_end; ++j) {
        const int cy = get_neighbor_cell_index(cell_id_y, j, ny);
        for (int i = x_begin; i < x_end; ++i) {
          const int cx = get_neighbor_cell_index(cell_id_x, i, nx);
          const int neighbor_cell = (cz * ny + cy) * nx + cx;
          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n1 != n2) {

              float x12 = x[n2] - x1;
              float y12 = y[n2] - y1;
              float z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const float d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (d2 < cutoff_square) {
                if (count < capacity) {
                  NL[static_cast<size_t>(N) * count + n1] = n2;
                }
                ++count;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
    if (count > capacity) {
      atomicMax(required_capacity, count);
    }
  }
}

static int prepare_cell_list(
  int N,
  double rc,
  const int* num_bins,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  if (
    N <= 0 || position_per_atom.size() < 3 * static_cast<size_t>(N) ||
    position_per_atom.size() % 3 != 0) {
    PRINT_INPUT_ERROR("Cell lists require three coordinates per atom.");
  }
  if (!(rc > 0.0) || !std::isfinite(rc) || !std::isfinite(1.0 / rc)) {
    PRINT_INPUT_ERROR("Cell width and its inverse must be finite and positive.");
  }
  int cells = 1;
  for (int d = 0; d < 3; ++d) {
    if (num_bins[d] <= 0 || num_bins[d] > std::numeric_limits<int>::max() / cells) {
      PRINT_INPUT_ERROR("The number of cells must be positive and fit in an int.");
    }
    cells *= num_bins[d];
  }
  if (cell_count.size() < static_cast<size_t>(cells)) {
    cell_count.resize(cells);
  }
  if (cell_count_sum.size() < static_cast<size_t>(cells)) {
    cell_count_sum.resize(cells);
  }
  if (cell_contents.size() < static_cast<size_t>(N)) {
    cell_contents.resize(N);
  }
  return cells;
}

void find_cell_list(
  const int N,
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  int* status)
{
  const int N_cells = prepare_cell_list(
    N, rc, num_bins, position_per_atom, cell_count, cell_count_sum, cell_contents);
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = y + N;
  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));
  CHECK(gpuMemset(cell_count_sum.data(), 0, sizeof(int) * N_cells));
  CHECK(gpuMemset(cell_contents.data(), 0, sizeof(int) * N));

  find_cell_counts<<<grid_size, block_size>>>(
    box,
    N,
    cell_count.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv,
    status ? status : cell_contents.data());
  GPU_CHECK_KERNEL
  if (!status) {
    int invalid;
    cell_contents.copy_to_host(&invalid, 1);
    if (invalid) {
      report_neighbor_error("Non-finite position in cell list.");
    }
  }

  scan.run(cell_count.data(), cell_count_sum.data(), N_cells, nullptr);

  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));

  find_cell_contents<<<grid_size, block_size>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}

void find_cell_list(
  gpuStream_t& stream,
  const double rc,
  const int* num_bins,
  Box& box,
  const int N,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  const int N_cells = prepare_cell_list(
    N, rc, num_bins, position_per_atom, cell_count, cell_count_sum, cell_contents);
  const size_t offset = position_per_atom.size() / 3;
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + offset;
  const double* z = y + offset;
  cell_count.fill_async(0, stream);
  cell_count_sum.fill_async(0, stream);
  cell_contents.fill_async(0, stream);
  find_cell_counts<<<grid_size, block_size, 0, stream>>>(
    box, N, cell_count.data(), x, y, z, num_bins[0], num_bins[1], num_bins[2], rc_inv);
  GPU_CHECK_KERNEL

  scan.run(cell_count.data(), cell_count_sum.data(), N_cells, stream);

  cell_count.fill_async(0, stream);
  find_cell_contents<<<grid_size, block_size, 0, stream>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}

static void
get_buffered_neighbor_bounds(double rc, double& cell_width, float& exclusive_cutoff_square)
{
  cell_width = 0.5 * std::nextafter(static_cast<float>(rc), INFINITY);
  exclusive_cutoff_square = std::nextafter(static_cast<float>(rc * rc), INFINITY);
}

void find_neighbor(
  const int N,
  double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  int* required_capacity,
  bool include_cutoff)
{
  const int max_slots = get_neighbor_sort_limit();
  int MN = get_sort_capacity(N, NN, NL, max_slots);
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  float exclusive_cutoff_square = rc * rc;
  double rc_cell_list = 0.5 * rc;
  if (include_cutoff) {
    get_buffered_neighbor_bounds(rc, rc_cell_list, exclusive_cutoff_square);
  }
  const double rc_inv_cell_list = 1.0 / rc_cell_list;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  GPU_Vector<int> fixed_status;
  if (!required_capacity) {
    fixed_status.resize(1);
  }
  int* required = required_capacity ? required_capacity : fixed_status.data();
  CHECK(gpuMemset(required, 0, sizeof(int)));
  find_cell_list(
    N,
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents,
    required);

  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = y + N;

  for (int pass = 0; pass < 2; ++pass) {
    gpu_find_neighbor_ON1<<<grid_size, block_size>>>(
      box,
      N,
      cell_count.data(),
      cell_count_sum.data(),
      cell_contents.data(),
      NN.data(),
      NL.data(),
      x,
      y,
      z,
      num_bins[0],
      num_bins[1],
      num_bins[2],
      rc_inv_cell_list,
      exclusive_cutoff_square,
      MN,
      required);
    GPU_CHECK_KERNEL

    int max_neighbors;
    CHECK(gpuMemcpy(&max_neighbors, required, sizeof(int), gpuMemcpyDeviceToHost));

    if (max_neighbors <= MN) {
      break;
    }

    if (max_neighbors == INT_MAX) {
      report_neighbor_error("Non-finite position in cell list.");
    }
    if (!required_capacity || pass != 0) {
      report_neighbor_error("The number of neighbors exceeds the list capacity.");
    }
    if (max_neighbors > max_slots) {
      report_neighbor_error("Neighbor sorting exceeds the shared memory limit.");
    }

    MN = std::min(max_slots, max_neighbors + max_neighbors / 10);
    NL.resize(NN.size() * MN);
    CHECK(gpuMemset(required, 0, sizeof(int)));
  }

  gpu_sort_neighbor_list<<<N, std::min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

// For ILP, the neighbor could not contain atoms in the same layer
static __global__ void gpu_find_neighbor_ON1_ilp(
  const Box box,
  const int N,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  int* big_ilp_NN,
  int* big_ilp_NL,
  const int* group_label,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square,
  const double big_ilp_cutoff_square,
  const int capacity,
  const int big_ilp_capacity)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  int count = 0;
  int ilp_count = 0;
  if (n1 < N) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      const int cz = get_neighbor_cell_index(cell_id_z, k, nz);
      for (int j = y_begin; j < y_end; ++j) {
        const int cy = get_neighbor_cell_index(cell_id_y, j, ny);
        for (int i = x_begin; i < x_end; ++i) {
          const int cx = get_neighbor_cell_index(cell_id_x, i, nx);
          const int neighbor_cell = (cz * ny + cy) * nx + cx;
          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            // neighbors in different layers
            if (n1 != n2) {

              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;

              bool different_layer = group_label[n1] != group_label[n2];
              if (different_layer && d2 < cutoff_square) {
                GPU_CHECK_NEIGHBOR(count, capacity);
                NL[static_cast<size_t>(N) * count++ + n1] = n2;
              } else if (!different_layer && d2 < big_ilp_cutoff_square) {
                GPU_CHECK_NEIGHBOR(ilp_count, big_ilp_capacity);
                big_ilp_NL[static_cast<size_t>(N) * ilp_count++ + n1] = n2;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
    big_ilp_NN[n1] = ilp_count;
  }
}

void find_neighbor_ilp(
  const int N,
  double rc,
  double big_ilp_cutoff_square,
  Box& box,
  const int* group_label,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  GPU_Vector<int>& big_ilp_NN,
  GPU_Vector<int>& big_ilp_NL)
{
  const int max_slots = get_neighbor_sort_limit();
  const int MN = get_sort_capacity(N, NN, NL, max_slots);
  const int big_ilp_MN = get_sort_capacity(N, big_ilp_NN, big_ilp_NL, max_slots);
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    N,
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents);

  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = y + N;

  gpu_find_neighbor_ON1_ilp<<<grid_size, block_size>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    big_ilp_NN.data(),
    big_ilp_NL.data(),
    group_label,
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc,
    big_ilp_cutoff_square,
    MN,
    big_ilp_MN);
  GPU_CHECK_KERNEL

  gpu_sort_neighbor_list<<<N, std::min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL

  gpu_sort_neighbor_list<<<N, std::min(1024, big_ilp_MN), big_ilp_MN * sizeof(int)>>>(
    N, big_ilp_NN.data(), big_ilp_NL.data());
  GPU_CHECK_KERNEL
}

static __global__ void gpu_find_neighbor_ON1_SW(
  const Box box,
  const int N,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const int* group_label,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square,
  const int capacity)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  int count = 0;
  if (n1 < N) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      const int cz = get_neighbor_cell_index(cell_id_z, k, nz);
      for (int j = y_begin; j < y_end; ++j) {
        const int cy = get_neighbor_cell_index(cell_id_y, j, ny);
        for (int i = x_begin; i < x_end; ++i) {
          const int cx = get_neighbor_cell_index(cell_id_x, i, nx);
          const int neighbor_cell = (cz * ny + cy) * nx + cx;
          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n1 != n2) {

              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (d2 < cutoff_square && group_label[n1] == group_label[n2]) {
                GPU_CHECK_NEIGHBOR(count, capacity);
                NL[static_cast<size_t>(N) * count++ + n1] = n2;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
  }
}

void find_neighbor_SW(
  const int N,
  double rc,
  Box& box,
  const int* group_label,
  const GPU_Vector<double>& position_per_atom,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  const int MN = get_sort_capacity(N, NN, NL, get_neighbor_sort_limit());
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    N,
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents);

  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = y + N;

  gpu_find_neighbor_ON1_SW<<<grid_size, block_size>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    group_label,
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc,
    MN);
  GPU_CHECK_KERNEL

  gpu_sort_neighbor_list<<<N, std::min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

namespace
{

struct BoxDeformation {
  double matrix[9];

  double displacement_limit(const Box& box, const Box& reference, double radius, double skin)
  {
    double distortion_squared = 0.0;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        double value = 0.0;
        for (int k = 0; k < 3; ++k) {
          value += (box.cpu_h[row * 3 + k] - reference.cpu_h[row * 3 + k]) *
                   reference.cpu_h[9 + k * 3 + col];
        }
        matrix[row * 3 + col] = value;
        distortion_squared += value * value;
      }
    }
    return 0.5 * (skin - radius * std::sqrt(distortion_squared));
  }

  __device__ void subtract(double x, double y, double z, double& dx, double& dy, double& dz) const
  {
    dx -= matrix[0] * x + matrix[1] * y + matrix[2] * z;
    dy -= matrix[3] * x + matrix[4] * y + matrix[5] * z;
    dz -= matrix[6] * x + matrix[7] * y + matrix[8] * z;
  }
};

template <bool deformed>
__global__ void gpu_check_atom_distance(
  const Box box,
  int N,
  double d2,
  const BoxDeformation deformation,
  const double* x_old,
  const double* y_old,
  const double* z_old,
  const double* x_new,
  const double* y_new,
  const double* z_new,
  int* g_sum)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int n = bid * blockDim.x + tid;
  __shared__ int s_sum[128];
  s_sum[tid] = 0;
  if (n < N) {
    if (deformed) {
      double dx = x_new[n] - x_old[n];
      double dy = y_new[n] - y_old[n];
      double dz = z_new[n] - z_old[n];
      deformation.subtract(x_old[n], y_old[n], z_old[n], dx, dy, dz);
      apply_mic(box, dx, dy, dz);
      s_sum[tid] = !(dx * dx + dy * dy + dz * dz < d2);
    } else {
      float dx = x_new[n] - x_old[n];
      float dy = y_new[n] - y_old[n];
      float dz = z_new[n] - z_old[n];
      apply_mic(box, dx, dy, dz);
      s_sum[tid] = !(dx * dx + dy * dy + dz * dz < d2);
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_sum[tid] += s_sum[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(g_sum, s_sum[0]);
  }
}

__device__ int static_s2[1];

__global__ void gpu_update_xyz0(
  int N, const double* x, const double* y, const double* z, double* x0, double* y0, double* z0)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    x0[n] = x[n];
    y0[n] = y[n];
    z0[n] = z[n];
  }
}

__global__ void gpu_find_local_neighbor_from_global(
  const int N,
  const Box box,
  const float rc_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN_local,
  int* g_NL_local)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];

  int count_local = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[static_cast<size_t>(N) * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;

    if (d12_square >= rc_square) {
      continue;
    }
    g_NL_local[static_cast<size_t>(N) * count_local++ + n1] = n2;
  }

  g_NN_local[n1] = count_local;
}

} // namespace

int Neighbor::check_atom_distance(
  const int N, const double rc, const Box& box, const double* x, const double* y, const double* z)
{
  const bool deformed = !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
  BoxDeformation deformation{};
  double displacement = 0.5 * skin_;
  if (deformed) {
    displacement = deformation.displacement_limit(box, box_at_build_, rc + skin_, skin_);
    if (!(displacement > 0.0)) {
      return 1;
    }
  }
  const double d2 = displacement * displacement;
  int* gpu_s2;
  CHECK(gpuGetSymbolAddress((void**)&gpu_s2, static_s2));
  int cpu_s2[1] = {0};
  CHECK(gpuMemcpy(gpu_s2, cpu_s2, sizeof(int), gpuMemcpyHostToDevice));
  if (deformed) {
    gpu_check_atom_distance<true><<<(N - 1) / 128 + 1, 128>>>(
      box, N, d2, deformation, x0_.data(), y0_.data(), z0_.data(), x, y, z, gpu_s2);
  } else {
    gpu_check_atom_distance<false><<<(N - 1) / 128 + 1, 128>>>(
      box, N, d2, deformation, x0_.data(), y0_.data(), z0_.data(), x, y, z, gpu_s2);
  }
  GPU_CHECK_KERNEL
  CHECK(gpuMemcpy(cpu_s2, gpu_s2, sizeof(int), gpuMemcpyDeviceToHost));
  return cpu_s2[0];
}

void Neighbor::find_neighbor_global(
  const int N,
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  int* required_capacity)
{
  check_neighbor_array_sizes(N, position_per_atom, NN, NL);
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = y + N;

  if (x0_.size() != static_cast<size_t>(N)) {
    invalidate();
    x0_.resize(N);
    y0_.resize(N);
    z0_.resize(N);
  }

  if (
    !valid_ || rc != cutoff_at_build_ || box.pbc_x != box_at_build_.pbc_x ||
    box.pbc_y != box_at_build_.pbc_y || box.pbc_z != box_at_build_.pbc_z ||
    check_atom_distance(N, rc, box, x, y, z)) {
    find_neighbor(
      N,
      rc + skin_,
      box,
      position_per_atom,
      cell_scan_,
      cell_count_,
      cell_count_sum_,
      cell_contents_,
      NN,
      NL,
      required_capacity,
      true);

    gpu_update_xyz0<<<(N - 1) / 128 + 1, 128>>>(N, x, y, z, x0_.data(), y0_.data(), z0_.data());
    GPU_CHECK_KERNEL
    box_at_build_ = box;
    cutoff_at_build_ = rc;
    valid_ = true;
  }
}

void Neighbor::find_local_neighbor_from_global(
  const int N,
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local)
{
  check_neighbor_array_sizes(N, position_per_atom, NN, NL);
  check_neighbor_array_sizes(N, position_per_atom, NN_local, NL_local);
  if (NL_local.size() < NL.size()) {
    report_neighbor_error("Local neighbor storage is smaller than the candidate list.");
  }
  gpu_find_local_neighbor_from_global<<<(N - 1) / 128 + 1, 128>>>(
    N,
    box,
    rc * rc,
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + 2 * static_cast<size_t>(N),
    NN.data(),
    NL.data(),
    NN_local.data(),
    NL_local.data());
  GPU_CHECK_KERNEL
}

void Neighbor::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  invalidate();
  if (!(rc > 0.0) || !std::isfinite(rc) || num_atoms <= 0 || num_neighbors < 0) {
    PRINT_INPUT_ERROR(
      "Neighbor lists require a positive cutoff and atom count and a nonnegative capacity.");
  }
  int MN = 0;
  if (num_neighbors > 0) {
    const double rc_plus_skin = rc + skin_;
    const double capacity =
      floor(num_neighbors * rc_plus_skin * rc_plus_skin * rc_plus_skin / (rc * rc * rc));
    if (!std::isfinite(capacity) || capacity < 1.0 || capacity > get_neighbor_sort_limit()) {
      report_neighbor_error("Neighbor sorting exceeds the shared memory limit.");
    }
    MN = static_cast<int>(capacity);
  }
  NN.resize(num_atoms);
  NL.resize(static_cast<size_t>(num_atoms) * MN);
  cell_count_.resize(num_atoms);
  cell_count_sum_.resize(num_atoms);
  cell_contents_.resize(num_atoms);
}

double Neighbor::get_skin() const { return skin_; }

void NeighborManager::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  neighbor_.initialize(rc, num_atoms, num_neighbors);
  required_capacity_.resize(1);
  rc_ = rc;
  initialized_ = true;
}

void NeighborManager::initialize_auto(const double rc, const int num_atoms)
{
  initialize(rc, num_atoms, 0);
  neighbor_.NL.resize(num_atoms);
}

void NeighborManager::update(const int N, Box& box, const GPU_Vector<double>& position_per_atom)
{
  neighbor_.find_neighbor_global(N, rc_, box, position_per_atom, required_capacity_.data());
}

const GPU_Vector<int>& NeighborManager::get_candidate_NN() const { return neighbor_.NN; }

const GPU_Vector<int>& NeighborManager::get_candidate_NL() const { return neighbor_.NL; }

void NeighborManager::find_local_neighbor(
  const int N,
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local)
{
  check_cutoff(rc);
  neighbor_.find_local_neighbor_from_global(N, rc, box, position_per_atom, NN_local, NL_local);
}

void NeighborManager::check_cutoff(const double requested_cutoff) const
{
  if (!initialized_) {
    PRINT_INPUT_ERROR("Neighbor manager has not been initialized.");
  }
  if (requested_cutoff > rc_) {
    PRINT_INPUT_ERROR("Requested neighbor cutoff exceeds the supported candidate cutoff.");
  }
}
