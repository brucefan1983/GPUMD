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
  Zheyong Fan: Initial implementation.
  Hekai Bu: Separate intralayer and interlayer neighbors.
  Yixin Deng: Fixed integer overflow in neighbor-list indexing and allocation.
------------------------------------------------------------------------------*/

#include "neighbor.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

void report_neighbor_error(const char* message)
{
  CHECK(gpuDeviceSynchronize());
  PRINT_INPUT_ERROR(message);
}

void Neighbor_Error::check() const
{
  if (!kind) {
    return;
  }
  CHECK(gpuDeviceSynchronize());
  char message[200];
  if (kind == Missing) {
    snprintf(message, sizeof(message), "Missing reverse angular neighbor for atom %d.", atom);
  } else if (kind == Position) {
    snprintf(message, sizeof(message), "Non-finite position for atom %d.", atom);
  } else if (kind == Tersoff) {
    snprintf(
      message, sizeof(message), "Tersoff numerical overflow for atoms %d and %d.", atom, count);
  } else if (kind == Mesh) {
    snprintf(message, sizeof(message), "Invalid PPPM mesh position for atom %d.", atom);
  } else if (kind == MissingBond) {
    snprintf(
      message,
      sizeof(message),
      "Missing reverse ReaxFF bond between atoms %d and %d.",
      atom,
      count);
  } else if (kind == Radial || kind == Angular || kind == TrialRadial || kind == TrialAngular) {
    snprintf(
      message,
      sizeof(message),
      "%sNEP %s neighbor count for atom %d is %d, exceeding the model limit of %d.",
      kind == TrialRadial || kind == TrialAngular ? "MC trial " : "",
      kind == Radial || kind == TrialRadial ? "radial" : "angular",
      atom,
      count,
      capacity);
  } else {
    const char* name = "Pair";
    if (kind == QEq)
      name = "ReaxFF max_nbrs";
    else if (kind == Bonds)
      name = "ReaxFF max_bonds";
    else if (kind == HBonds)
      name = "ReaxFF max_hbonds";
    else if (kind == Eam)
      name = "EAM/ADP";
    else if (kind == ThreeBody)
      name = "SW/Tersoff";
    snprintf(
      message,
      sizeof(message),
      "%s neighbor count for atom %d is %d, exceeding the limit of %d.",
      name,
      atom,
      count,
      capacity);
  }
  PRINT_INPUT_ERROR(message);
}

static thread_local std::vector<GPU_Pinned_Vector<Neighbor_Error>> host_errors;

void check_neighbor_errors()
{
  for (size_t device = 0; device < host_errors.size(); ++device) {
    auto& error = host_errors[device];
    if (error.size() && error[0].kind) {
      CHECK(gpuSetDevice(static_cast<int>(device)));
      if (host_errors.size() > 1)
        fprintf(stderr, "GPU %zu, local index.\n", device);
      error[0].check();
    }
  }
}

Neighbor_Error* neighbor_error_buffer()
{
  static thread_local std::vector<Neighbor_Error*> device_errors;
  int device;
  CHECK(gpuGetDevice(&device));
  if (device_errors.size() <= size_t(device)) {
    device_errors.resize(device + 1);
    host_errors.resize(device + 1);
    gpu_error_check() = check_neighbor_errors;
  }
  auto& buffer = device_errors[device];
  if (!buffer) {
    auto& error = host_errors[device];
    error.resize(1, gpuHostAllocMapped);
    error.fill({});
    CHECK(gpuHostGetDevicePointer(reinterpret_cast<void**>(&buffer), error.data(), 0));
  }
  return buffer;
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

static int get_neighbor_sort_limit(int device = -1)
{
  if (device < 0) {
    CHECK(gpuGetDevice(&device));
  }
  static thread_local std::vector<int> limits;
  if (limits.size() <= static_cast<size_t>(device))
    limits.resize(device + 1);
  if (!limits[device]) {
    gpuDeviceProp properties;
    CHECK(gpuGetDeviceProperties(&properties, device));
    limits[device] = properties.sharedMemPerBlock / sizeof(int);
  }
  return limits[device];
}

static int check_neighbor_capacity(size_t capacity, int limit)
{
  if (capacity > static_cast<size_t>(limit)) {
    report_neighbor_error("Neighbor sorting exceeds the shared memory limit.");
  }
  return static_cast<int>(capacity);
}

static int grow_neighbor_capacity(int required, int limit)
{
  check_neighbor_capacity(required, limit);
  return required + std::min(required / 10, limit - required);
}

static int
get_sort_capacity(int N, const GPU_Vector<int>& NN, const GPU_Vector<int>& NL, int sort_limit)
{
  if (
    N <= 0 || NN.size() < static_cast<size_t>(N) || NL.size() < NN.size() ||
    NL.size() % NN.size() != 0) {
    PRINT_INPUT_ERROR("Neighbor arrays must provide the same positive capacity for each atom.");
  }
  return check_neighbor_capacity(NL.size() / NN.size(), sort_limit);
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

struct Cell_Batch {
  int atoms;
  int cells;

  __device__ int offset(int n) const { return atoms ? (n / atoms) * cells : 0; }
};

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
  int* status,
  Cell_Batch batch)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id, status);
    atomicAdd(&cell_count[batch.offset(n1) + cell_id], 1);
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
  const double rc_inv,
  Cell_Batch batch)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    cell_id += batch.offset(n1);
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

static __device__ bool inside_neighbor_cutoff(
  const Box& box, double dx, double dy, double dz, double cutoff_square, bool single_precision)
{
  if (single_precision) {
    float x = dx, y = dy, z = dz;
    apply_mic_for_neighbor(box, x, y, z);
    return x * x + y * y + z * z < float(cutoff_square);
  }
  apply_mic(box, dx, dy, dz);
  return dx * dx + dy * dy + dz * dz < cutoff_square;
}

static __global__ void gpu_find_neighbor_ON1(
  const Box box,
  const int num_centers,
  const size_t candidate_stride,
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
  const double cutoff_square,
  const bool single_precision,
  const int capacity,
  int* required_capacity,
  Cell_Batch batch)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  int count = 0;
  if (n1 < num_centers) {
    const int offset = batch.offset(n1);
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

    for (int k = z_begin; k < z_end; ++k) {
      const int cz = get_neighbor_cell_index(cell_id_z, k, nz);
      for (int j = y_begin; j < y_end; ++j) {
        const int cy = get_neighbor_cell_index(cell_id_y, j, ny);
        for (int i = x_begin; i < x_end; ++i) {
          const int cx = get_neighbor_cell_index(cell_id_x, i, nx);
          const int neighbor_cell = offset + (cz * ny + cy) * nx + cx;
          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (
              n1 != n2 &&
              inside_neighbor_cutoff(
                box, x[n2] - x1, y[n2] - y1, z[n2] - z1, cutoff_square, single_precision)) {
              if (count < capacity)
                NL[candidate_stride * count + n1] = n2;
              ++count;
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

static const double* cell_positions(int n, const GPU_Vector<double>& position)
{
  if (position.size() < 3 * static_cast<size_t>(n) || position.size() % 3 != 0)
    PRINT_INPUT_ERROR("Cell lists require three coordinates per atom.");
  return position.data();
}

static int prepare_cell_list(
  int N,
  double rc,
  const int* num_bins,
  size_t position_stride,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  int systems)
{
  if (N <= 0 || position_stride < static_cast<size_t>(N)) {
    PRINT_INPUT_ERROR("Cell lists require three coordinates per atom.");
  }
  if (!(rc > 0.0) || !std::isfinite(rc) || !std::isfinite(1.0 / rc)) {
    PRINT_INPUT_ERROR("Cell width and its inverse must be finite and positive.");
  }
  int cells = systems;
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

static int read_neighbor_status(const int* status, gpuStream_t stream)
{
  int value;
  if (stream) {
    CHECK(gpuMemcpyAsync(&value, status, sizeof(int), gpuMemcpyDeviceToHost, stream));
    CHECK(gpuStreamSynchronize(stream));
  } else {
    CHECK(gpuMemcpy(&value, status, sizeof(int), gpuMemcpyDeviceToHost));
  }
  check_neighbor_errors();
  return value;
}

static void fill_cell_list(
  const int N,
  const size_t position_stride,
  const double rc,
  const int* num_bins,
  const Box& box,
  const double* x,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  int* status,
  gpuStream_t stream,
  int N_cells,
  Cell_Batch batch)
{
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* y = x + position_stride;
  const double* z = y + position_stride;
  CHECK(gpuMemsetAsync(cell_count.data(), 0, sizeof(int) * N_cells, stream));
  if (!status)
    CHECK(gpuMemsetAsync(cell_contents.data(), 0, sizeof(int), stream));

  find_cell_counts<<<grid_size, block_size, 0, stream>>>(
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
    status ? status : cell_contents.data(),
    batch);
  GPU_CHECK_KERNEL
  if (!status && read_neighbor_status(cell_contents.data(), stream)) {
    report_neighbor_error("Non-finite position in cell list.");
  }

  scan.run(cell_count.data(), cell_count_sum.data(), N_cells, stream);

  CHECK(gpuMemsetAsync(cell_count.data(), 0, sizeof(int) * N_cells, stream));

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
    rc_inv,
    batch);
  GPU_CHECK_KERNEL
}

void find_cell_list(
  const int N,
  const size_t position_stride,
  const double rc,
  const int* num_bins,
  const Box& box,
  const double* x,
  GPU_Exclusive_Scan& scan,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  int* status,
  gpuStream_t stream,
  int atoms_per_system)
{
  if (atoms_per_system < 0 || atoms_per_system > N || (atoms_per_system && N % atoms_per_system))
    PRINT_INPUT_ERROR("A cell list batch needs equal nonempty systems.");
  const int systems = atoms_per_system ? N / atoms_per_system : 1;
  const int N_cells = prepare_cell_list(
    N, rc, num_bins, position_stride, cell_count, cell_count_sum, cell_contents, systems);
  fill_cell_list(
    N,
    position_stride,
    rc,
    num_bins,
    box,
    x,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents,
    status,
    stream,
    N_cells,
    {atoms_per_system, N_cells / systems});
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
  int* status,
  gpuStream_t stream)
{
  find_cell_list(
    N,
    N,
    rc,
    num_bins,
    box,
    cell_positions(N, position_per_atom),
    scan,
    cell_count,
    cell_count_sum,
    cell_contents,
    status,
    stream);
}

static bool resize_neighbor_list(
  int required,
  int capacity,
  int limit,
  bool allow_growth,
  const GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  if (required <= capacity)
    return false;
  if (required == INT_MAX)
    report_neighbor_error("Non-finite position in cell list.");
  if (!allow_growth) {
    char message[160];
    snprintf(
      message,
      sizeof(message),
      "The number of neighbors exceeds the list capacity. Required %d, capacity %d.",
      required,
      capacity);
    report_neighbor_error(message);
  }
  NL.resize(NN.size() * grow_neighbor_capacity(required, limit));
  return true;
}

static void sort_neighbor_list(
  int num_centers,
  int candidate_stride,
  int MN,
  const GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  gpuStream_t stream)
{
  gpu_sort_neighbor_list<<<num_centers, std::min(1024, MN), MN * sizeof(int), stream>>>(
    candidate_stride, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

static void build_neighbor_list(
  int num_local,
  int num_centers,
  size_t position_stride,
  int candidate_stride,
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
  bool include_cutoff,
  gpuStream_t stream,
  int atoms_per_system = 0,
  NeighborBuild* pending = nullptr,
  bool allow_resize = true)
{
  const int max_slots = get_neighbor_sort_limit(NN.device_id());
  int MN = get_sort_capacity(num_centers, NN, NL, max_slots);
  const int block_size = 256;
  const int grid_size = (num_centers - 1) / block_size + 1;
  double exclusive_cutoff_square = rc * rc;
  double rc_cell_list = 0.5 * rc;
  if (include_cutoff) {
    rc_cell_list = get_buffered_cell_size(rc);
    exclusive_cutoff_square = get_buffered_cutoff_square(rc);
  }
  const double rc_inv_cell_list = 1.0 / rc_cell_list;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  GPU_Vector<int> fixed_status;
  if (!required_capacity) {
    fixed_status.resize(1);
  }
  int* required = required_capacity ? required_capacity : fixed_status.data();
  CHECK(gpuMemsetAsync(required, 0, sizeof(int), stream));
  if (!pending || !pending->retry)
    find_cell_list(
      num_local,
      position_stride,
      rc_cell_list,
      num_bins,
      box,
      cell_positions(num_local, position_per_atom),
      scan,
      cell_count,
      cell_count_sum,
      cell_contents,
      required,
      stream,
      atoms_per_system);

  const double* x = position_per_atom.data();
  const double* y = x + position_stride;
  const double* z = y + position_stride;

  for (int pass = 0; pass < 2; ++pass) {
    gpu_find_neighbor_ON1<<<grid_size, block_size, 0, stream>>>(
      box,
      num_centers,
      candidate_stride,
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
      include_cutoff && neighbor_roundoff(box) < 0.25 * NEIGHBOR_SKIN,
      MN,
      required,
      {atoms_per_system, num_bins[0] * num_bins[1] * num_bins[2]});
    GPU_CHECK_KERNEL

    if (pending && pending->retry)
      break;
    if (pending) {
      pending->capacity = MN;
      pending->sort_limit = max_slots;
      CHECK(gpuMemcpyAsync(pending->status, required, sizeof(int), gpuMemcpyDeviceToHost, stream));
      return;
    }
    if (pass == 1)
      break;
    const int max_neighbors = read_neighbor_status(required, stream);

    if (!resize_neighbor_list(
          max_neighbors, MN, max_slots, allow_resize && required_capacity, NN, NL))
      break;
    MN = NL.size() / NN.size();
    CHECK(gpuMemsetAsync(required, 0, sizeof(int), stream));
  }

  sort_neighbor_list(num_centers, candidate_stride, MN, NN, NL, stream);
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
  bool include_cutoff,
  gpuStream_t stream,
  bool allow_resize)
{
  build_neighbor_list(
    N,
    N,
    N,
    N,
    rc,
    box,
    position_per_atom,
    scan,
    cell_count,
    cell_count_sum,
    cell_contents,
    NN,
    NL,
    required_capacity,
    include_cutoff,
    stream,
    0,
    nullptr,
    allow_resize);
}

namespace
{

static __device__ bool moved_beyond_skin(const Box& box, double dx, double dy, double dz, double d2)
{
  apply_mic(box, dx, dy, dz);
  return !(dx * dx + dy * dy + dz * dz < d2);
}

static __global__ void gpu_update_short_lists(
  const Box box,
  const size_t stride,
  const double* position,
  double* reference,
  int* NN,
  int* NL,
  float cutoff_square,
  bool single_precision,
  double displacement_square,
  bool rebuild,
  Neighbor_Error* error)
{
  const int start = blockIdx.x * blockDim.x;
  const int i = start + threadIdx.x;
  const double x = position[i];
  const double y = position[i + stride];
  const double z = position[i + 2 * stride];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z))
    error->record(Neighbor_Error::Position, i, 0, 0);
  const bool moved = rebuild || moved_beyond_skin(
                                  box,
                                  x - reference[i],
                                  y - reference[i + stride],
                                  z - reference[i + 2 * stride],
                                  displacement_square);
  if (!__syncthreads_or(moved))
    return;
  reference[i] = x;
  reference[i + stride] = y;
  reference[i + 2 * stride] = z;
  int count = 0;
  for (int j = start; j < start + int(blockDim.x); ++j) {
    if (i == j)
      continue;
    if (inside_neighbor_cutoff(
          box,
          position[j] - x,
          position[j + stride] - y,
          position[j + 2 * stride] - z,
          cutoff_square,
          single_precision))
      NL[size_t(count++) * stride + i] = j;
  }
  NN[i] = count;
}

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
  Neighbor_Change::Flag changed)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) {
    return;
  }
  double dx = x_new[n] - x_old[n];
  double dy = y_new[n] - y_old[n];
  double dz = z_new[n] - z_old[n];
  if (deformed) {
    deformation.subtract(x_old[n], y_old[n], z_old[n], dx, dy, dz);
  }
  if (moved_beyond_skin(box, dx, dy, dz, d2)) {
    changed.set();
  }
}

__global__ void gpu_update_xyz0(
  int N,
  const double* x,
  const double* y,
  const double* z,
  double* x0,
  double* y0,
  double* z0,
  int* changed)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n == 0) {
    *changed = 0;
  }
  if (n < N) {
    x0[n] = x[n];
    y0[n] = y[n];
    z0[n] = z[n];
  }
}

__global__ void gpu_find_local_neighbor_from_global(
  const int num_centers,
  const size_t candidate_stride,
  const size_t local_stride,
  const Box box,
  const float rc_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN_local,
  int* g_NL_local,
  int limit,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= num_centers) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];

  int count_local = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[candidate_stride * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic_for_neighbor(box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;

    if (d12_square >= rc_square) {
      continue;
    }
    if (count_local < limit)
      g_NL_local[local_stride * count_local + n1] = n2;
    ++count_local;
  }

  g_NN_local[n1] = checked_neighbor_count(n1, count_local, limit, Neighbor_Error::ThreeBody, error);
}

}

void Neighbor_Change::reset_host()
{
  if (!device.size()) {
    device.resize(1);
    host_.resize(1, gpuHostAllocMapped);
    CHECK(gpuHostGetDevicePointer(reinterpret_cast<void**>(&mapped_), host_.data(), 0));
  }
  host_[0] = 0;
}

int Neighbor::check_atom_distance(
  const int N,
  const double rc,
  const Box& box,
  const double* x,
  const double* y,
  const double* z,
  gpuStream_t stream)
{
  const bool deformed = !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
  BoxDeformation deformation{};
  double displacement = 0.5 * NEIGHBOR_SKIN;
  if (deformed) {
    displacement =
      deformation.displacement_limit(box, box_at_build_, rc + NEIGHBOR_SKIN, NEIGHBOR_SKIN);
  }
  displacement = neighbor_displacement_limit(displacement, box, box_at_build_);
  if (!(displacement > 0.0))
    return 1;
  const double* x0 = position_at_build_.data();
  const double* y0 = x0 + N;
  const double* z0 = y0 + N;
  const double d2 = displacement * displacement;
  if (deformed) {
    gpu_check_atom_distance<true><<<(N - 1) / 128 + 1, 128, 0, stream>>>(
      box, N, d2, deformation, x0, y0, z0, x, y, z, changed_.flag());
  } else {
    gpu_check_atom_distance<false><<<(N - 1) / 128 + 1, 128, 0, stream>>>(
      box, N, d2, deformation, x0, y0, z0, x, y, z, changed_.flag());
  }
  GPU_CHECK_KERNEL
  CHECK(gpuStreamSynchronize(stream));
  check_neighbor_errors();
  return changed_.value();
}

static size_t grow_atom_capacity(size_t current, size_t required)
{
  const size_t extra = required / (current == 0 ? 50 : 10);
  return std::min(required + extra, static_cast<size_t>(INT_MAX));
}

void Neighbor::build(
  int num_local,
  int num_centers,
  double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  int* required_capacity,
  gpuStream_t stream,
  NeighborBuild* pending)
{
  const size_t position_stride = position_per_atom.size() / 3;
  if (
    num_centers < 0 || num_local < num_centers || position_per_atom.size() % 3 != 0 ||
    position_stride < static_cast<size_t>(num_local)) {
    PRINT_INPUT_ERROR("Invalid local atom count, center count or position size.");
  }
  if (!(rc > 0.0) || !std::isfinite(rc)) {
    PRINT_INPUT_ERROR("Neighbor cutoff must be finite and positive.");
  }

  num_local_ = num_local;
  num_centers_ = num_centers;
  explicit_build_ = true;
  valid_ = true;
  if (num_centers == 0) {
    return;
  }
  if (NN.size() < static_cast<size_t>(num_centers)) {
    const size_t MN = NN.size() == 0 ? 1 : NL.size() / NN.size();
    const size_t stride = grow_atom_capacity(NN.size(), num_centers);
    NN.resize(stride);
    NL.resize(stride * MN);
  }
  if (cell_contents_.size() < static_cast<size_t>(num_local)) {
    cell_contents_.resize(grow_atom_capacity(cell_contents_.size(), num_local));
  }
  build_neighbor_list(
    num_local,
    num_centers,
    position_stride,
    static_cast<int>(NN.size()),
    rc + NEIGHBOR_SKIN,
    box,
    position_per_atom,
    cell_scan_,
    cell_count_,
    cell_count_sum_,
    cell_contents_,
    NN,
    NL,
    required_capacity,
    true,
    stream,
    0,
    pending);
}

void Neighbor::find_neighbor_global(
  const int N,
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  int* required_capacity,
  gpuStream_t stream,
  int atoms_per_system,
  Neighbor_Error* pending_error)
{
  if (atoms_per_system < 0 || (atoms_per_system && N % atoms_per_system))
    PRINT_INPUT_ERROR("A neighbor batch needs equal nonempty systems.");
  if ((explicit_build_ || atoms_per_system) && NN.size() != static_cast<size_t>(N)) {
    initialize(rc, N, 0);
  }
  check_neighbor_array_sizes(N, position_per_atom, NN, NL);
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = y + N;

  if (position_at_build_.size() != 3 * static_cast<size_t>(N)) {
    invalidate();
    position_at_build_.resize(3 * static_cast<size_t>(N));
  }

  const bool rebuild = !valid_ || explicit_build_ || batch_atoms_ != atoms_per_system ||
                       rc != cutoff_at_build_ || box.pbc_x != box_at_build_.pbc_x ||
                       box.pbc_y != box_at_build_.pbc_y || box.pbc_z != box_at_build_.pbc_z;
  if (pending_error && atoms_per_system && atoms_per_system <= MAX_SHORT_SYSTEM_ATOMS) {
    const size_t slots = size_t(N) * (atoms_per_system - 1);
    if (NL.size() < slots)
      NL.resize_reuse(slots);
    const bool changed = rebuild || !std::equal(box.cpu_h, box.cpu_h + 9, box_at_build_.cpu_h);
    const double limit = neighbor_displacement_limit(0.5 * NEIGHBOR_SKIN, box, box);
    gpu_update_short_lists<<<N / atoms_per_system, atoms_per_system, 0, stream>>>(
      box,
      N,
      x,
      position_at_build_.data(),
      NN.data(),
      NL.data(),
      get_buffered_cutoff_square(rc + NEIGHBOR_SKIN),
      limit > 0.0,
      limit * limit,
      changed || !(limit > 0.0),
      pending_error);
    GPU_CHECK_KERNEL
  } else {
    if (!rebuild && changed_.device.size() && !check_atom_distance(N, rc, box, x, y, z, stream))
      return;
    changed_.reset_host();
    build_neighbor_list(
      N,
      N,
      N,
      N,
      rc + NEIGHBOR_SKIN,
      box,
      position_per_atom,
      cell_scan_,
      cell_count_,
      cell_count_sum_,
      cell_contents_,
      NN,
      NL,
      required_capacity,
      true,
      stream,
      atoms_per_system);

    double* x0 = position_at_build_.data();
    double* y0 = x0 + N;
    double* z0 = y0 + N;
    gpu_update_xyz0<<<(N - 1) / 128 + 1, 128, 0, stream>>>(
      N, x, y, z, x0, y0, z0, changed_.device.data());
    GPU_CHECK_KERNEL
  }
  box_at_build_ = box;
  cutoff_at_build_ = rc;
  batch_atoms_ = atoms_per_system;
  explicit_build_ = false;
  valid_ = true;
}

void find_local_neighbor(
  const Force_Domain& domain,
  const Candidate_List& candidates,
  double rc,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  int limit)
{
  const int num_centers = domain.num_centers;
  if (num_centers == 0) {
    return;
  }
  if (
    num_centers < 0 || domain.num_local < num_centers ||
    domain.position_stride < static_cast<size_t>(domain.num_local) ||
    candidates.num_rows < num_centers ||
    candidates.stride < static_cast<size_t>(candidates.num_rows) ||
    NN.size() < static_cast<size_t>(num_centers) || NL.size() % NN.size() != 0) {
    PRINT_INPUT_ERROR("Invalid local neighbor array sizes.");
  }
  if (limit <= 0 || NL.size() / NN.size() < std::min(candidates.max_neighbors, size_t(limit))) {
    report_neighbor_error("Local neighbor storage is smaller than the candidate list.");
  }
  gpu_find_local_neighbor_from_global<<<(num_centers - 1) / 128 + 1, 128, 0, domain.stream>>>(
    num_centers,
    candidates.stride,
    NN.size(),
    domain.box,
    rc * rc,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + 2 * domain.position_stride,
    candidates.NN,
    candidates.NL,
    NN.data(),
    NL.data(),
    limit,
    candidates.max_neighbors > size_t(limit) ? neighbor_error_buffer(domain) : nullptr);
  GPU_CHECK_KERNEL
}

void Neighbor::find_local_neighbor_from_global(
  const int N,
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local,
  gpuStream_t stream)
{
  if (!valid_) {
    PRINT_INPUT_ERROR("Neighbor list must be built before filtering.");
  }
  const size_t position_stride = position_per_atom.size() / 3;
  if (explicit_build_) {
    if (
      N != num_centers_ || position_per_atom.size() % 3 != 0 ||
      position_stride < static_cast<size_t>(num_local_)) {
      PRINT_INPUT_ERROR("Local neighbor input does not match the candidate list.");
    }
    if (N == 0) {
      return;
    }
  } else {
    check_neighbor_array_sizes(N, position_per_atom, NN, NL);
    check_neighbor_array_sizes(N, position_per_atom, NN_local, NL_local);
  }
  const Force_Domain domain{
    N,
    N,
    explicit_build_ ? num_local_ : N,
    position_stride,
    box,
    nullptr,
    position_per_atom.data(),
    nullptr,
    nullptr,
    nullptr,
    stream};
  find_local_neighbor(
    domain, {N, NN.size(), NN.data(), NL.data(), NL.size() / NN.size()}, rc, NN_local, NL_local);
}

void Neighbor::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  invalidate();
  explicit_build_ = false;
  if (!(rc > 0.0) || !std::isfinite(rc) || num_atoms <= 0 || num_neighbors < 0) {
    PRINT_INPUT_ERROR(
      "Neighbor lists require a positive cutoff and atom count and a nonnegative capacity.");
  }
  int MN = 1;
  if (num_neighbors > 0) {
    const double rc_plus_skin = rc + NEIGHBOR_SKIN;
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
}

void NeighborManager::build(
  int num_local,
  int num_centers,
  double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  gpuStream_t stream,
  NeighborBuild* pending)
{
  if (required_capacity_.size() == 0) {
    required_capacity_.resize(1);
  }
  neighbor_.build(
    num_local, num_centers, rc, box, position_per_atom, required_capacity_.data(), stream, pending);
  rc_ = rc;
  initialized_ = !pending || pending->retry || !num_centers;
  if (pending) {
    pending->rows = num_centers;
    pending->stream = stream;
  }
}

bool NeighborManager::finish_build(NeighborBuild& pending)
{
  auto& NN = neighbor_.NN;
  auto& NL = neighbor_.NL;
  CHECK(gpuStreamSynchronize(pending.stream));
  if (resize_neighbor_list(
        *pending.status, pending.capacity, pending.sort_limit, !pending.retry, NN, NL)) {
    pending.retry = true;
    return false;
  }
  sort_neighbor_list(
    pending.rows, static_cast<int>(NN.size()), pending.capacity, NN, NL, pending.stream);
  initialized_ = true;
  return true;
}

void NeighborManager::update(
  const int N,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  gpuStream_t stream,
  int atoms_per_system,
  Neighbor_Error* pending_error,
  double minimum_cutoff)
{
  neighbor_.find_neighbor_global(
    N,
    std::max(rc_, minimum_cutoff),
    box,
    position_per_atom,
    required_capacity_.data(),
    stream,
    atoms_per_system,
    pending_error);
}

const GPU_Vector<int>& NeighborManager::get_candidate_NN() const { return neighbor_.NN; }

const GPU_Vector<int>& NeighborManager::get_candidate_NL() const { return neighbor_.NL; }

void NeighborManager::check_cutoff(const double requested_cutoff) const
{
  if (!initialized_) {
    PRINT_INPUT_ERROR("Neighbor manager has not been initialized.");
  }
  if (requested_cutoff > rc_) {
    PRINT_INPUT_ERROR("Requested neighbor cutoff exceeds the supported candidate cutoff.");
  }
}
