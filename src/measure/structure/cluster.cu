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

/*-----------------------------------------------------------------------------------------------100
Calculate on-the-fly geometric cluster connectivity and size distribution statistics
  - Geometric cluster criterion: Stillinger, J. Chem. Phys. 38, 1486-1494 (1963).
  - Lock-free concurrent disjoint-set union: Jayanti and Tarjan, Proc. ACM PODC, 75-82 (2016);
    Jaiganesh and Burtscher, Proc. HPDC, 92-104 (2018).

Major contributors:
  Jian Cao: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "cluster.cuh"
#include "force/neighbor.cuh"
#include "integrate/integrate.cuh"
#include "measure/parse_utilities.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
constexpr int BLOCK_SIZE = 256;
constexpr int MAX_SHARED_HISTO = 256;
constexpr int MAX_HISTO_BINS = 1024;

// Cell storage grows with the cell count. Allow at least 2^24 cells, or 64 cells per atom.
constexpr long long MIN_CELL_LIMIT = 1LL << 24;
constexpr long long CELLS_PER_ATOM_LIMIT = 64;

void prepare_cluster_cell_grid(Box& box, const double cutoff, const int num_atoms, int num_bins[3])
{
  if (box.is_small_box(cutoff)) {
    PRINT_INPUT_ERROR(
      "The box has a thickness <= 2 cluster radial cutoffs in a periodic direction.\n"
      "Please increase the box size or reduce the cluster cutoff.");
  }

  const double cell_width = 0.5 * cutoff;
  if (!std::isfinite(1.0 / cell_width)) {
    PRINT_INPUT_ERROR("The cluster search cutoff is too small for cell binning.");
  }

  // Box::get_num_bins and find_cell_list use int dimensions, cell IDs, and cell counts.
  // Check the grid before either helper converts or multiplies those dimensions.
  constexpr int max_bins = std::numeric_limits<int>::max();
  const long long atom_limit = CELLS_PER_ATOM_LIMIT * (num_atoms > 0 ? num_atoms : 1);
  const long long cell_limit = atom_limit > MIN_CELL_LIMIT ? atom_limit : MIN_CELL_LIMIT;
  const int max_cells = cell_limit < max_bins ? static_cast<int>(cell_limit) : max_bins;
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  int num_cells = 1;
  for (int d = 0; d < 3; ++d) {
    if (!periodic[d]) {
      continue;
    }
    const double bins = std::floor((volume / box.get_area(d)) / cell_width);
    // Leave room for the neighbor search's +2 offset before wrapping each index.
    if (!(bins >= 1.0 && bins <= max_bins - 2) || static_cast<int>(bins) > max_cells / num_cells) {
      PRINT_INPUT_ERROR("The cluster cell grid exceeds the supported number of bins.\n"
                        "Please increase the cluster search cutoff.");
    }
    num_cells *= static_cast<int>(bins);
  }

  box.get_num_bins(cell_width, num_bins);
  // The shared cell-ID routine uses these scales even for the single nonperiodic bin.
  if (!box.pbc_x) {
    box.thickness_x = 0.0;
  }
  if (!box.pbc_y) {
    box.thickness_y = 0.0;
  }
  if (!box.pbc_z) {
    box.thickness_z = 0.0;
  }
}

__device__ __forceinline__ bool is_atom_selected(
  const int i,
  const int grouping_method,
  const int group_id,
  const int* __restrict__ group_label,
  const bool use_type_filter,
  const int num_global_types,
  const int* __restrict__ type,
  const int* __restrict__ active_types)
{
  if (grouping_method >= 0 && group_label[i] != group_id) {
    return false;
  }
  if (use_type_filter) {
    const int t = type[i];
    if (t < 0 || t >= num_global_types || active_types[t] == 0) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ int find_root_splitting(int* parent, int x)
{
  int p = atomicAdd(&parent[x], 0);
  for (int gp = atomicAdd(&parent[p], 0); p != gp; gp = atomicAdd(&parent[p], 0)) {
    atomicMin(&parent[x], gp);
    x = p;
    p = gp;
  }
  return p;
}

__device__ __forceinline__ void unite_roots_cas(int* parent, int u, int v)
{
  int p1 = find_root_splitting(parent, u);
  int p2 = find_root_splitting(parent, v);
  while (p1 != p2) {
    const int hi = (p1 > p2) ? p1 : p2;
    const int lo = (p1 > p2) ? p2 : p1;
    const int prev = atomicCAS(&parent[hi], hi, lo);
    if (prev == hi || prev == lo) {
      break;
    }
    p1 = find_root_splitting(parent, prev);
    p2 = find_root_splitting(parent, lo);
  }
}

__global__ void gpu_init_cluster_state(
  const int N,
  const int grouping_method,
  const int group_id,
  const int* __restrict__ group_label,
  const bool use_type_filter,
  const int num_global_types,
  const int* __restrict__ type,
  const int* __restrict__ active_types,
  int* parent,
  int* cluster_size)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const bool sel = is_atom_selected(
      i,
      grouping_method,
      group_id,
      group_label,
      use_type_filter,
      num_global_types,
      type,
      active_types);
    parent[i] = sel ? i : -1;
    cluster_size[i] = 0;
  }
}

__device__ __forceinline__ int wrap_cell_index(int index, int num_bins)
{
  if (index < 0) {
    index += num_bins;
  } else if (index >= num_bins) {
    index -= num_bins;
  }
  return index;
}

__global__ void gpu_unite_clusters(
  const int N,
  const double rc_sq,
  const Box box,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  int* parent)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N || atomicAdd(&parent[n1], 0) < 0) {
    return;
  }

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

  for (int k = z_begin; k < z_end; ++k) {
    for (int j = y_begin; j < y_end; ++j) {
      for (int i = x_begin; i < x_end; ++i) {
        const int ix = wrap_cell_index(cell_id_x + i, nx);
        const int iy = wrap_cell_index(cell_id_y + j, ny);
        const int iz = wrap_cell_index(cell_id_z + k, nz);
        const int neighbor_cell = ix + nx * (iy + ny * iz);

        const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
        const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

        for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
          const int n2 = cell_contents[num_atoms_previous_cells + m];
          if (n2 <= n1 || atomicAdd(&parent[n2], 0) < 0) {
            continue;
          }
          double x12 = x[n2] - x1;
          double y12 = y[n2] - y1;
          double z12 = z[n2] - z1;
          apply_mic(box, x12, y12, z12);
          const double d2 = x12 * x12 + y12 * y12 + z12 * z12;
          if (d2 <= rc_sq) {
            unite_roots_cas(parent, n1, n2);
          }
        }
      }
    }
  }
}

__global__ void gpu_flatten_clusters(const int N, int* parent)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    if (atomicAdd(&parent[i], 0) >= 0) {
      atomicMin(&parent[i], find_root_splitting(parent, i));
    }
  }
}

__global__ void
gpu_count_cluster_sizes(const int N, const int* __restrict__ parent, int* cluster_size)
{
  __shared__ int s_fast_root;
  __shared__ int s_fast_count;
  if (threadIdx.x == 0) {
    s_fast_root = -1;
    s_fast_count = 0;
  }
  __syncthreads();

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = (i < N) ? parent[i] : -1;
  if (r >= 0 && atomicAdd(&s_fast_root, 0) == -1) {
    atomicCAS(&s_fast_root, -1, r);
  }
  __syncthreads();

  if (r >= 0) {
    if (r == s_fast_root) {
      atomicAdd(&s_fast_count, 1);
    } else {
      atomicAdd(&cluster_size[r], 1);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0 && s_fast_count > 0) {
    atomicAdd(&cluster_size[s_fast_root], s_fast_count);
  }
}

__global__ void gpu_reduce_cluster_stats(
  const int N,
  const int min_size,
  const int histo_bins,
  const int* __restrict__ parent,
  const int* __restrict__ cluster_size,
  int* out_ints,
  unsigned long long* out_ulls,
  int* histo_counts)
{
  __shared__ int s_selected;
  __shared__ int s_clusters;
  __shared__ int s_max;
  __shared__ unsigned long long s_sum1;
  __shared__ unsigned long long s_sum2;
  __shared__ int s_histo[MAX_SHARED_HISTO];

  const bool use_shared_histo = (histo_bins > 0 && histo_bins <= MAX_SHARED_HISTO);
  if (threadIdx.x == 0) {
    s_selected = 0;
    s_clusters = 0;
    s_max = 0;
    s_sum1 = 0ULL;
    s_sum2 = 0ULL;
  }
  if (use_shared_histo) {
    for (int b = threadIdx.x; b < histo_bins; b += blockDim.x) {
      s_histo[b] = 0;
    }
  }
  __syncthreads();

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const int p = parent[i];
    if (p >= 0) {
      atomicAdd(&s_selected, 1);
      if (p == i) {
        const int sz = cluster_size[i];
        if (sz >= min_size) {
          atomicAdd(&s_clusters, 1);
          atomicMax(&s_max, sz);
          const unsigned long long sz_ull = static_cast<unsigned long long>(sz);
          atomicAdd(&s_sum1, sz_ull);
          atomicAdd(&s_sum2, sz_ull * sz_ull);
          if (histo_bins > 0) {
            int bin = sz - min_size;
            if (bin >= histo_bins) {
              bin = histo_bins - 1;
            }
            if (use_shared_histo) {
              atomicAdd(&s_histo[bin], 1);
            } else {
              atomicAdd(&histo_counts[bin], 1);
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    if (s_selected > 0) {
      atomicAdd(&out_ints[0], s_selected);
    }
    if (s_clusters > 0) {
      atomicAdd(&out_ints[1], s_clusters);
      atomicMax(&out_ints[2], s_max);
      atomicAdd(&out_ulls[0], s_sum1);
      atomicAdd(&out_ulls[1], s_sum2);
    }
  }
  if (use_shared_histo) {
    for (int b = threadIdx.x; b < histo_bins; b += blockDim.x) {
      if (s_histo[b] > 0) {
        atomicAdd(&histo_counts[b], s_histo[b]);
      }
    }
  }
}

int cluster_root(std::vector<int>& parent, int i)
{
  if (parent[i] < 0)
    parent[i] = i;
  while (parent[i] != i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

bool is_cluster_option_keyword(const std::string& token)
{
  return token == "min_size" || token == "histo" || token == "group" || token == "types";
}
} // namespace

void Cluster::find_clusters(
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const int* group_label,
  Structure_Cells& cells)
{
  Box cell_box = box;
  int num_bins[3];
  prepare_cluster_cell_grid(cell_box, rc_, multigpu_ ? multigpu_->number_of_atoms() : N, num_bins);

  if (!multigpu_) {
    CHECK(gpuMemset(out_ints_.data(), 0, sizeof(int) * 3));
    CHECK(gpuMemset(out_ulls_.data(), 0, sizeof(unsigned long long) * 2));
    if (histo_bins_ > 0) {
      CHECK(gpuMemset(histo_counts_.data(), 0, sizeof(int) * histo_bins_));
    }
  }
  if (N <= 0) {
    return;
  }

  const int grid_size = (N - 1) / BLOCK_SIZE + 1;
  gpu_init_cluster_state<<<grid_size, BLOCK_SIZE>>>(
    N,
    grouping_method_,
    group_id_,
    group_label,
    use_type_filter_,
    num_global_types_,
    type.data(),
    use_type_filter_ ? active_types_gpu_.data() : nullptr,
    parent_.data(),
    cluster_size_.data());
  GPU_CHECK_KERNEL

  const double rc_cell_list = 0.5 * rc_;
  const double rc_inv_cell_list = 1.0 / rc_cell_list;

  find_cell_list(
    N,
    rc_cell_list,
    num_bins,
    cell_box,
    position,
    cells.scan,
    cells.counts,
    cells.offsets,
    cells.contents);

  gpu_unite_clusters<<<grid_size, BLOCK_SIZE>>>(
    N,
    rc_ * rc_,
    cell_box,
    cells.counts.data(),
    cells.offsets.data(),
    cells.contents.data(),
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    parent_.data());
  GPU_CHECK_KERNEL

  gpu_flatten_clusters<<<grid_size, BLOCK_SIZE>>>(N, parent_.data());
  GPU_CHECK_KERNEL

  if (multigpu_)
    return;

  gpu_count_cluster_sizes<<<grid_size, BLOCK_SIZE>>>(N, parent_.data(), cluster_size_.data());
  GPU_CHECK_KERNEL

  gpu_reduce_cluster_stats<<<grid_size, BLOCK_SIZE>>>(
    N,
    min_size_,
    histo_bins_,
    parent_.data(),
    cluster_size_.data(),
    out_ints_.data(),
    out_ulls_.data(),
    histo_bins_ > 0 ? histo_counts_.data() : nullptr);
  GPU_CHECK_KERNEL
}

void Cluster::pre_run(
  const int number_of_steps,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  Force&)
{
  if (sampling_interval_ > number_of_steps) {
    PRINT_INPUT_ERROR("Cluster sampling interval should not exceed the number of MD steps.\n");
  }
  Box cell_box = box;
  int num_bins[3];
  prepare_cluster_cell_grid(cell_box, rc_, atom.number_of_atoms, num_bins);

  if (!multigpu_) {
    const int alloc_size = std::max(1, atom.number_of_atoms);
    parent_.resize(alloc_size);
    cluster_size_.resize(alloc_size);
    cells_.resize(alloc_size);
    out_ints_.resize(3, 0);
    out_ulls_.resize(2, 0ULL);

    if (histo_bins_ > 0) {
      histo_counts_.resize(histo_bins_, 0);
    }
    if (use_type_filter_) {
      active_types_gpu_.resize(std::max(1, num_global_types_), 0);
      if (num_global_types_ > 0) {
        active_types_gpu_.copy_from_host(h_active_types_.data());
      }
    }
  }

  fid_ = my_fopen("cluster.out", "a");
  fprintf(fid_, "# compute_cluster %d %.17g min_size %d", sampling_interval_, rc_, min_size_);
  if (histo_bins_ > 0) {
    fprintf(fid_, " histo %d", histo_bins_);
  }
  if (grouping_method_ >= 0) {
    fprintf(fid_, " group %d %d", grouping_method_, group_id_);
  }
  if (use_type_filter_) {
    fprintf(fid_, " types");
    for (const auto& symbol : selected_symbols_) {
      fprintf(fid_, " %s", symbol.c_str());
    }
  }
  fprintf(fid_, "\n# step n_selected n_clusters s_max s_num_avg s_wt_avg s_wt_avg_excl_max");
  for (int b = 0; b < histo_bins_; ++b) {
    const long long size_label = static_cast<long long>(min_size_) + b;
    if (b + 1 < histo_bins_) {
      fprintf(fid_, " count_s%lld", size_label);
    } else {
      fprintf(fid_, " count_s>=%lld", size_label);
    }
  }
  fprintf(fid_, "\n");
  fflush(fid_);
}

void Cluster::end_of_step(
  const int,
  const int step,
  const double,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force&)
{
  if ((step + 1) % sampling_interval_ != 0) {
    return;
  }

  int h_ints[3] = {};
  unsigned long long h_ulls[2] = {};
  std::vector<int> h_histo(histo_bins_);
  if (multigpu_) {
    Structure_Sample sample(*multigpu_, box, rc_);
    std::vector<int> parent(atom.number_of_atoms, -1);
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      if (!multigpu_->local_atom(p).number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(multigpu_->device_id(p));
      Structure_Partition part(sample, atom, p);
      const int n = part.id.size();
      GPU_Vector<int> group_label;
      if (grouping_method_ >= 0) {
        std::vector<int> labels(n);
        for (int i = 0; i < n; ++i)
          labels[i] = group[grouping_method_].cpu_label[part.id[i]];
        group_label.resize(n);
        group_label.copy_from_host(labels.data());
      }
      if (use_type_filter_) {
        active_types_gpu_.resize(num_global_types_);
        active_types_gpu_.copy_from_host(h_active_types_.data());
      }
      parent_.resize(n);
      cluster_size_.resize(n);
      find_clusters(n, box, part.type, part.position, group_label.data(), part.cells);
      std::vector<int> local(n);
      parent_.copy_to_host(local.data());
      for (int i = 0; i < n; ++i) {
        if (local[i] < 0)
          continue;
        int a = cluster_root(parent, part.id[i]);
        int b = cluster_root(parent, part.id[local[i]]);
        parent[std::max(a, b)] = std::min(a, b);
      }
    }
    std::vector<int> sizes(parent.size(), 0);
    for (int i = 0; i < atom.number_of_atoms; ++i) {
      if (parent[i] >= 0) {
        ++h_ints[0];
        ++sizes[cluster_root(parent, i)];
      }
    }
    for (int size : sizes) {
      if (size >= min_size_) {
        ++h_ints[1];
        h_ints[2] = std::max(h_ints[2], size);
        h_ulls[0] += size;
        h_ulls[1] += static_cast<unsigned long long>(size) * size;
        if (histo_bins_ > 0)
          ++h_histo[std::min(size - min_size_, histo_bins_ - 1)];
      }
    }
  } else {
    const int* group_label =
      (grouping_method_ >= 0) ? group[grouping_method_].label.data() : nullptr;

    find_clusters(
      atom.number_of_atoms,
      box,
      atom.type,
      is_pimd(integrate.get_type()) ? atom.position_beads[0] : atom.position_per_atom,
      group_label,
      cells_);

    out_ints_.copy_to_host(h_ints);
    out_ulls_.copy_to_host(h_ulls);
    if (histo_bins_ > 0)
      histo_counts_.copy_to_host(h_histo.data());
  }

  const int n_selected = h_ints[0];
  const int n_clusters = h_ints[1];
  const int s_max = h_ints[2];
  const unsigned long long sum_s1 = h_ulls[0];
  const unsigned long long sum_s2 = h_ulls[1];
  const unsigned long long s_max_ull = static_cast<unsigned long long>(s_max);

  const double s_num_avg =
    (n_clusters > 0) ? (static_cast<double>(sum_s1) / static_cast<double>(n_clusters)) : 0.0;
  const double s_wt_avg =
    (sum_s1 > 0ULL) ? (static_cast<double>(sum_s2) / static_cast<double>(sum_s1)) : 0.0;
  const double s_wt_avg_excl_max = (sum_s1 > s_max_ull)
                                     ? (static_cast<double>(sum_s2 - s_max_ull * s_max_ull) /
                                        static_cast<double>(sum_s1 - s_max_ull))
                                     : 0.0;

  fprintf(
    fid_,
    "%d %d %d %d %.6f %.6f %.6f",
    step + 1,
    n_selected,
    n_clusters,
    s_max,
    s_num_avg,
    s_wt_avg,
    s_wt_avg_excl_max);

  if (histo_bins_ > 0) {
    for (int b = 0; b < histo_bins_; ++b) {
      fprintf(fid_, " %d", h_histo[b]);
    }
  }
  fprintf(fid_, "\n");
  fflush(fid_);
}

void Cluster::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (fid_ != nullptr) {
    fclose(fid_);
    fid_ = nullptr;
  }
}

Cluster::Cluster(
  const std::vector<std::string>& tokens, const std::vector<Group>& groups, const Atom& atom)
{
  parse(tokens, groups, atom);
  action_name = "compute_cluster";
}

void Cluster::parse(
  const std::vector<std::string>& tokens, const std::vector<Group>& groups, const Atom& atom)
{
  printf("Compute geometric cluster connectivity and size statistics.\n");
  const int num_param = static_cast<int>(tokens.size());
  if (num_param < 3) {
    PRINT_INPUT_ERROR("compute_cluster should have at least 2 parameters.\n");
  }

  if (!is_valid_int(tokens[1].c_str(), &sampling_interval_)) {
    PRINT_INPUT_ERROR("sampling interval for compute_cluster should be an integer.\n");
  }
  if (sampling_interval_ <= 0) {
    PRINT_INPUT_ERROR("sampling interval for compute_cluster should be positive.\n");
  }
  printf("    cluster sample interval is %d steps.\n", sampling_interval_);

  if (!is_valid_real(tokens[2].c_str(), &rc_)) {
    PRINT_INPUT_ERROR("radial cutoff for compute_cluster should be a number.\n");
  }
  if (!std::isfinite(rc_) || rc_ <= 0.0) {
    PRINT_INPUT_ERROR("radial cutoff for compute_cluster should be positive.\n");
  }
  printf("    cluster cutoff is %g A.\n", rc_);

  num_global_types_ = static_cast<int>(atom.type_symbols.size());
  h_active_types_.assign(num_global_types_, 0);

  bool min_size_set = false;
  bool histo_set = false;
  bool group_set = false;
  bool types_set = false;

  int k = 3;
  while (k < num_param) {
    if (tokens[k] == "min_size") {
      if (min_size_set) {
        PRINT_INPUT_ERROR("Option 'min_size' is specified more than once in compute_cluster.\n");
      }
      if (k + 1 >= num_param || !is_valid_int(tokens[k + 1].c_str(), &min_size_)) {
        PRINT_INPUT_ERROR("min_size for compute_cluster should be an integer.\n");
      }
      if (min_size_ < 1) {
        PRINT_INPUT_ERROR("min_size for compute_cluster should be >= 1.\n");
      }
      min_size_set = true;
      printf("    minimum cluster size for statistics is %d.\n", min_size_);
      k += 2;
    } else if (tokens[k] == "histo") {
      if (histo_set) {
        PRINT_INPUT_ERROR("Option 'histo' is specified more than once in compute_cluster.\n");
      }
      if (k + 1 >= num_param || !is_valid_int(tokens[k + 1].c_str(), &histo_bins_)) {
        PRINT_INPUT_ERROR("histo bin count for compute_cluster should be an integer.\n");
      }
      if (histo_bins_ < 1 || histo_bins_ > MAX_HISTO_BINS) {
        PRINT_INPUT_ERROR("histo bin count for compute_cluster should be between 1 and 1024.\n");
      }
      histo_set = true;
      printf("    histogram bin count is %d.\n", histo_bins_);
      k += 2;
    } else if (tokens[k] == "group") {
      if (group_set) {
        PRINT_INPUT_ERROR("Option 'group' is specified more than once in compute_cluster.\n");
      }
      parse_group(tokens, false, groups, k, grouping_method_, group_id_);
      group_set = true;
      k += 1;
    } else if (tokens[k] == "types") {
      if (types_set) {
        PRINT_INPUT_ERROR("Option 'types' is specified more than once in compute_cluster.\n");
      }
      types_set = true;
      use_type_filter_ = true;
      ++k;
      int num_parsed_types = 0;
      while (k < num_param && !is_cluster_option_keyword(tokens[k])) {
        const std::string& sym = tokens[k];
        const int t = atom.get_type(sym);
        if (t < 0) {
          PRINT_INPUT_ERROR("Atom symbol in 'types' of compute_cluster is not in the system.\n");
        }
        h_active_types_[t] = 1;
        printf("    selected species: %s\n", sym.c_str());
        selected_symbols_.push_back(sym);
        ++num_parsed_types;
        ++k;
      }
      if (num_parsed_types == 0) {
        PRINT_INPUT_ERROR("Option 'types' in compute_cluster requires at least one symbol.\n");
      }
    } else {
      PRINT_INPUT_ERROR("Unrecognized argument in compute_cluster.\n");
    }
  }
}
