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
Calculate the Warren-Cowley short-range order (SRO) parameters

Major contributors:
  Jian Cao: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "sro.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstring>

namespace
{
constexpr int MAX_SHARED_TYPES = 89;
constexpr int MAX_SHARED_PAIRS = 512;

__device__ __forceinline__ int
find_sro_shell(const double distance_square, const double* rc_square, const int num_shells)
{
  for (int s = 0; s < num_shells; ++s) {
    if (distance_square <= rc_square[s]) {
      return s;
    }
  }
  return -1;
}

__global__ void gpu_find_sro_ON1(
  const int N,
  const int num_types,
  const int num_shells,
  const double rc_max_square,
  const double* __restrict__ rc_square,
  const int* __restrict__ global_to_active,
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
  const int* __restrict__ type,
  int* type_counts,
  unsigned long long* pair_counts)
{
  __shared__ int s_type_counts[MAX_SHARED_TYPES];
  __shared__ unsigned long long s_pair_counts[MAX_SHARED_PAIRS];

  const int num_pair_bins = num_shells * num_types * num_types;
  const bool use_shared = (num_types <= MAX_SHARED_TYPES) && (num_pair_bins <= MAX_SHARED_PAIRS);

  if (use_shared) {
    for (int idx = threadIdx.x; idx < num_types; idx += blockDim.x) {
      s_type_counts[idx] = 0;
    }
    for (int idx = threadIdx.x; idx < num_pair_bins; idx += blockDim.x) {
      s_pair_counts[idx] = 0ULL;
    }
    __syncthreads();
  }

  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int t1 = type[n1];
    const int a = (t1 >= 0 && t1 < MAX_SHARED_TYPES) ? global_to_active[t1] : -1;
    if (a >= 0) {
      if (use_shared) {
        atomicAdd(&s_type_counts[a], 1);
      } else {
        atomicAdd(&type_counts[a], 1);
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
            int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
            if (cell_id_x + i < 0)
              neighbor_cell += nx;
            if (cell_id_x + i >= nx)
              neighbor_cell -= nx;
            if (cell_id_y + j < 0)
              neighbor_cell += ny * nx;
            if (cell_id_y + j >= ny)
              neighbor_cell -= ny * nx;
            if (cell_id_z + k < 0)
              neighbor_cell += nz * ny * nx;
            if (cell_id_z + k >= nz)
              neighbor_cell -= nz * ny * nx;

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
                if (!(d2 > 0.0 && d2 <= rc_max_square)) {
                  continue;
                }
                const int s = find_sro_shell(d2, rc_square, num_shells);
                const int t2 = type[n2];
                const int b = (t2 >= 0 && t2 < MAX_SHARED_TYPES) ? global_to_active[t2] : -1;
                if (s >= 0 && b >= 0) {
                  const int pair_idx = (s * num_types + a) * num_types + b;
                  if (use_shared) {
                    atomicAdd(&s_pair_counts[pair_idx], 1ULL);
                  } else {
                    atomicAdd(&pair_counts[pair_idx], 1ULL);
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  if (use_shared) {
    __syncthreads();
    for (int idx = threadIdx.x; idx < num_types; idx += blockDim.x) {
      if (s_type_counts[idx] > 0) {
        atomicAdd(&type_counts[idx], s_type_counts[idx]);
      }
    }
    for (int idx = threadIdx.x; idx < num_pair_bins; idx += blockDim.x) {
      if (s_pair_counts[idx] > 0ULL) {
        atomicAdd(&pair_counts[idx], s_pair_counts[idx]);
      }
    }
  }
}
} // namespace

void SRO::find_sro(Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& position)
{
  if (box.is_small_box(para_.rc_max)) {
    PRINT_INPUT_ERROR("The box has a thickness <= 2 SRO radial cutoffs in a periodic direction.\n"
                      "Please increase the box size or reduce the SRO cutoff.");
  }

  const int N = type.size();
  const double rc_cell_list = 0.5 * para_.rc_max;
  const double rc_inv_cell_list = 2.0 / para_.rc_max;
  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list,
    num_bins,
    box,
    position,
    cell_scan_,
    cell_count_,
    cell_count_sum_,
    cell_contents_);

  CHECK(gpuMemset(type_counts_.data(), 0, sizeof(int) * para_.num_types));
  CHECK(gpuMemset(
    pair_counts_.data(),
    0,
    sizeof(unsigned long long) * para_.num_shells * para_.num_types * para_.num_types));

  gpu_find_sro_ON1<<<(N - 1) / 256 + 1, 256>>>(
    N,
    para_.num_types,
    para_.num_shells,
    para_.rc_max * para_.rc_max,
    rc_square_gpu_.data(),
    global_to_active_gpu_.data(),
    box,
    cell_count_.data(),
    cell_count_sum_.data(),
    cell_contents_.data(),
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    type.data(),
    type_counts_.data(),
    pair_counts_.data());
  GPU_CHECK_KERNEL
}

void SRO::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (sampling_interval_ > number_of_steps) {
    PRINT_INPUT_ERROR("SRO sampling interval should not exceed the number of MD steps.\n");
  }
  if (box.is_small_box(para_.rc_max)) {
    PRINT_INPUT_ERROR("The box has a thickness <= 2 SRO radial cutoffs in a periodic direction.\n"
                      "Please increase the box size or reduce the SRO cutoff.");
  }

  rc_square_gpu_.resize(para_.num_shells);
  rc_square_gpu_.copy_from_host(para_.rc_square);
  global_to_active_gpu_.resize(MAX_TYPES);
  global_to_active_gpu_.copy_from_host(para_.global_to_active);
  type_counts_.resize(para_.num_types, 0);
  pair_counts_.resize(para_.num_shells * para_.num_types * para_.num_types, 0);
  cell_count_.resize(atom.number_of_atoms);
  cell_count_sum_.resize(atom.number_of_atoms);
  cell_contents_.resize(atom.number_of_atoms);

  fid_ = my_fopen("sro.out", "a");
  fprintf(fid_, "# cutoffs");
  for (int s = 0; s < para_.num_shells; ++s) {
    fprintf(fid_, " %.15g", cutoffs_[s]);
  }
  fprintf(fid_, "\n# step shell");
  for (int a = 0; a < para_.num_types; ++a) {
    for (int b = 0; b < para_.num_types; ++b) {
      fprintf(fid_, " %s-%s", type_symbols_[a].c_str(), type_symbols_[b].c_str());
    }
  }
  fprintf(fid_, "\n");
  fflush(fid_);
}

void SRO::end_of_step(
  const int number_of_steps,
  int step,
  const int fixed_group,
  const int move_group,
  const double global_time,
  const double temperature,
  Integrate& integrate,
  Box& box,
  std::vector<Group>& group,
  GPU_Vector<double>& thermo,
  Atom& atom,
  Force& force)
{
  if ((step + 1) % sampling_interval_ != 0) {
    return;
  }

  find_sro(
    box,
    atom.type,
    is_pimd(integrate.get_type()) ? atom.position_beads[0] : atom.position_per_atom);

  const int K = para_.num_types;
  const int M = para_.num_shells;
  std::vector<int> h_type_counts(K, 0);
  std::vector<unsigned long long> h_pair_counts(M * K * K, 0ULL);
  type_counts_.copy_to_host(h_type_counts.data());
  pair_counts_.copy_to_host(h_pair_counts.data());

  const int N = atom.number_of_atoms;
  for (int s = 0; s < M; ++s) {
    fprintf(fid_, "%d %d", step + 1, s + 1);
    for (int a = 0; a < K; ++a) {
      unsigned long long z_a = 0ULL;
      for (int b = 0; b < K; ++b) {
        z_a += h_pair_counts[(s * K + a) * K + b];
      }
      for (int b = 0; b < K; ++b) {
        if (N <= 0 || h_type_counts[a] <= 0 || h_type_counts[b] <= 0 || z_a == 0ULL) {
          fprintf(fid_, " nan");
        } else {
          const unsigned long long n_ab = h_pair_counts[(s * K + a) * K + b];
          const double p_ab = static_cast<double>(n_ab) / static_cast<double>(z_a);
          const double c_b = static_cast<double>(h_type_counts[b]) / static_cast<double>(N);
          double alpha_ab = 1.0 - p_ab / c_b;
          if (std::abs(alpha_ab) < 1.0e-12) {
            alpha_ab = 0.0;
          }
          fprintf(fid_, " %.5f", alpha_ab);
        }
      }
    }
    fprintf(fid_, "\n");
  }
  fflush(fid_);
}

void SRO::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (fid_ != nullptr) {
    fclose(fid_);
    fid_ = nullptr;
  }
}

SRO::SRO(const std::vector<std::string>& tokens, const Atom& atom)
{
  parse(tokens, atom);
  action_name = "compute_sro";
}

void SRO::parse(const std::vector<std::string>& tokens, const Atom& atom)
{
  printf("Compute Warren-Cowley short-range order (SRO).\n");
  const int num_param = static_cast<int>(tokens.size());
  if (num_param < 3) {
    PRINT_INPUT_ERROR("compute_sro should have at least 2 parameters.\n");
  }

  if (!is_valid_int(tokens[1].c_str(), &sampling_interval_)) {
    PRINT_INPUT_ERROR("sampling interval for compute_sro should be an integer.\n");
  }
  if (sampling_interval_ <= 0) {
    PRINT_INPUT_ERROR("sampling interval for compute_sro should be positive.\n");
  }
  printf("    SRO sample interval is %d steps.\n", sampling_interval_);

  para_.num_shells = num_param - 2;
  if (para_.num_shells > MAX_SHELLS) {
    PRINT_INPUT_ERROR("compute_sro supports at most 16 neighbor shells.\n");
  }

  cutoffs_.resize(para_.num_shells);
  for (int s = 0; s < para_.num_shells; ++s) {
    double rc = 0.0;
    if (!is_valid_real(tokens[2 + s].c_str(), &rc)) {
      PRINT_INPUT_ERROR("radial cutoff for compute_sro should be a number.\n");
    }
    if (rc <= 0.0) {
      PRINT_INPUT_ERROR("radial cutoff for compute_sro should be positive.\n");
    }
    if (s > 0 && rc <= cutoffs_[s - 1]) {
      PRINT_INPUT_ERROR("radial cutoffs for compute_sro should be strictly increasing.\n");
    }
    cutoffs_[s] = rc;
    para_.rc_square[s] = rc * rc;
    const double r_inner = (s == 0) ? 0.0 : cutoffs_[s - 1];
    printf("    shell %d: (%g, %g] A.\n", s + 1, r_inner, rc);
  }
  para_.rc_max = cutoffs_.back();

  for (int t = 0; t < MAX_TYPES; ++t) {
    para_.global_to_active[t] = -1;
  }
  para_.num_types = 0;
  type_symbols_.clear();

  const std::vector<std::string>& compact_species = get_compact_nep_species();
  const int num_global_types = static_cast<int>(atom.cpu_type_size.size());
  if (num_global_types > MAX_TYPES) {
    PRINT_INPUT_ERROR("compute_sro supports at most 89 atom types.\n");
  }

  for (int t = 0; t < num_global_types; ++t) {
    bool is_active = (atom.cpu_type_size[t] != 0);
    if (!is_active && static_cast<int>(compact_species.size()) == num_global_types) {
      is_active = true;
    }
    if (!is_active) {
      continue;
    }
    std::string symbol;
    for (int n = 0; n < atom.number_of_atoms; ++n) {
      if (atom.cpu_type[n] == t) {
        symbol = atom.cpu_atom_symbol[n];
        break;
      }
    }
    if (symbol.empty() && t < static_cast<int>(compact_species.size())) {
      symbol = compact_species[t];
    }
    if (symbol.empty()) {
      symbol = "Type" + std::to_string(t);
    }
    para_.global_to_active[t] = para_.num_types;
    type_symbols_.push_back(symbol);
    para_.num_types++;
  }
}
