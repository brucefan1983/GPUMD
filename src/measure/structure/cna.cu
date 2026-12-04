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
Calculate on-the-fly Common Neighbor Analysis (CNA) crystal structure counts
  - Fixed-cutoff CNA: Faken and Jonsson, Comput. Mater. Sci. 2, 279-286 (1994).
  - Adaptive CNA (a-CNA): Stukowski, Model. Simul. Mater. Sci. Eng. 20, 045021 (2012).
  - Extended diamond identification: Maras et al., Comput. Phys. Commun. 205, 13-21 (2016).

Major contributors:
  Jian Cao: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "cna.cuh"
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
constexpr int PHASE_OTHER = 0;
constexpr int PHASE_FCC = 1;
constexpr int PHASE_HCP = 2;
constexpr int PHASE_BCC = 3;
constexpr int PHASE_ICO = 4;
constexpr int PHASE_CUBIC_DIAMOND = 5;
constexpr int PHASE_HEX_DIAMOND = 6;
constexpr int MAX_CNA_PHASES = 7;
constexpr int MAX_CNA_NEIGHBORS = 14;
constexpr double CNA_TIE_TOL = 1.0e-14;
constexpr double CNA_12_FACTOR = 1.2071067811865475;      // (1 + sqrt(2)) / 2
constexpr double CNA_INV_SQRT3_HALF = 1.1547005383792517; // 2 / sqrt(3)

void prepare_cna_cell_grid(Box& box, const double cutoff, int num_bins[3])
{
  if (box.is_small_box(cutoff)) {
    PRINT_INPUT_ERROR("The box has a thickness <= 2 CNA radial cutoffs in a periodic direction.\n"
                      "Please increase the box size or reduce the CNA cutoff.");
  }

  const double cell_width = 0.5 * cutoff;
  if (!std::isfinite(1.0 / cell_width)) {
    PRINT_INPUT_ERROR("The CNA search cutoff is too small for cell binning.");
  }

  // Box::get_num_bins and find_cell_list use int dimensions, cell IDs, and cell counts.
  // Check the grid before either helper converts or multiplies those dimensions.
  constexpr int max_cells = std::numeric_limits<int>::max();
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  int num_cells = 1;
  for (int d = 0; d < 3; ++d) {
    if (!periodic[d]) {
      continue;
    }
    const double bins = std::floor((volume / box.get_area(d)) / cell_width);
    // Leave room for the neighbor search's +2 offset before wrapping each index.
    if (!(bins >= 1.0 && bins <= max_cells - 2) || static_cast<int>(bins) > max_cells / num_cells) {
      PRINT_INPUT_ERROR("The CNA cell grid exceeds the supported number of bins.\n"
                        "Please increase the CNA search cutoff.");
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

__device__ __forceinline__ int popcount16(unsigned int v)
{
  v = v - ((v >> 1) & 0x5555u);
  v = (v & 0x3333u) + ((v >> 2) & 0x3333u);
  v = (v + (v >> 4)) & 0x0F0Fu;
  return static_cast<int>((v + (v >> 8)) & 0x1Fu);
}

__device__ __forceinline__ bool
is_connected_6_cycle(const unsigned int cn_mask, const unsigned int* adj, const int num_verts)
{
  int start_bit = -1;
  for (int w = 0; w < num_verts; ++w) {
    if (cn_mask & (1u << w)) {
      start_bit = w;
      break;
    }
  }
  if (start_bit < 0) {
    return false;
  }
  unsigned int reach = (1u << start_bit);
  for (int iter = 0; iter < 5; ++iter) {
    unsigned int next_reach = reach;
    for (int w = 0; w < num_verts; ++w) {
      if (reach & (1u << w)) {
        next_reach |= (adj[w] & cn_mask);
      }
    }
    if (next_reach == reach) {
      break;
    }
    reach = next_reach;
  }
  return reach == cn_mask;
}

__device__ __forceinline__ int classify_12_shell(
  const double vx[12], const double vy[12], const double vz[12], const double rc_bond_sq)
{
  unsigned int adj[12] = {0u};
  for (int p = 0; p < 12; ++p) {
    for (int q = p + 1; q < 12; ++q) {
      const double dx = vx[p] - vx[q];
      const double dy = vy[p] - vy[q];
      const double dz = vz[p] - vz[q];
      if (dx * dx + dy * dy + dz * dz <= rc_bond_sq) {
        adj[p] |= (1u << q);
        adj[q] |= (1u << p);
      }
    }
  }

  int n_421 = 0;
  int n_422 = 0;
  int n_555 = 0;
  for (int u = 0; u < 12; ++u) {
    const unsigned int cn_mask = adj[u];
    const int n_cn = popcount16(cn_mask);
    if (n_cn != 4 && n_cn != 5) {
      return PHASE_OTHER;
    }

    int sum_deg = 0;
    int min_deg = 12;
    int max_deg = 0;
    for (int w = 0; w < 12; ++w) {
      if (cn_mask & (1u << w)) {
        const int deg = popcount16(adj[w] & cn_mask);
        sum_deg += deg;
        if (deg < min_deg)
          min_deg = deg;
        if (deg > max_deg)
          max_deg = deg;
      }
    }
    const int n_bonds = sum_deg >> 1;
    if (n_cn == 4 && n_bonds == 2) {
      if (max_deg == 1 && min_deg == 1) {
        ++n_421;
      } else if (max_deg == 2 && min_deg == 0) {
        ++n_422;
      } else {
        return PHASE_OTHER;
      }
    } else if (n_cn == 5 && n_bonds == 5 && max_deg == 2 && min_deg == 2) {
      ++n_555;
    } else {
      return PHASE_OTHER;
    }
  }

  if (n_421 == 12) {
    return PHASE_FCC;
  }
  if (n_421 == 6 && n_422 == 6) {
    return PHASE_HCP;
  }
  if (n_555 == 12) {
    return PHASE_ICO;
  }
  return PHASE_OTHER;
}

__device__ __forceinline__ int classify_14_bcc(
  const double vx[14], const double vy[14], const double vz[14], const double rc_bond_sq)
{
  unsigned int adj[14] = {0u};
  for (int p = 0; p < 14; ++p) {
    for (int q = p + 1; q < 14; ++q) {
      const double dx = vx[p] - vx[q];
      const double dy = vy[p] - vy[q];
      const double dz = vz[p] - vz[q];
      if (dx * dx + dy * dy + dz * dz <= rc_bond_sq) {
        adj[p] |= (1u << q);
        adj[q] |= (1u << p);
      }
    }
  }

  int n_666 = 0;
  int n_444 = 0;
  for (int u = 0; u < 14; ++u) {
    const unsigned int cn_mask = adj[u];
    const int n_cn = popcount16(cn_mask);
    if (n_cn != 4 && n_cn != 6) {
      return PHASE_OTHER;
    }

    int sum_deg = 0;
    int min_deg = 14;
    int max_deg = 0;
    for (int w = 0; w < 14; ++w) {
      if (cn_mask & (1u << w)) {
        const int deg = popcount16(adj[w] & cn_mask);
        sum_deg += deg;
        if (deg < min_deg)
          min_deg = deg;
        if (deg > max_deg)
          max_deg = deg;
      }
    }
    const int n_bonds = sum_deg >> 1;
    if (n_cn == 4 && n_bonds == 4 && max_deg == 2 && min_deg == 2) {
      ++n_444;
    } else if (
      n_cn == 6 && n_bonds == 6 && max_deg == 2 && min_deg == 2 &&
      is_connected_6_cycle(cn_mask, adj, 14)) {
      ++n_666;
    } else {
      return PHASE_OTHER;
    }
  }

  return (n_666 == 8 && n_444 == 6) ? PHASE_BCC : PHASE_OTHER;
}

__device__ __forceinline__ void insert_sorted_neighbor(
  const int max_keep,
  int& count,
  double* d2_arr,
  int* id_arr,
  double* vx_arr,
  double* vy_arr,
  double* vz_arr,
  const double d2,
  const int n2,
  const double dx,
  const double dy,
  const double dz)
{
  int pos = count;
  for (int k = 0; k < count; ++k) {
    if (d2 < d2_arr[k] - CNA_TIE_TOL || (fabs(d2 - d2_arr[k]) <= CNA_TIE_TOL && n2 < id_arr[k])) {
      pos = k;
      break;
    }
  }
  if (pos >= max_keep) {
    return;
  }
  const int new_count = (count < max_keep) ? (count + 1) : max_keep;
  for (int k = new_count - 1; k > pos; --k) {
    d2_arr[k] = d2_arr[k - 1];
    id_arr[k] = id_arr[k - 1];
    vx_arr[k] = vx_arr[k - 1];
    vy_arr[k] = vy_arr[k - 1];
    vz_arr[k] = vz_arr[k - 1];
  }
  d2_arr[pos] = d2;
  id_arr[pos] = n2;
  vx_arr[pos] = dx;
  vy_arr[pos] = dy;
  vz_arr[pos] = dz;
  count = new_count;
}

__global__ void gpu_find_nn4(
  const int N,
  const double rc_max_sq,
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
  int* nn4_count,
  int* nn4_idx,
  double* nn4_vec)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  int cell_id, cell_id_x, cell_id_y, cell_id_z;
  find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

  int i_begin, i_end, j_begin, j_end, k_begin, k_end;
  get_neighbor_cell_offset_range(box.pbc_x, nx, i_begin, i_end);
  get_neighbor_cell_offset_range(box.pbc_y, ny, j_begin, j_end);
  get_neighbor_cell_offset_range(box.pbc_z, nz, k_begin, k_end);

  int count = 0;
  double d2_arr[4];
  int id_arr[4];
  double vx_arr[4];
  double vy_arr[4];
  double vz_arr[4];

  for (int k = k_begin; k < k_end; ++k) {
    int cz = cell_id_z + k;
    if (cz < 0)
      cz += nz;
    if (cz >= nz)
      cz -= nz;
    for (int j = j_begin; j < j_end; ++j) {
      int cy = cell_id_y + j;
      if (cy < 0)
        cy += ny;
      if (cy >= ny)
        cy -= ny;
      for (int i = i_begin; i < i_end; ++i) {
        int cx = cell_id_x + i;
        if (cx < 0)
          cx += nx;
        if (cx >= nx)
          cx -= nx;
        const int neighbor_cell = cx + nx * cy + nx * ny * cz;
        const int num_in_cell = cell_counts[neighbor_cell];
        const int offset = cell_count_sum[neighbor_cell];

        for (int m = 0; m < num_in_cell; ++m) {
          const int n2 = cell_contents[offset + m];
          if (n1 == n2) {
            continue;
          }
          double dx = x[n2] - x1;
          double dy = y[n2] - y1;
          double dz = z[n2] - z1;
          apply_mic(box, dx, dy, dz);
          const double d2 = dx * dx + dy * dy + dz * dz;
          if (!(d2 > 0.0 && d2 <= rc_max_sq)) {
            continue;
          }
          insert_sorted_neighbor(
            4, count, d2_arr, id_arr, vx_arr, vy_arr, vz_arr, d2, n2, dx, dy, dz);
        }
      }
    }
  }

  nn4_count[n1] = count;
  for (int a = 0; a < count; ++a) {
    nn4_idx[n1 * 4 + a] = id_arr[a];
    const int base = (n1 * 4 + a) * 3;
    nn4_vec[base + 0] = vx_arr[a];
    nn4_vec[base + 1] = vy_arr[a];
    nn4_vec[base + 2] = vz_arr[a];
  }
}

__global__ void gpu_compute_cna(
  const int N,
  const int num_selected,
  const int* __restrict__ selected_atoms,
  const bool adaptive,
  const bool diamond,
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
  const int* __restrict__ nn4_count,
  const int* __restrict__ nn4_idx,
  const double* __restrict__ nn4_vec,
  int* phase_counts)
{
  __shared__ int s_counts[MAX_CNA_PHASES];
  const int num_phases = diamond ? MAX_CNA_PHASES : 5;
  for (int idx = threadIdx.x; idx < num_phases; idx += blockDim.x) {
    s_counts[idx] = 0;
  }
  __syncthreads();

  const int sel_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (sel_idx < num_selected) {
    const int n1 = (selected_atoms != nullptr) ? selected_atoms[sel_idx] : sel_idx;
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id, cell_id_x, cell_id_y, cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int i_begin, i_end, j_begin, j_end, k_begin, k_end;
    get_neighbor_cell_offset_range(box.pbc_x, nx, i_begin, i_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, j_begin, j_end);
    get_neighbor_cell_offset_range(box.pbc_z, nz, k_begin, k_end);

    int count = 0;
    bool overflow_cutoff = false;
    double d2_arr[MAX_CNA_NEIGHBORS];
    int id_arr[MAX_CNA_NEIGHBORS];
    double vx_arr[MAX_CNA_NEIGHBORS];
    double vy_arr[MAX_CNA_NEIGHBORS];
    double vz_arr[MAX_CNA_NEIGHBORS];

    for (int k = k_begin; k < k_end && !overflow_cutoff; ++k) {
      int cz = cell_id_z + k;
      if (cz < 0)
        cz += nz;
      if (cz >= nz)
        cz -= nz;
      for (int j = j_begin; j < j_end && !overflow_cutoff; ++j) {
        int cy = cell_id_y + j;
        if (cy < 0)
          cy += ny;
        if (cy >= ny)
          cy -= ny;
        for (int i = i_begin; i < i_end && !overflow_cutoff; ++i) {
          int cx = cell_id_x + i;
          if (cx < 0)
            cx += nx;
          if (cx >= nx)
            cx -= nx;
          const int neighbor_cell = cx + nx * cy + nx * ny * cz;
          const int num_in_cell = cell_counts[neighbor_cell];
          const int offset = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_in_cell; ++m) {
            const int n2 = cell_contents[offset + m];
            if (n1 == n2) {
              continue;
            }
            double dx = x[n2] - x1;
            double dy = y[n2] - y1;
            double dz = z[n2] - z1;
            apply_mic(box, dx, dy, dz);
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (!(d2 > 0.0 && d2 <= rc_sq)) {
              continue;
            }
            if (!adaptive) {
              if (count >= MAX_CNA_NEIGHBORS) {
                overflow_cutoff = true;
                break;
              }
              d2_arr[count] = d2;
              id_arr[count] = n2;
              vx_arr[count] = dx;
              vy_arr[count] = dy;
              vz_arr[count] = dz;
              ++count;
            } else {
              insert_sorted_neighbor(
                MAX_CNA_NEIGHBORS,
                count,
                d2_arr,
                id_arr,
                vx_arr,
                vy_arr,
                vz_arr,
                d2,
                n2,
                dx,
                dy,
                dz);
            }
          }
        }
      }
    }

    int phase = PHASE_OTHER;

    if (!adaptive) {
      if (!overflow_cutoff) {
        if (count == 12) {
          phase = classify_12_shell(vx_arr, vy_arr, vz_arr, rc_sq);
        } else if (count == 14) {
          phase = classify_14_bcc(vx_arr, vy_arr, vz_arr, rc_sq);
        }
      }
    } else {
      if (diamond && count >= 4 && nn4_count[n1] >= 4) {
        bool valid_dia = true;
        double sec_vx[12];
        double sec_vy[12];
        double sec_vz[12];
        int out_k = 0;

        for (int a = 0; a < 4 && valid_dia; ++a) {
          const int nb = nn4_idx[n1 * 4 + a];
          const int base_i = (n1 * 4 + a) * 3;
          const double d_ix = nn4_vec[base_i + 0];
          const double d_iy = nn4_vec[base_i + 1];
          const double d_iz = nn4_vec[base_i + 2];

          if (nn4_count[nb] < 4) {
            valid_dia = false;
            break;
          }

          int back_pos = -1;
          for (int b = 0; b < 4; ++b) {
            if (nn4_idx[nb * 4 + b] == n1) {
              const int base_nb = (nb * 4 + b) * 3;
              const double rx = nn4_vec[base_nb + 0] + d_ix;
              const double ry = nn4_vec[base_nb + 1] + d_iy;
              const double rz = nn4_vec[base_nb + 2] + d_iz;
              if (rx * rx + ry * ry + rz * rz <= 1.0e-8) {
                back_pos = b;
                break;
              }
            }
          }
          if (back_pos < 0) {
            valid_dia = false;
            break;
          }

          for (int b = 0; b < 4; ++b) {
            if (b == back_pos) {
              continue;
            }
            const int base_nb = (nb * 4 + b) * 3;
            const double wx = d_ix + nn4_vec[base_nb + 0];
            const double wy = d_iy + nn4_vec[base_nb + 1];
            const double wz = d_iz + nn4_vec[base_nb + 2];
            if (wx * wx + wy * wy + wz * wz <= 1.0e-8) {
              valid_dia = false;
              break;
            }
            sec_vx[out_k] = wx;
            sec_vy[out_k] = wy;
            sec_vz[out_k] = wz;
            ++out_k;
          }
        }

        if (valid_dia && out_k == 12) {
          bool pairwise_distinct = true;
          for (int p = 0; p < 12 && pairwise_distinct; ++p) {
            for (int q = p + 1; q < 12; ++q) {
              const double dx = sec_vx[p] - sec_vx[q];
              const double dy = sec_vy[p] - sec_vy[q];
              const double dz = sec_vz[p] - sec_vz[q];
              if (dx * dx + dy * dy + dz * dz <= 1.0e-8) {
                pairwise_distinct = false;
                break;
              }
            }
          }
          if (pairwise_distinct) {
            double sum_r2nn = 0.0;
            for (int p = 0; p < 12; ++p) {
              sum_r2nn +=
                sqrt(sec_vx[p] * sec_vx[p] + sec_vy[p] * sec_vy[p] + sec_vz[p] * sec_vz[p]);
            }
            const double rc_dia = CNA_12_FACTOR * (sum_r2nn / 12.0);
            const int dia_12 = classify_12_shell(sec_vx, sec_vy, sec_vz, rc_dia * rc_dia);
            if (dia_12 == PHASE_FCC) {
              phase = PHASE_CUBIC_DIAMOND;
            } else if (dia_12 == PHASE_HCP) {
              phase = PHASE_HEX_DIAMOND;
            }
          }
        }
      }

      if (phase == PHASE_OTHER && count >= 12) {
        double r_vals[MAX_CNA_NEIGHBORS];
        for (int p = 0; p < count; ++p) {
          r_vals[p] = sqrt(d2_arr[p]);
        }
        double sum_r12 = 0.0;
        for (int p = 0; p < 12; ++p) {
          sum_r12 += r_vals[p];
        }
        const double rc_12 = CNA_12_FACTOR * (sum_r12 / 12.0);
        phase = classify_12_shell(vx_arr, vy_arr, vz_arr, rc_12 * rc_12);

        if (phase == PHASE_OTHER && count >= 14) {
          double sum_bcc_1 = 0.0;
          double sum_bcc_2 = 0.0;
          for (int p = 0; p < 8; ++p) {
            sum_bcc_1 += r_vals[p];
          }
          for (int p = 8; p < 14; ++p) {
            sum_bcc_2 += r_vals[p];
          }
          const double a_est = (sum_bcc_1 * CNA_INV_SQRT3_HALF + sum_bcc_2) / 14.0;
          const double rc_bcc = CNA_12_FACTOR * a_est;
          phase = classify_14_bcc(vx_arr, vy_arr, vz_arr, rc_bcc * rc_bcc);
        }
      }
    }

    atomicAdd(&s_counts[phase], 1);
  }

  __syncthreads();
  for (int idx = threadIdx.x; idx < num_phases; idx += blockDim.x) {
    if (s_counts[idx] > 0) {
      atomicAdd(&phase_counts[idx], s_counts[idx]);
    }
  }
}
} // namespace

void CNA::find_cna(
  const int N,
  Box& box,
  const GPU_Vector<double>& position,
  const int num_selected,
  const int* selected_atoms)
{
  Box cell_box = box;
  int num_bins[3];
  prepare_cna_cell_grid(cell_box, rc_, num_bins);

  const int num_phases = diamond_ ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  CHECK(gpuMemset(phase_counts_.data(), 0, sizeof(int) * num_phases));
  if (num_selected <= 0 || N <= 0) {
    return;
  }

  const double rc_cell_list = 0.5 * rc_;
  const double rc_inv_cell_list = 1.0 / rc_cell_list;

  find_cell_list(
    rc_cell_list,
    num_bins,
    cell_box,
    position,
    cell_scan_,
    cell_count_,
    cell_count_sum_,
    cell_contents_);

  if (adaptive_ && diamond_) {
    gpu_find_nn4<<<(N - 1) / 256 + 1, 256>>>(
      N,
      rc_ * rc_,
      cell_box,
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
      nn4_count_.data(),
      nn4_idx_.data(),
      nn4_vec_.data());
    GPU_CHECK_KERNEL
  }

  gpu_compute_cna<<<(num_selected - 1) / 256 + 1, 256>>>(
    N,
    num_selected,
    selected_atoms,
    adaptive_,
    diamond_,
    rc_ * rc_,
    cell_box,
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
    diamond_ ? nn4_count_.data() : nullptr,
    diamond_ ? nn4_idx_.data() : nullptr,
    diamond_ ? nn4_vec_.data() : nullptr,
    phase_counts_.data());
  GPU_CHECK_KERNEL
}

void CNA::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (sampling_interval_ > number_of_steps) {
    PRINT_INPUT_ERROR("CNA sampling interval should not exceed the number of MD steps.\n");
  }
  Box cell_box = box;
  int num_bins[3];
  prepare_cna_cell_grid(cell_box, rc_, num_bins);

  const int num_phases = diamond_ ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  phase_counts_.resize(num_phases, 0);
  cell_count_.resize(atom.number_of_atoms);
  cell_count_sum_.resize(atom.number_of_atoms);
  cell_contents_.resize(atom.number_of_atoms);

  if (adaptive_ && diamond_) {
    nn4_count_.resize(atom.number_of_atoms, 0);
    nn4_idx_.resize(atom.number_of_atoms * 4, -1);
    nn4_vec_.resize(atom.number_of_atoms * 12, 0.0);
  }

  fid_ = my_fopen("cna.out", "a");
  if (adaptive_) {
    fprintf(fid_, "# compute_cna %d adaptive rc_max %.15g", sampling_interval_, rc_);
    if (diamond_) {
      fprintf(fid_, " diamond");
    }
  } else {
    fprintf(fid_, "# compute_cna %d cutoff %.15g", sampling_interval_, rc_);
  }
  if (grouping_method_ >= 0) {
    fprintf(fid_, " group %d %d", grouping_method_, group_id_);
  }
  if (diamond_) {
    fprintf(fid_, "\n# step OTHER FCC HCP BCC ICO CUBIC_DIAMOND HEX_DIAMOND\n");
  } else {
    fprintf(fid_, "\n# step OTHER FCC HCP BCC ICO\n");
  }
  fflush(fid_);
}

void CNA::end_of_step(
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

  int num_selected = atom.number_of_atoms;
  const int* selected_atoms = nullptr;
  if (grouping_method_ >= 0) {
    num_selected = group[grouping_method_].cpu_size[group_id_];
    selected_atoms =
      group[grouping_method_].contents.data() + group[grouping_method_].cpu_size_sum[group_id_];
  }

  find_cna(
    atom.number_of_atoms,
    box,
    is_pimd(integrate.get_type()) ? atom.position_beads[0] : atom.position_per_atom,
    num_selected,
    selected_atoms);

  const int num_phases = diamond_ ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  std::vector<int> h_counts(num_phases, 0);
  phase_counts_.copy_to_host(h_counts.data());

  fprintf(fid_, "%d", step + 1);
  for (int p = 0; p < num_phases; ++p) {
    fprintf(fid_, " %d", h_counts[p]);
  }
  fprintf(fid_, "\n");
  fflush(fid_);
}

void CNA::post_run(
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

CNA::CNA(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  parse(tokens, groups);
  action_name = "compute_cna";
}

void CNA::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  printf("Compute Common Neighbor Analysis (CNA).\n");
  const int num_param = static_cast<int>(tokens.size());
  if (num_param < 3) {
    PRINT_INPUT_ERROR("compute_cna should have at least 2 parameters.\n");
  }

  if (!is_valid_int(tokens[1].c_str(), &sampling_interval_)) {
    PRINT_INPUT_ERROR("sampling interval for compute_cna should be an integer.\n");
  }
  if (sampling_interval_ <= 0) {
    PRINT_INPUT_ERROR("sampling interval for compute_cna should be positive.\n");
  }
  printf("    CNA sample interval is %d steps.\n", sampling_interval_);

  int k = 3;
  if (tokens[2] == "adaptive") {
    adaptive_ = true;
    rc_ = 6.0;
    printf("    mode is adaptive CNA.\n");
  } else if (tokens[2] == "cutoff") {
    adaptive_ = false;
    if (num_param < 4) {
      PRINT_INPUT_ERROR("cutoff mode in compute_cna requires a cutoff distance.\n");
    }
    if (!is_valid_real(tokens[3].c_str(), &rc_)) {
      PRINT_INPUT_ERROR("radial cutoff for compute_cna should be a number.\n");
    }
    if (rc_ <= 0.0) {
      PRINT_INPUT_ERROR("radial cutoff for compute_cna should be positive.\n");
    }
    printf("    mode is fixed-cutoff CNA with rc = %g A.\n", rc_);
    k = 4;
  } else {
    PRINT_INPUT_ERROR("mode for compute_cna should be 'adaptive' or 'cutoff'.\n");
  }

  bool rc_max_set = false;
  bool diamond_set = false;
  bool group_set = false;

  while (k < num_param) {
    if (tokens[k] == "rc_max") {
      if (!adaptive_) {
        PRINT_INPUT_ERROR("Option 'rc_max' is only valid in adaptive mode of compute_cna.\n");
      }
      if (rc_max_set) {
        PRINT_INPUT_ERROR("Option 'rc_max' is specified more than once in compute_cna.\n");
      }
      if (k + 1 >= num_param || !is_valid_real(tokens[k + 1].c_str(), &rc_)) {
        PRINT_INPUT_ERROR("rc_max for compute_cna should be a number.\n");
      }
      if (rc_ <= 0.0) {
        PRINT_INPUT_ERROR("rc_max for compute_cna should be positive.\n");
      }
      rc_max_set = true;
      printf("    search radius upper bound rc_max = %g A.\n", rc_);
      k += 2;
    } else if (tokens[k] == "diamond") {
      if (!adaptive_) {
        PRINT_INPUT_ERROR("Option 'diamond' is only valid in adaptive mode of compute_cna.\n");
      }
      if (diamond_set) {
        PRINT_INPUT_ERROR("Option 'diamond' is specified more than once in compute_cna.\n");
      }
      diamond_ = true;
      diamond_set = true;
      printf("    extended diamond identification is enabled.\n");
      k += 1;
    } else if (tokens[k] == "group") {
      if (group_set) {
        PRINT_INPUT_ERROR("Option 'group' is specified more than once in compute_cna.\n");
      }
      parse_group(tokens, false, groups, k, grouping_method_, group_id_);
      group_set = true;
      k += 1;
    } else {
      PRINT_INPUT_ERROR("Unrecognized argument in compute_cna.\n");
    }
  }
}
