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
#include <cmath>
#include <cstddef>
#include <limits>

namespace
{
enum Phase : int {
  PHASE_OTHER = 0,
  PHASE_FCC,
  PHASE_HCP,
  PHASE_BCC,
  PHASE_ICO,
  PHASE_CUBIC_DIAMOND,
  PHASE_HEX_DIAMOND,
  NUM_DIAMOND_PHASES,
};

constexpr int NUM_BASE_PHASES = PHASE_ICO + 1;
constexpr const char* PHASE_NAMES[NUM_DIAMOND_PHASES] = {
  "OTHER", "FCC", "HCP", "BCC", "ICO", "CUBIC_DIAMOND", "HEX_DIAMOND"};
constexpr int MAX_CNA_NEIGHBORS = 14;
constexpr double CNA_12_FACTOR = 1.2071067811865475;      // (1 + sqrt(2)) / 2
constexpr double CNA_INV_SQRT3_HALF = 1.1547005383792517; // 2 / sqrt(3)
// Cell storage grows with the cell count. Allow at least 2^24 cells, or 64 cells per atom.
constexpr long long MIN_CELL_LIMIT = 1LL << 24;
constexpr long long CELLS_PER_ATOM_LIMIT = 64;

void prepare_cna_cell_grid(Box& box, const double cutoff, const int num_atoms, int num_bins[3])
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

struct Vec3 {
  double x, y, z;
};

struct Positions {
  const double* x;
  const double* y;
  const double* z;
};

struct CellList {
  const int* counts;
  const int* offsets;
  const int* atoms;
  int nx, ny, nz;
  double inverse_width;
  double cutoff_sq;
};

__device__ __forceinline__ Vec3
displacement(const Box& box, const Positions pos, const int from, const int to)
{
  Vec3 d{pos.x[to] - pos.x[from], pos.y[to] - pos.y[from], pos.z[to] - pos.z[from]};
  apply_mic(box, d.x, d.y, d.z);
  return d;
}

__device__ __forceinline__ double norm_squared(const Vec3 v)
{
  return v.x * v.x + v.y * v.y + v.z * v.z;
}

__device__ __forceinline__ Vec3 difference(const Vec3 a, const Vec3 b)
{
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ __forceinline__ void
build_bond_graph(const Vec3* shell, const int size, const double cutoff_sq, unsigned int* adjacency)
{
  for (int p = 0; p < size; ++p) {
    for (int q = p + 1; q < size; ++q) {
      // Both vectors already refer to the same center and periodic image.
      if (norm_squared(difference(shell[p], shell[q])) <= cutoff_sq) {
        adjacency[p] |= 1u << q;
        adjacency[q] |= 1u << p;
      }
    }
  }
}

// Return the number of bonds in the largest connected bond set among the common neighbors
// when it identifies a 421, 422, 444, 555, or 666 signature, and 0 otherwise.
__device__ __forceinline__ int common_neighbor_bond_signature(
  const unsigned int* adjacency,
  const unsigned int common,
  const int n_common,
  const int expected_bonds)
{
  int degree_sum = 0;
  bool all_degree_two = true;
  unsigned int bonded = 0u;
  for (unsigned int remaining = common; remaining; remaining &= remaining - 1) {
    const int node = __ffs(remaining) - 1;
    const int degree = __popc(adjacency[node] & common);
    degree_sum += degree;
    all_degree_two &= degree == 2;
    if (degree > 0) {
      bonded |= 1u << node;
    }
  }
  if (degree_sum != 2 * expected_bonds) {
    return 0;
  }
  if (expected_bonds == 2) {
    // Two separate edges touch four vertices. A connected pair touches three.
    return __popc(bonded) == 4 ? 1 : 2;
  }
  // A graph of fewer than six vertices with every degree equal to two is one cycle.
  if (all_degree_two && n_common < 6) {
    return expected_bonds;
  }

  // For the 444, 555 and 666 signatures, all bonds must be in the same component.
  // Isolated common neighbors do not contribute to that component.
  unsigned int reached = bonded & (0u - bonded);
  for (unsigned int frontier = reached; frontier;) {
    const int node = __ffs(frontier) - 1;
    const unsigned int next = (adjacency[node] & bonded) & ~reached;
    reached |= next;
    frontier = (frontier & (frontier - 1)) | next;
  }
  return reached == bonded ? expected_bonds : 0;
}

__device__ __forceinline__ int classify_12_shell(const Vec3* shell, const double cutoff_sq)
{
  unsigned int adjacency[12] = {};
  build_bond_graph(shell, 12, cutoff_sq, adjacency);
  int n_421 = 0;
  int n_422 = 0;
  int n_555 = 0;
  for (int i = 0; i < 12; ++i) {
    const unsigned int common = adjacency[i];
    const int n_common = __popc(common);
    if (n_common == 4) {
      const int l_max = common_neighbor_bond_signature(adjacency, common, 4, 2);
      if (l_max == 1) {
        ++n_421;
      } else if (l_max == 2) {
        ++n_422;
      } else {
        return PHASE_OTHER;
      }
    } else if (n_common == 5 && common_neighbor_bond_signature(adjacency, common, 5, 5) == 5) {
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
  return n_555 == 12 ? PHASE_ICO : PHASE_OTHER;
}

__device__ __forceinline__ int classify_14_shell(const Vec3* shell, const double cutoff_sq)
{
  unsigned int adjacency[14] = {};
  build_bond_graph(shell, 14, cutoff_sq, adjacency);
  int n_444 = 0;
  int n_666 = 0;
  for (int i = 0; i < 14; ++i) {
    const unsigned int common = adjacency[i];
    const int n_common = __popc(common);
    if (n_common == 4 && common_neighbor_bond_signature(adjacency, common, 4, 4) == 4) {
      ++n_444;
    } else if (n_common == 6 && common_neighbor_bond_signature(adjacency, common, 6, 6) == 6) {
      ++n_666;
    } else {
      return PHASE_OTHER;
    }
  }
  return n_444 == 6 && n_666 == 8 ? PHASE_BCC : PHASE_OTHER;
}

__device__ __forceinline__ int offset_cell(const int cell, const int offset, const int bins)
{
  const int index = cell + offset;
  return index < 0 ? index + bins : (index >= bins ? index - bins : index);
}

template <int Capacity, bool Sorted>
__device__ __forceinline__ int find_neighbors(
  const Box& box,
  const Positions pos,
  const CellList cells,
  const int center,
  int (&ids)[Capacity],
  double (&distances_sq)[Capacity])
{
  int cx, cy, cz, cell_id;
  find_cell_id(
    box,
    pos.x[center],
    pos.y[center],
    pos.z[center],
    cells.inverse_width,
    cells.nx,
    cells.ny,
    cells.nz,
    cx,
    cy,
    cz,
    cell_id);
  int x_begin, x_end, y_begin, y_end, z_begin, z_end;
  get_neighbor_cell_offset_range(box.pbc_x, cells.nx, x_begin, x_end);
  get_neighbor_cell_offset_range(box.pbc_y, cells.ny, y_begin, y_end);
  get_neighbor_cell_offset_range(box.pbc_z, cells.nz, z_begin, z_end);

  int count = 0;
  for (int z = z_begin; z < z_end; ++z) {
    const int layer = cells.nx * cells.ny * offset_cell(cz, z, cells.nz);
    for (int y = y_begin; y < y_end; ++y) {
      const int row = layer + cells.nx * offset_cell(cy, y, cells.ny);
      for (int x = x_begin; x < x_end; ++x) {
        const int cell = row + offset_cell(cx, x, cells.nx);
        const int offset = cells.offsets[cell];
        for (int i = offset; i < offset + cells.counts[cell]; ++i) {
          const int neighbor = cells.atoms[i];
          if (neighbor == center) {
            continue;
          }
          const double d2 = norm_squared(displacement(box, pos, center, neighbor));
          if (!(d2 > 0.0 && d2 <= cells.cutoff_sq)) {
            continue;
          }
          if (!Sorted) {
            if (count == Capacity) {
              return Capacity + 1;
            }
            ids[count++] = neighbor;
            continue;
          }

          // Strict lexicographic order makes the result independent of cell-list fill order.
          int rank = count;
          while (rank > 0 && (d2 < distances_sq[rank - 1] ||
                              (d2 == distances_sq[rank - 1] && neighbor < ids[rank - 1]))) {
            --rank;
          }
          if (rank < Capacity) {
            count += count < Capacity;
            for (int j = count - 1; j > rank; --j) {
              ids[j] = ids[j - 1];
              distances_sq[j] = distances_sq[j - 1];
            }
            ids[rank] = neighbor;
            distances_sq[rank] = d2;
          }
        }
      }
    }
  }
  return count;
}

__global__ void gpu_find_nn4(
  const int num_atoms, const Box box, const Positions pos, const CellList cells, int* nn4)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= num_atoms) {
    return;
  }
  double distances_sq[4];
  int ids[4];
  const int count = find_neighbors<4, true>(box, pos, cells, atom, ids, distances_sq);
  int* nearest = nn4 + static_cast<size_t>(atom) * 4;
  for (int i = 0; i < 4; ++i) {
    nearest[i] = i < count ? ids[i] : -1;
  }
}

__device__ __noinline__ int
classify_diamond(const Box& box, const Positions pos, const int center, const int* nn4)
{
  const int* first = nn4 + static_cast<size_t>(center) * 4;
  if (first[3] < 0) {
    return PHASE_OTHER;
  }

  constexpr double coincidence_sq = 1.0e-8;
  Vec3 shell[12];
  int count = 0;
  double radius_sum = 0.0;
  for (int a = 0; a < 4; ++a) {
    const int neighbor = first[a];
    const int* next = nn4 + static_cast<size_t>(neighbor) * 4;
    if (next[3] < 0) {
      return PHASE_OTHER;
    }
    int back = 0;
    while (back < 4 && next[back] != center) {
      ++back;
    }
    if (back == 4) {
      return PHASE_OTHER;
    }

    const Vec3 first_leg = displacement(box, pos, center, neighbor);
    for (int b = 0; b < 4; ++b) {
      if (b == back) {
        continue;
      }
      // Follow both minimum-image legs; rewrapping the sum would change the cage.
      const Vec3 second_leg = displacement(box, pos, neighbor, next[b]);
      const Vec3 second{
        first_leg.x + second_leg.x, first_leg.y + second_leg.y, first_leg.z + second_leg.z};
      const double r2 = norm_squared(second);
      if (r2 <= coincidence_sq) {
        return PHASE_OTHER;
      }
      for (int i = 0; i < count; ++i) {
        if (norm_squared(difference(second, shell[i])) <= coincidence_sq) {
          return PHASE_OTHER;
        }
      }
      shell[count++] = second;
      radius_sum += sqrt(r2);
    }
  }

  const double cutoff = CNA_12_FACTOR * (radius_sum / 12.0);
  const int phase = classify_12_shell(shell, cutoff * cutoff);
  if (phase == PHASE_FCC) {
    return PHASE_CUBIC_DIAMOND;
  }
  return phase == PHASE_HCP ? PHASE_HEX_DIAMOND : PHASE_OTHER;
}

template <bool Adaptive>
__device__ __forceinline__ int
classify_cna(const Box& box, const Positions pos, const CellList cells, const int center)
{
  int ids[MAX_CNA_NEIGHBORS];
  double distances_sq[MAX_CNA_NEIGHBORS];
  const int count =
    find_neighbors<MAX_CNA_NEIGHBORS, Adaptive>(box, pos, cells, center, ids, distances_sq);
  if (Adaptive ? count < 12 : (count != 12 && count != 14)) {
    return PHASE_OTHER;
  }

  Vec3 shell[MAX_CNA_NEIGHBORS];
  for (int i = 0; i < count; ++i) {
    shell[i] = displacement(box, pos, center, ids[i]);
  }
  if (!Adaptive) {
    return count == 12 ? classify_12_shell(shell, cells.cutoff_sq)
                       : classify_14_shell(shell, cells.cutoff_sq);
  }

  double first_eight = 0.0;
  double next_four = 0.0;
  for (int i = 0; i < 8; ++i) {
    first_eight += sqrt(distances_sq[i]);
  }
  for (int i = 8; i < 12; ++i) {
    next_four += sqrt(distances_sq[i]);
  }
  const double cutoff_12 = CNA_12_FACTOR * ((first_eight + next_four) / 12.0);
  const int phase = classify_12_shell(shell, cutoff_12 * cutoff_12);
  if (phase != PHASE_OTHER || count < 14) {
    return phase;
  }

  const double outer = next_four + sqrt(distances_sq[12]) + sqrt(distances_sq[13]);
  const double cutoff_bcc = CNA_12_FACTOR * ((first_eight * CNA_INV_SQRT3_HALF + outer) / 14.0);
  return classify_14_shell(shell, cutoff_bcc * cutoff_bcc);
}

template <bool Adaptive, bool Diamond>
__global__ void gpu_compute_cna(
  const int num_selected,
  const int* __restrict__ selected_atoms,
  const Box box,
  const Positions pos,
  const CellList cells,
  const int* __restrict__ nn4,
  int* phase_counts)
{
  constexpr int num_phases = Diamond ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  __shared__ int counts[num_phases];
  if (threadIdx.x < num_phases) {
    counts[threadIdx.x] = 0;
  }
  __syncthreads();

  const int selected = blockIdx.x * blockDim.x + threadIdx.x;
  if (selected < num_selected) {
    const int center = selected_atoms != nullptr ? selected_atoms[selected] : selected;
    int phase = Diamond ? classify_diamond(box, pos, center, nn4) : PHASE_OTHER;
    if (phase == PHASE_OTHER) {
      phase = classify_cna<Adaptive>(box, pos, cells, center);
    }
    atomicAdd(&counts[phase], 1);
  }

  __syncthreads();
  if (threadIdx.x < num_phases && counts[threadIdx.x] > 0) {
    atomicAdd(&phase_counts[threadIdx.x], counts[threadIdx.x]);
  }
}
} // namespace

void CNA::find_cna(
  const int N,
  const Box& box,
  const GPU_Vector<double>& position,
  const int num_selected,
  const int* selected_atoms,
  Structure_Cells& grid)
{
  Box cell_box = box;
  int num_bins[3];
  prepare_cna_cell_grid(cell_box, rc_, multigpu_ ? multigpu_->number_of_atoms() : N, num_bins);

  const int num_phases = diamond_ ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  CHECK(gpuMemset(phase_counts_.data(), 0, sizeof(int) * num_phases));
  if (num_selected <= 0 || N <= 0) {
    return;
  }

  const double cell_width = 0.5 * rc_;
  find_cell_list(
    N,
    cell_width,
    num_bins,
    cell_box,
    position,
    grid.scan,
    grid.counts,
    grid.offsets,
    grid.contents);
  const Positions pos{
    position.data(), position.data() + N, position.data() + 2 * static_cast<size_t>(N)};
  const CellList cells{
    grid.counts.data(),
    grid.offsets.data(),
    grid.contents.data(),
    num_bins[0],
    num_bins[1],
    num_bins[2],
    1.0 / cell_width,
    rc_ * rc_};

  const int blocks = (num_selected - 1) / 256 + 1;
  if (diamond_) {
    gpu_find_nn4<<<(N - 1) / 256 + 1, 256>>>(N, cell_box, pos, cells, nn4_idx_.data());
    GPU_CHECK_KERNEL
    gpu_compute_cna<true, true><<<blocks, 256>>>(
      num_selected, selected_atoms, cell_box, pos, cells, nn4_idx_.data(), phase_counts_.data());
  } else if (adaptive_) {
    gpu_compute_cna<true, false><<<blocks, 256>>>(
      num_selected, selected_atoms, cell_box, pos, cells, nullptr, phase_counts_.data());
  } else {
    gpu_compute_cna<false, false><<<blocks, 256>>>(
      num_selected, selected_atoms, cell_box, pos, cells, nullptr, phase_counts_.data());
  }
  GPU_CHECK_KERNEL
}

void CNA::pre_run(
  const int number_of_steps,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  Force&)
{
  if (sampling_interval_ > number_of_steps) {
    PRINT_INPUT_ERROR("CNA sampling interval should not exceed the number of MD steps.\n");
  }
  Box cell_box = box;
  int num_bins[3];
  prepare_cna_cell_grid(cell_box, rc_, atom.number_of_atoms, num_bins);

  const int num_phases = diamond_ ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  if (!multigpu_) {
    phase_counts_.resize(num_phases, 0);
    cells_.resize(atom.number_of_atoms);

    if (diamond_) {
      nn4_idx_.resize(static_cast<size_t>(atom.number_of_atoms) * 4);
    }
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
  fprintf(fid_, "\n# step");
  for (int p = 0; p < num_phases; ++p) {
    fprintf(fid_, " %s", PHASE_NAMES[p]);
  }
  fprintf(fid_, "\n");
  fflush(fid_);
}

void CNA::end_of_step(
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

  const int num_phases = diamond_ ? NUM_DIAMOND_PHASES : NUM_BASE_PHASES;
  std::vector<int> h_counts(num_phases);
  if (multigpu_) {
    Structure_Sample sample(*multigpu_, box, diamond_ ? 2 * rc_ : rc_);
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      if (!multigpu_->local_atom(p).number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(multigpu_->device_id(p));
      Structure_Partition part(sample, atom, p);
      if (grouping_method_ >= 0) {
        std::vector<int> selected;
        for (int i : part.owned) {
          if (group[grouping_method_].cpu_label[part.id[i]] == group_id_)
            selected.push_back(i);
        }
        part.centers.resize(selected.size());
        part.centers.copy_from_host(selected.data());
      }
      if (!part.centers.size())
        continue;
      phase_counts_.resize(num_phases);
      if (diamond_)
        nn4_idx_.resize(part.id.size() * 4);
      find_cna(
        part.id.size(), box, part.position, part.centers.size(), part.centers.data(), part.cells);
      add_structure_counts(phase_counts_, h_counts);
    }
  } else {
    int num_selected = atom.number_of_atoms;
    const int* selected_atoms = nullptr;
    if (grouping_method_ >= 0) {
      num_selected = group[grouping_method_].cpu_size[group_id_];
      selected_atoms =
        group[grouping_method_].contents.data() + group[grouping_method_].cpu_size_sum[group_id_];
    }

    const auto& position =
      is_pimd(integrate.get_type()) ? atom.position_beads[0] : atom.position_per_atom;
    find_cna(atom.number_of_atoms, box, position, num_selected, selected_atoms, cells_);

    phase_counts_.copy_to_host(h_counts.data());
  }

  fprintf(fid_, "%d", step + 1);
  for (int p = 0; p < num_phases; ++p) {
    fprintf(fid_, " %d", h_counts[p]);
  }
  fprintf(fid_, "\n");
  fflush(fid_);
}

void CNA::post_run(const int, const double, Integrate&, Atom&, Box&)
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
