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

#include "force/neighbor.cuh"
#include "spatial.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

void Structure_Cells::checked_grid(
  Box& box, double cutoff, int num_atoms, int num_bins[3], const char* name)
{
  constexpr long long MIN_CELL_LIMIT = 1LL << 24;
  constexpr long long CELLS_PER_ATOM_LIMIT = 64;
  if (box.is_small_box(cutoff)) {
    PRINT_INPUT_ERROR((std::string() + "The box has a thickness <= 2 " + name +
                       " radial cutoffs in a periodic direction.\n"
                       "Please increase the box size or reduce the " +
                       name + " cutoff.")
                        .c_str());
  }

  const double cell_width = 0.5 * cutoff;
  if (!std::isfinite(1.0 / cell_width)) {
    PRINT_INPUT_ERROR(
      (std::string() + "The " + name + " search cutoff is too small for cell binning.").c_str());
  }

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
    if (!(bins >= 1.0 && bins <= max_bins - 2) || static_cast<int>(bins) > max_cells / num_cells) {
      PRINT_INPUT_ERROR((std::string() + "The " + name +
                         " cell grid exceeds the supported number of bins.\n"
                         "Please increase the " +
                         name + " search cutoff.")
                          .c_str());
    }
    num_cells *= static_cast<int>(bins);
  }

  box.get_num_bins(cell_width, num_bins);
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

Pair_Search Structure_Cells::pairs(double cutoff, Box& box, const GPU_Vector<double>& position)
{
  if (candidates.NN)
    return {candidates, nullptr, nullptr, nullptr, 0, 0, 0, 0};
  int bins[3];
  box.get_num_bins(0.5 * cutoff, bins);
  build(position.size() / 3, 0.5 * cutoff, bins, box, position);
  return {
    {}, counts.data(), offsets.data(), contents.data(), bins[0], bins[1], bins[2], 2.0 / cutoff};
}

void Structure_Cells::build(
  int n,
  double width,
  const int* bins,
  Box& box,
  const GPU_Vector<double>& position,
  gpuStream_t stream)
{
  if (
    !stream && source == position.data() && n == atoms && cell_width == width &&
    std::equal(bins, bins + 3, shape))
    return;
  find_cell_list(n, width, bins, box, position, scan, counts, offsets, contents, nullptr, stream);
  source = stream ? nullptr : position.data();
  atoms = n;
  cell_width = width;
  std::copy_n(bins, 3, shape);
}

void Structure_Cells::neighbors(
  int n,
  double cutoff,
  Box& box,
  const GPU_Vector<double>& position,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  source = nullptr;
  if (!status.size())
    status.resize(1);
  find_neighbor(
    n,
    cutoff,
    box,
    position,
    scan,
    counts,
    offsets,
    contents,
    NN,
    NL,
    status.data(),
    false,
    nullptr,
    false);
}

void Spatial_Search::begin(MultiGPU* gpu)
{
  ready = false;
  use_local = false;
  if (cells) {
    cells->source = nullptr;
    cells->candidates = {};
  }
  if (gpu && parts.empty())
    parts = std::vector<Structure_Partition>(gpu->number_of_partitions());
  for (auto& part : parts) {
    part.ready = false;
    part.cells.source = nullptr;
  }
}

bool Spatial_Search::needs_positions(
  MultiGPU* gpu, const Box& box, double cutoff, Structure_Data::Layout layout)
{
  if (!gpu || ready)
    return false;
  if (layout == Structure_Data::Indexed) {
    use_local = false;
    return true;
  }
  if (!use_local)
    use_local = gpu->can_reuse_positions(box, cutoff);
  return !use_local;
}

Structure_Data Spatial_Search::data(
  MultiGPU* gpu,
  const Atom& atom,
  const Box& box,
  double cutoff,
  int p,
  bool bead,
  gpuStream_t stream)
{
  if (!gpu)
    return {
      atom.type,
      bead ? atom.position_beads[0] : atom.position_per_atom,
      *cells,
      atom.number_of_atoms,
      nullptr,
      nullptr};
  auto& part = parts[p];
  auto& local = gpu->partition(p);
  const int count = local.atom.number_of_atoms;
  part.cells.candidates = {};
  if (use_local && !ready) {
    part.cells.candidates = candidate_list(local.neighbor_manager, count);
    return {local.local_type, local.local_position, part.cells, count, nullptr, &part};
  }
  if (!ready) {
    sample.prepare(*gpu, box, cutoff);
    ready = true;
  }
  if (!part.ready)
    part.prepare(sample, atom, p, count, stream);
  return {part.type, part.position, part.cells, count, part.centers.data(), &part};
}
