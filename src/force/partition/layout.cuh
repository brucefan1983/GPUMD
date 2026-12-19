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

#pragma once
#include <climits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GPUMD_LAYOUT_HD __host__ __device__
#else
#define GPUMD_LAYOUT_HD
#endif

struct PartitionLayout {
  struct Slice {
    int global_offset;
    int local_end;
  };

  Slice owned;
  Slice inner_left;
  Slice inner_right;
  Slice outer_left;
  Slice outer_right;
  int first_bin;
  int num_cells;

  GPUMD_LAYOUT_HD static PartitionLayout full(int n, int cells = 0)
  {
    const Slice all = {0, n};
    return {all, all, all, all, all, 0, cells};
  }

  int num_owned() const { return owned.local_end; }
  int num_centers() const { return inner_right.local_end; }
  int num_local() const { return outer_right.local_end; }

  GPUMD_LAYOUT_HD int source_index(int i) const
  {
    if (i < owned.local_end)
      return i + owned.global_offset;
    if (i < inner_left.local_end)
      return i + inner_left.global_offset;
    if (i < inner_right.local_end)
      return i + inner_right.global_offset;
    if (i < outer_left.local_end)
      return i + outer_left.global_offset;
    return i + outer_right.global_offset;
  }

  GPUMD_LAYOUT_HD static int local_bin(int bin, int first, int bins)
  {
    const int index = bin - first;
    return index < 0 ? index + bins : index;
  }
};

class SlabGrid
{
public:
  SlabGrid(int direction, int partitions) : direction_(direction), partitions_(partitions) {}

  SlabGrid(const int* num_bins, int direction, int partitions, double cell_size)
    : SlabGrid(direction, partitions)
  {
    set_bins(num_bins, cell_size);
  }

  void set_bins(const int* num_bins, double cell_size)
  {
    cell_size_ = cell_size;
    for (int d = 0; d < 3; ++d)
      num_bins_[d] = num_bins[d];
    if (direction_ < 0) {
      direction_ = num_bins[0] >= num_bins[2] ? 0 : 2;
      if (num_bins[1] >= num_bins[direction_])
        direction_ = 1;
    }
    num_cells_ = 1;
    for (int d = 0; d < 3; ++d) {
      if (num_bins[d] <= 0 || num_cells_ > INT_MAX / num_bins[d]) {
        num_cells_ = 0;
        break;
      }
      num_cells_ *= num_bins[d];
    }
  }

  double cell_size() const { return cell_size_; }
  int direction() const { return direction_; }
  int num_partitions() const { return partitions_; }
  const int* num_bins() const { return num_bins_; }
  int num_cells() const { return num_cells_; }
  int min_width() const { return num_bins_[direction_] / partitions_; }

  GPUMD_LAYOUT_HD int boundary(int p) const
  {
    return static_cast<int>(static_cast<long long>(p) * num_bins_[direction_] / partitions_);
  }

  int owner(int bin) const
  {
    return static_cast<int>(
      ((static_cast<long long>(bin) + 1) * partitions_ - 1) / num_bins_[direction_]);
  }

  GPUMD_LAYOUT_HD PartitionLayout
  layout(int p, int num_atoms, const int* cell_prefix, int inner, int halo) const
  {
    if (partitions_ == 1) {
      return PartitionLayout::full(num_atoms, num_cells_);
    }

    const int bins = num_bins_[direction_];
    const int begin = boundary(p);
    const int end = boundary(p + 1);
    const int left_end = begin == 0 ? bins : begin;
    const int right_begin = end == bins ? 0 : end;
    const int available = bins - (end - begin) - halo;
    const int right_halo = available < halo ? available : halo;
    int count = 0;
    PartitionLayout result;
    result.first_bin = begin < halo ? bins - halo + begin : begin - halo;
    result.num_cells = (end - begin + halo + right_halo) * (num_cells_ / bins);
    result.owned = slice(begin, end, num_atoms, cell_prefix, count);
    result.inner_left = slice(left_end - inner, left_end, num_atoms, cell_prefix, count);
    result.inner_right = slice(right_begin, right_begin + inner, num_atoms, cell_prefix, count);
    result.outer_left = slice(left_end - halo, left_end - inner, num_atoms, cell_prefix, count);
    result.outer_right =
      slice(right_begin + inner, right_begin + right_halo, num_atoms, cell_prefix, count);
    return result;
  }

private:
  GPUMD_LAYOUT_HD PartitionLayout::Slice
  slice(int from, int to, int num_atoms, const int* prefix, int& count) const
  {
    const int bins = num_bins_[direction_];
    const int plane = num_cells_ / bins;
    const int first = from == bins ? num_atoms : prefix[from * plane];
    const int last = to == bins ? num_atoms : prefix[to * plane];
    const int offset = first - count;
    count += last - first;
    return {offset, count};
  }

  int direction_;
  int partitions_;
  int num_bins_[3] = {};
  int num_cells_ = 0;
  double cell_size_ = 0.0;
};

#undef GPUMD_LAYOUT_HD
