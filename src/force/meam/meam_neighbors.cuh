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

#include "model/box.cuh"
#include "utilities/gpu_scan.cuh"

struct Classical_Domain;

class MeamNeighborReference
{
public:
  bool expired(
    const int atoms,
    const Box& box,
    const GPU_Vector<double>& position,
    double skin,
    double deformation_range,
    gpuStream_t stream,
    const GPU_Vector<int>* species = nullptr);
  void save(
    const Box& box,
    const GPU_Vector<double>& position,
    gpuStream_t stream,
    const GPU_Vector<int>* species = nullptr);
  void resize(size_t positions, size_t species = 0);
  size_t position_size() const { return reference_position_.size(); }
  void invalidate() { ready_ = false; }

private:
  Box reference_box_;
  GPU_Vector<double> reference_position_;
  GPU_Vector<int> reference_species_, rebuild_;
  bool ready_ = false;
};

class MeamNeighborList
{
public:
  static constexpr double compact_skin = 0.35;

  bool update(const Classical_Domain& domain, double screening_radius, double near_radius);

  const int* atom_indices() const { return atoms_.data(); }
  const int* near_counts_data() const { return near_counts_.data(); }
  const size_t* row_offsets() const { return offsets_.data(); }
  const size_t* reverse_indices() const { return reverse_.data(); }
  size_t entry_count() const { return entries_; }
  size_t entry_capacity() const { return atoms_.size(); }

private:
  void build_compact(
    int n,
    const Box& box,
    const double* position,
    const int* nn,
    const int* nl,
    size_t candidate_stride,
    double radius,
    double near_radius,
    gpuStream_t stream);

  GPU_Vector<int> atoms_, near_counts_, error_;
  GPU_Vector<size_t> offsets_, reverse_;
  size_t entries_ = 0;
  GPU_Vector<size_t> counts_;
  GPU_Exclusive_Scan scan_;
  MeamNeighborReference reference_;
};
