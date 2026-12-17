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

struct LocalPartition;

class MeamNeighborReference
{
public:
  void check(
    gpuStream_t stream,
    int* result,
    const int atoms,
    const Box& box,
    const GPU_Vector<double>& position,
    double skin,
    double deformation_range,
    const GPU_Vector<int>* species = nullptr);
  void save(
    const Box& box,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>* species = nullptr,
    gpuStream_t stream = 0);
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

  static void check_box(Box& box, double screening_radius);
  void check(
    const LocalPartition& local,
    const Box& box,
    const GPU_Vector<double>& position,
    double radius,
    int* result);
  void count(
    const LocalPartition& local,
    const Box& box,
    const GPU_Vector<double>& position,
    double radius,
    double near_radius,
    size_t* entries);
  void build(
    const LocalPartition& local,
    const Box& box,
    const GPU_Vector<double>& position,
    double radius,
    double near_radius,
    size_t entries,
    int* error);
  static void validate(int error);

  bool update(
    const LocalPartition& local,
    Box& box,
    const GPU_Vector<double>& position,
    double screening_radius,
    double near_radius);

  void invalidate() { reference_.invalidate(); }
  const int* atom_indices() const { return atoms_.data(); }
  const int* near_counts_data() const { return near_counts_.data(); }
  const size_t* row_offsets() const { return offsets_.data(); }
  const size_t* reverse_indices() const { return reverse_.data(); }
  size_t entry_count() const { return entries_; }
  size_t entry_capacity() const { return atoms_.size(); }

private:
  void pack(
    gpuStream_t stream,
    bool fill,
    int centers,
    const Box& box,
    const GPU_Vector<double>& position,
    const GPU_Vector<int>& nn,
    const GPU_Vector<int>& nl,
    double radius,
    double near_radius);

  GPU_Exclusive_Scan scan_;
  GPU_Vector<int> atoms_, near_counts_, error_;
  GPU_Vector<size_t> offsets_, reverse_;
  size_t entries_ = 0;
  GPU_Vector<size_t> counts_;
  MeamNeighborReference reference_;
};
