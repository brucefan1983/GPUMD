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
#include "utilities/gpu_vector.cuh"

class MeamNeighborReference
{
public:
  bool expired(
    const int atoms,
    const Box& box,
    const GPU_Vector<double>& position,
    double skin,
    double deformation_range,
    const GPU_Vector<int>* species = nullptr);
  void save(
    const Box& box, const GPU_Vector<double>& position, const GPU_Vector<int>* species = nullptr);
  void resize(size_t positions, size_t species = 0);
  size_t position_size() const { return reference_position.size(); }
  void invalidate() { ready = false; }

private:
  Box reference_box;
  GPU_Vector<double> reference_position;
  GPU_Vector<int> reference_species, rebuild;
  bool ready = false;
};

class MeamNeighborList
{
public:
  static constexpr double compact_skin = 0.35;

  bool update(
    const int n,
    Box& box,
    const GPU_Vector<double>& position,
    double screening_radius,
    double near_radius);

  const int* atom_indices() const { return atoms.data(); }
  const int* near_counts_data() const { return near_counts.data(); }
  const size_t* row_offsets() const { return offsets.data(); }
  const size_t* reverse_indices() const { return reverse.data(); }
  size_t entry_count() const { return entries; }
  size_t entry_capacity() const { return atoms.size(); }

private:
  int get_candidate_capacity(
    const int n, Box& box, const GPU_Vector<double>& position, double shared_radius);

  GPU_Vector<int> atoms, near_counts;
  GPU_Vector<size_t> offsets, reverse;
  size_t entries = 0;
  GPU_Vector<size_t> counts;
  MeamNeighborReference reference;
  GPU_Exclusive_Scan cell_scan;
  GPU_Vector<int> cell_counts, cell_offsets, cell_atoms, max_candidates, error;
};
