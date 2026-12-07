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

#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

class Parameters;

class Dataset
{
public:
  struct Neighbor {
    int i;
    int j;
    int sx;
    int sy;
    int sz;
    double dx;
    double dy;
    double dz;
    double r;
  };

  struct Atom {
    int type = -1;
    std::array<double, 3> position;
  };

  struct Structure {
    int num_atoms = 0;
    std::array<std::array<double, 3>, 3> lattice{};
    std::vector<Atom> atoms;
  };

  Structure structure_;
  std::vector<std::array<double, 3>> kpoints_;
  std::vector<std::array<double, 3>> kpoints_cart_;
  std::vector<std::vector<double>> bands_;

  std::vector<Neighbor> neighbors_radial_;
  std::vector<Neighbor> neighbors_angular_;
  std::vector<Neighbor> hopping_bonds_;

private:
  friend class DatasetCollection;
  Dataset() = default;
  void build_cartesian_kpoints();
  void build_neighbors(const Parameters& para, double volume);
};

class DatasetCollection
{
public:
  DatasetCollection(const Parameters& para, const std::string& filename);

  int size() const { return static_cast<int>(structures_.size()); }
  const Dataset& operator[](int i) const { return structures_[i]; }
  void print_summary(const char* title) const;
  void resolve_prediction_band_range(Parameters& para);
  bool has_reference() const { return !structures_.empty() && !structures_.front().bands_.empty(); }

  class Batch
  {
  public:
    Batch(const Parameters& para, const DatasetCollection& dataset);
    int next();
    int estimated_steps_per_epoch() const;
    const std::vector<int>& k_indices(int s) const { return k_indices_[s]; }

  private:
    std::vector<int> structure_permutation_;
    std::size_t structure_cursor_ = 0;
    std::mt19937 structure_rng_;
    std::vector<std::vector<int>> k_permutations_;
    std::vector<std::size_t> k_cursors_;
    std::vector<std::mt19937> k_rngs_;
    std::vector<std::vector<int>> k_indices_;
  };

private:
  std::vector<Dataset> structures_;
};
