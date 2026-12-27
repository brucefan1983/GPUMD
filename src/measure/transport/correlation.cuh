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

#include "model/local_atoms.cuh"
#include "utilities/gpu_vector.cuh"
#include <initializer_list>
#include <vector>

struct Correlation_Series {
  int count;
  double *x, *y, *z;
  double *sum_x, *sum_y, *sum_z;

  void store(int step, const GPU_Vector<double>& values, const int* ids) const;
  void find_msd(int steps, int step, gpuStream_t stream = nullptr) const;
  void find_vac(int steps, int step, const double* mass, gpuStream_t stream = nullptr) const;
};

class CorrelationHistory
{
public:
  void initialize(
    const Local_Atom_Range& atoms,
    int steps,
    const std::vector<Group>& groups,
    int method,
    int group,
    bool mass_weighted = false,
    int direction = -1);
  void initialize(const Local_Atom_Range& atoms, int steps, const std::vector<int>& ids);
  int origins() const { return origins_; }
  void sample_position(const Atom& atom, int index) { sample(atom, index, true); }
  void sample_velocity(const Atom& atom, int index) { sample(atom, index, false); }
  void read(std::initializer_list<std::vector<double>*> components);

private:
  struct Block {
    MultiGPU::Sample_Block output{};
    int group = 0;
    size_t count = 0;
    gpuStream_t stream = nullptr;
    GPU_Vector<double> mass;
    GPU_Vector<double> frame[6];
    GPU_Vector<double> sum;

    void allocate(size_t n, int steps, int groups, bool heat);
    Correlation_Series series(size_t offset, size_t result, int n);
    void load_mass(const Atom& atom, const int* ids);
    void read(std::initializer_list<std::vector<double>*> components, size_t size);
    void store_k(const Atom& atom, int direction, int n, size_t offset, const int* ids);
    void correlate(
      bool position, int direction, int steps, int step, int n, size_t start, size_t result);
    void find_k(int steps, int step, int n, size_t start, size_t result);
  };

  MultiGPU* devices_ = nullptr;
  MultiGPU::Atom_Samples samples_;
  std::vector<Block> blocks_;
  Block single_;
  const Group* all_groups_ = nullptr;
  Group_Selection selected_{};
  GPU_Vector<int> ids_;
  int steps_ = 0;
  int origins_ = 0;
  int direction_ = -1;
  int first_group() const { return all_groups_ && direction_ >= 0 ? 1 : 0; }
  int group_count() const { return all_groups_ ? all_groups_->number : 1; }
  void initialize_blocks(
    const std::vector<Group>& groups, int method, int group, const std::vector<double>* mass);
  void sample_blocks(bool position, int step, bool ready);
  void read_blocks(std::initializer_list<std::vector<double>*> components, size_t size);
  void add_group(int group, int n, const int* ids, const std::vector<double>* mass);
  void sample(const Atom& atom, int sample, bool position);
};
