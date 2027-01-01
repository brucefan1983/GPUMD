/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is local_atoms of GPUMD.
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
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_stream.cuh"
#include <algorithm>

class TransportBuffer
{
public:
  void initialize(const Local_Atom_Range& atoms, size_t length, const double* initial = nullptr)
  {
    local_.resize(atoms.size());
    for (auto local_atoms : atoms) {
      auto& values = local_[local_atoms.index];
      values.resize(length);
      if (initial)
        values.copy_from_host(initial);
    }
  }

  void initialize_heat(const Local_Atom_Range& atoms, size_t length)
  {
    initialize(atoms, length);
    if (atoms.size() == 1) {
      auto& heat = atoms.global().heat_per_atom;
      const size_t size = size_t(atoms.number_of_atoms()) * 5;
      if (heat.size() < size)
        heat.resize(size);
    }
  }

  void initialize_feedback(const Local_Atom_Range& atoms, size_t components)
  {
    initialize(atoms, components);
    if (atoms.size() > 1)
      feedback_.resize(components);
  }

  int count() const { return local_.size(); }
  GPU_Vector<double>& operator[](int p) { return local_[p]; }

  void sum(std::vector<double>& total)
  {
    total.resize(local_[0].size());
    local_[0].copy_to_host(total.data());
    if (count() == 1) {
      return;
    }
    partial_.resize(total.size());
    for (int p = 1; p < count(); ++p) {
      gpu_detail::Device_Guard guard(local_[p].device_id());
      local_[p].copy_to_host(partial_.data());
      for (size_t i = 0; i < total.size(); ++i) {
        total[i] += partial_[i];
      }
    }
  }

  void sum_frames(const Local_Atom_Range& atoms, int components, double* result)
  {
    total_.resize(local_[0].size());
    atoms.reduce_sum(local_.data(), total_.data(), total_.size(), true);
    std::fill_n(result, components, 0.0);
    for (size_t i = 0; i < total_.size(); i += components)
      for (int d = 0; d < components; ++d)
        result[d] += total_[i + d];
  }

  void sum_to_all(const Local_Atom_Range& atoms)
  {
    if (count() == 1)
      return;
    atoms.reduce_sum(local_.data(), feedback_.data(), feedback_.size());
    for (auto local_atoms : atoms)
      if (local_atoms.atom.number_of_atoms)
        local_[local_atoms.index].copy_from_host_async(feedback_.data(), local_atoms.stream);
  }

  double* merge()
  {
    if (count() > 1) {
      sum(total_);
      local_[0].copy_from_host(total_.data());
    }
    return local_[0].data();
  }

private:
  std::vector<GPU_Vector<double>> local_;
  std::vector<double> total_, partial_;
  GPU_Pinned_Vector<double> feedback_;
};
