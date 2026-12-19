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
#include "utilities/gpu_vector.cuh"
#include <memory>

class EwaldPartition
{
public:
  enum class Channels { Charge, Dispersion, Both };
  EwaldPartition(float alpha, int count, bool emulate, Channels channels = Channels::Charge);
  ~EwaldPartition();
  void find_force(
    const int N,
    const double* box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D_real,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom,
    const GPU_Vector<float>* amplitude = nullptr,
    GPU_Vector<float>* dc = nullptr);

private:
  struct Worker;
  const float alpha_;
  const int count_;
  const Channels channels_;
  size_t components() const { return channels_ == Channels::Both ? 12 : 11; }
  std::unique_ptr<Worker[]> workers_;
  GPU_Vector<double> incoming_[2];
  gpuEvent_t ready_{}, uploaded_{};
  bool valid_ = false;
  double box_[9]{};
  void prepare(int n, const double* box);
};
