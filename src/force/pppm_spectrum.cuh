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
#include "pppm.cuh"
#include <memory>
#include <vector>

template <typename T>
class PartitionExchange;

class DistributedFFT;
class FFTLayout;

enum class PPPMChannel { Charge, Dispersion };

class PPPMSpectrum
{
public:
  PPPMSpectrum();
  ~PPPMSpectrum();
  PPPMSpectrum(const PPPMSpectrum&) = delete;
  PPPMSpectrum& operator=(const PPPMSpectrum&) = delete;

  void compute(
    const PPPM::Para& para,
    const FFTLayout& field_layout,
    bool emulate,
    DistributedFFT& charge,
    DistributedFFT& fields,
    PPPMChannel channel = PPPMChannel::Charge);

  const double* totals(int p) const;

private:
  struct Workspace;
  std::vector<Workspace> work_;
  PPPM::Para cached_{};
  int cached_axis_ = -1;
  std::unique_ptr<PartitionExchange<double>> reduction_;
  void clear();
};
