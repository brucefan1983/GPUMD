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
#include "force/partition/distributed_fft.cuh"
#include "force/partition/partition.cuh"
#include "pppm.cuh"
#include <memory>
#include <vector>

template <typename T>
class PartitionExchange;

class PPPMMesh
{
public:
  PPPMMesh();
  ~PPPMMesh();
  PPPMMesh(const PPPMMesh&) = delete;
  PPPMMesh& operator=(const PPPMMesh&) = delete;

  void assign(
    Partition::Step& step,
    const FFTLayout& layout,
    const Box& box,
    int fields,
    const Partition::Field& charge,
    bool neutralize = true);

  void deposit(Partition::Step& step, DistributedFFT& fft);
  void interpolate(Partition::Step& step, DistributedFFT& fft, const Partition::Field& field);

private:
  struct Workspace;
  struct Face {
    int source, slot, owner, plane, count, inbox;
  };

  void prepare_faces(const Partition::Step& step, const FFTLayout& layout, int fields);
  void exchange_faces(Partition::Step& step, DistributedFFT& fft, bool reverse);
  void clear();

  std::unique_ptr<FFTLayout> layout_;
  std::vector<Face> faces_;
  bool deposited_ = false;
  int fields_ = 0;
  const Partition::Step* pending_ = nullptr;
  std::vector<Workspace> work_;
  std::unique_ptr<PartitionExchange<double>> reduction_;
  bool neutralize_ = false;
};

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

class PPPMPartition
{
public:
  void find_force(
    Partition::Step& step,
    const Box& box,
    int axis,
    const PPPM::Para& para,
    int fields,
    const Partition::Field& charge,
    const Partition::Field& derivative,
    bool neutralize = true,
    PPPMChannel channel = PPPMChannel::Charge);

private:
  PPPMMesh mesh_;
  DistributedFFT charge_fft_;
  DistributedFFT field_fft_;
  PPPMSpectrum spectrum_;
  std::vector<GPU_Vector<float>> interpolated_;
};
