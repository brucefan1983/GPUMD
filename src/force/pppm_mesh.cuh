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
#include "force/partition/fft_transpose.cuh"
#include "force/partition/partition.cuh"

class DistributedFFT;

template <typename T>
class PartitionExchange;

class PPPMMesh
{
public:
  PPPMMesh();
  ~PPPMMesh();
  PPPMMesh(const PPPMMesh&) = delete;
  PPPMMesh& operator=(const PPPMMesh&) = delete;

  template <typename Charge>
  void assign(
    Partition::Step& step,
    const FFTLayout& layout,
    const Box& box,
    int fields,
    Charge&& charge,
    bool neutralize = true)
  {
    Input input[Partition::max_partitions] = {};
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      const auto part = step.local(p);
      auto& q = charge(p);
      const int owned = part.layout.num_owned();
      if (q.size() < static_cast<size_t>(owned) || q.device_id() != step.device(p))
        PRINT_INPUT_ERROR("Invalid PPPM owned charge buffer.");
      input[p] = {owned, part.atoms.type.size(), part.atoms.position.data(), q.data()};
    }
    prepare(step, layout, box, fields, input, neutralize);
  }

  void deposit(Partition::Step& step, DistributedFFT& fft);

  template <typename Field>
  void interpolate(Partition::Step& step, DistributedFFT& fft, Field&& field)
  {
    GPU_Vector<float>* result[Partition::max_partitions] = {};
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      const auto part = step.local(p);
      auto& output = field(p);
      if (
        output.device_id() != step.device(p) ||
        output.size() < static_cast<size_t>(part.layout.num_owned()) * fields_)
        PRINT_INPUT_ERROR("Invalid PPPM interpolation buffer.");
      result[p] = &output;
    }
    read_fields(step, fft, result);
    pending_ = nullptr;
  }

private:
  struct Input {
    int owned;
    size_t stride;
    const double* position;
    float* charge;
  };

  struct Workspace;
  struct Face {
    int source, slot, owner, plane, count, inbox;
  };

  void prepare_faces(const Partition::Step& step, const FFTLayout& layout, int fields);
  void exchange_faces(Partition::Step& step, DistributedFFT& fft, bool reverse);
  void read_fields(Partition::Step& step, DistributedFFT& fft, GPU_Vector<float>** result);
  void prepare(Partition::Step&, const FFTLayout&, const Box&, int, const Input*, bool);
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
