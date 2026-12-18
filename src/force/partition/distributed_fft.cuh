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
#ifdef USE_HIP
#include <hipfft/hipfft.h>
#else
#include <cufft.h>
#endif
#include <memory>
#include <vector>

class FFTLayout
{
public:
  struct Slab {
    int begin;
    int count;
    size_t elements;
  };

  FFTLayout(const int mesh[3], int direction, int partitions, int batch);
  int axis(int d) const { return (direction_ + 1 + d) % 3; }
  int extent(int d) const { return mesh_[axis(d)]; }
  int partitions() const { return partitions_; }
  int batch() const { return batch_; }
  Slab input(int p) const;
  Slab output(int p) const;
  size_t exchange_size(int from, int to) const;
  bool operator==(const FFTLayout& other) const;

private:
  int mesh_[3];
  int direction_;
  int partitions_;
  int batch_;
};

class FFTTranspose
{
public:
  using Fields = std::vector<GPU_Vector<gpufftComplex>>;

  FFTTranspose() = default;
  ~FFTTranspose();
  FFTTranspose(const FFTTranspose&) = delete;
  FFTTranspose& operator=(const FFTTranspose&) = delete;

  bool matches(const FFTLayout& layout, bool emulate) const;
  bool prepare(const FFTLayout& layout, bool emulate);
  int device(int p) const { return emulate_ ? 0 : p; }
  gpuStream_t stream(int p) const { return work_[p].stream; }

  void forward(const Fields& input, Fields& output);
  void inverse(const Fields& input, Fields& output);
  void synchronize() const;

private:
  struct Workspace {
    gpuStream_t stream;
    gpuEvent_t ready;
    gpuEvent_t sent;
    GPU_Vector<gpufftComplex> send;
    GPU_Vector<gpufftComplex> receive;
  };

  void execute(const Fields& input, Fields& output, bool inverse);
  void clear();

  std::vector<Workspace> work_;
  bool emulate_ = false;
  std::unique_ptr<FFTLayout> layout_;
};

class DistributedFFT
{
public:
  DistributedFFT() = default;
  ~DistributedFFT();
  DistributedFFT(const DistributedFFT&) = delete;
  DistributedFFT& operator=(const DistributedFFT&) = delete;

  bool prepare(const FFTLayout& layout, bool emulate);
  bool matches(const FFTLayout& layout, bool emulate) const
  {
    return transpose_.matches(layout, emulate);
  }
  int device(int p) const { return transpose_.device(p); }
  gpuStream_t stream(int p) const { return transpose_.stream(p); }
  gpufftComplex* grid(int p) { return grid_[p].data(); }
  gpufftComplex* spectrum(int p) { return spectrum_[p].data(); }

  void forward();
  void inverse();
  void synchronize() const { transpose_.synchronize(); }

private:
  struct Plans {
    gpufftHandle plane;
    gpufftHandle line;
  };

  void clear_plans();
  void transform(bool planes, int direction);

  FFTTranspose transpose_;
  FFTTranspose::Fields grid_;
  FFTTranspose::Fields spectrum_;
  std::vector<Plans> plans_;
};
