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
#include "fft_transpose.cuh"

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
