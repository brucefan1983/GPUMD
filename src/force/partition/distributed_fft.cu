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

#include "distributed_fft.cuh"
#include <limits>

namespace
{
void make_plan(gpufftHandle& plan, gpuStream_t stream, int rank, int* dimensions, size_t elements)
{
  if (!elements)
    return;
  size_t distance = 1;
  for (int d = 0; d < rank; ++d)
    distance *= dimensions[d];
  const size_t count = elements / distance;
  const size_t limit = std::numeric_limits<int>::max();
  if (distance > limit || count > limit)
    PRINT_INPUT_ERROR("Distributed FFT plan exceeds the integer stride or batch limit.");
  const int stride = static_cast<int>(distance);
  if (
    gpufftPlanMany(
      &plan,
      rank,
      dimensions,
      nullptr,
      1,
      stride,
      nullptr,
      1,
      stride,
      GPUFFT_C2C,
      static_cast<int>(count)) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Failed to create a distributed FFT plan.");
  if (gpufftSetStream(plan, stream) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Failed to bind a distributed FFT plan to its partition stream.");
}
} // namespace

DistributedFFT::~DistributedFFT() { clear_plans(); }

void DistributedFFT::clear_plans()
{
  if (plans_.empty())
    return;
  synchronize();
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (int p = 0; p < static_cast<int>(plans_.size()); ++p) {
    CHECK(gpuSetDevice(device(p)));
    if (grid_[p].size() && gpufftDestroy(plans_[p].plane) != GPUFFT_SUCCESS)
      PRINT_INPUT_ERROR("Failed to destroy a distributed FFT plane plan.");
    if (spectrum_[p].size() && gpufftDestroy(plans_[p].line) != GPUFFT_SUCCESS)
      PRINT_INPUT_ERROR("Failed to destroy a distributed FFT line plan.");
  }
  grid_.clear();
  spectrum_.clear();
  plans_.clear();
  CHECK(gpuSetDevice(previous));
}

bool DistributedFFT::prepare(const FFTLayout& layout, bool emulate)
{
  if (transpose_.matches(layout, emulate))
    return false;
  clear_plans();
  transpose_.prepare(layout, emulate);
  const int count = layout.partitions();
  plans_.resize(count);
  grid_.resize(count);
  spectrum_.resize(count);
  int plane[2] = {layout.extent(1), layout.extent(0)};
  int line[1] = {layout.extent(2)};
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(device(p)));
    grid_[p].resize(layout.input(p).elements);
    spectrum_[p].resize(layout.output(p).elements);
    make_plan(plans_[p].plane, stream(p), 2, plane, grid_[p].size());
    make_plan(plans_[p].line, stream(p), 1, line, spectrum_[p].size());
  }
  CHECK(gpuSetDevice(previous));
  return true;
}

void DistributedFFT::transform(bool planes, int direction)
{
  if (plans_.empty())
    PRINT_INPUT_ERROR("Distributed FFT must be prepared before execution.");
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (int p = 0; p < static_cast<int>(plans_.size()); ++p) {
    auto* data = planes ? grid(p) : spectrum(p);
    if (!data)
      continue;
    CHECK(gpuSetDevice(device(p)));
    const auto plan = planes ? plans_[p].plane : plans_[p].line;
    if (gpufftExecC2C(plan, data, data, direction) != GPUFFT_SUCCESS)
      PRINT_INPUT_ERROR("Failed to execute a distributed FFT.");
  }
  CHECK(gpuSetDevice(previous));
}

void DistributedFFT::forward()
{
  transform(true, GPUFFT_FORWARD);
  transpose_.forward(grid_, spectrum_);
  transform(false, GPUFFT_FORWARD);
}

void DistributedFFT::inverse()
{
  transform(false, GPUFFT_INVERSE);
  transpose_.inverse(spectrum_, grid_);
  transform(true, GPUFFT_INVERSE);
}
