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
#include "partition.cuh"
#include <algorithm>
#include <limits>

namespace
{
constexpr int tile = 32;
constexpr int block_rows = 8;

struct DeviceScope {
  int previous;
  DeviceScope() { CHECK(gpuGetDevice(&previous)); }
  ~DeviceScope() { CHECK(gpuSetDevice(previous)); }
};

FFTLayout::Slab split(int size, int p, int partitions, size_t plane)
{
  const int begin = static_cast<size_t>(size) * p / partitions;
  const int end = static_cast<size_t>(size) * (p + 1) / partitions;
  return {begin, end - begin, plane * (end - begin)};
}

struct Block {
  size_t rows;
  size_t columns;
  size_t input_stride;
  size_t output_stride;
  size_t input_offset;
  size_t output_offset;
};

Block block_for(const FFTLayout& layout, int source, int target, bool inverse)
{
  const auto z = layout.input(inverse ? target : source);
  const auto y = layout.output(inverse ? source : target);
  const size_t nx = layout.extent(0);
  const size_t nz = layout.extent(2);
  Block block{
    static_cast<size_t>(z.count),
    y.count * nx,
    layout.extent(1) * nx,
    nz,
    y.begin * nx,
    static_cast<size_t>(z.begin)};
  if (inverse) {
    std::swap(block.rows, block.columns);
    std::swap(block.input_stride, block.output_stride);
    std::swap(block.input_offset, block.output_offset);
  }
  return block;
}

__global__ void transpose_tiles(
  const gpufftComplex* input,
  gpufftComplex* output,
  Block block,
  size_t tiles_x,
  size_t tiles_y,
  size_t tiles)
{
  __shared__ gpufftComplex values[tile][tile + 1];
  for (size_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    const size_t x = t % tiles_x * tile;
    const size_t y = t / tiles_x % tiles_y * tile;
    const size_t batch = t / (tiles_x * tiles_y);
    const size_t col = x + threadIdx.x;
    const size_t row = y + threadIdx.x;
    for (int j = threadIdx.y; j < tile; j += block_rows) {
      if (col < block.columns && y + j < block.rows)
        values[j][threadIdx.x] = input[(batch * block.rows + y + j) * block.input_stride + col];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < tile; j += block_rows) {
      if (row < block.rows && x + j < block.columns)
        output[(batch * block.columns + x + j) * block.output_stride + row] =
          values[threadIdx.x][j];
    }
    __syncthreads();
  }
}

void transpose(
  Block block, int batch, const gpufftComplex* input, gpufftComplex* output, gpuStream_t stream)
{
  if (!block.rows || !block.columns)
    return;
  const size_t tiles_x = (block.columns + tile - 1) / tile;
  const size_t tiles_y = (block.rows + tile - 1) / tile;
  const size_t tiles = tiles_x * tiles_y * batch;
  const int blocks = static_cast<int>(std::min<size_t>(tiles, 65535));
  transpose_tiles<<<blocks, dim3(tile, block_rows), 0, stream>>>(
    input + block.input_offset, output + block.output_offset, block, tiles_x, tiles_y, tiles);
  GPU_CHECK_KERNEL
}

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

FFTLayout::FFTLayout(const int mesh[3], int direction, int partitions, int batch)
  : direction_(direction), partitions_(partitions), batch_(batch)
{
  if (
    direction < 0 || direction > 2 || partitions < 1 || partitions > Partition::max_partitions ||
    batch < 1)
    PRINT_INPUT_ERROR("Invalid FFT direction, partition count or batch size.");
  size_t elements = batch;
  const size_t limit = std::numeric_limits<size_t>::max() / sizeof(gpufftComplex);
  for (int d = 0; d < 3; ++d) {
    if (mesh[d] <= 0 || elements > limit / mesh[d])
      PRINT_INPUT_ERROR("Invalid FFT mesh or storage size overflow.");
    mesh_[d] = mesh[d];
    elements *= mesh[d];
  }
}

FFTLayout::Slab FFTLayout::input(int p) const
{
  return split(extent(2), p, partitions_, static_cast<size_t>(batch_) * extent(0) * extent(1));
}

FFTLayout::Slab FFTLayout::output(int p) const
{
  return split(extent(1), p, partitions_, static_cast<size_t>(batch_) * extent(0) * extent(2));
}

size_t FFTLayout::exchange_size(int from, int to) const
{
  return static_cast<size_t>(batch_) * input(from).count * output(to).count * extent(0);
}

bool FFTLayout::operator==(const FFTLayout& other) const
{
  return direction_ == other.direction_ && partitions_ == other.partitions_ &&
         batch_ == other.batch_ && std::equal(mesh_, mesh_ + 3, other.mesh_);
}

FFTTranspose::~FFTTranspose() { clear(); }

void FFTTranspose::synchronize() const
{
  DeviceScope guard;
  for (int p = 0; p < static_cast<int>(work_.size()); ++p) {
    CHECK(gpuSetDevice(device(p)));
    CHECK(gpuStreamSynchronize(stream(p)));
  }
}

void FFTTranspose::clear()
{
  if (!layout_)
    return;
  synchronize();
  DeviceScope guard;
  for (int p = 0; p < layout_->partitions(); ++p) {
    CHECK(gpuSetDevice(device(p)));
    CHECK(gpuEventDestroy(work_[p].ready));
    CHECK(gpuEventDestroy(work_[p].sent));
    CHECK(gpuStreamDestroy(stream(p)));
  }
  work_.clear();
  layout_.reset();
}

bool FFTTranspose::matches(const FFTLayout& layout, bool emulate) const
{
  return layout_ && *layout_ == layout && emulate_ == emulate;
}

bool FFTTranspose::prepare(const FFTLayout& layout, bool emulate)
{
  if (matches(layout, emulate))
    return false;
  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  if (devices < (emulate ? 1 : layout.partitions()))
    PRINT_INPUT_ERROR("Insufficient visible GPUs for the FFT layout.");
  clear();
  DeviceScope guard;
  emulate_ = emulate;
  layout_.reset(new FFTLayout(layout));
  work_.resize(layout.partitions());
  for (int p = 0; p < layout.partitions(); ++p) {
    CHECK(gpuSetDevice(device(p)));
    auto& w = work_[p];
    CHECK(gpuStreamCreate(&w.stream));
    CHECK(gpuEventCreateWithFlags(&w.ready, gpuEventDisableTiming));
    CHECK(gpuEventCreateWithFlags(&w.sent, gpuEventDisableTiming));
    size_t capacity = 0;
    for (int q = 0; q < layout.partitions(); ++q) {
      if (q != p)
        capacity =
          std::max(capacity, std::max(layout.exchange_size(p, q), layout.exchange_size(q, p)));
    }
    w.send.resize(capacity);
    w.receive.resize(capacity);
  }
  return true;
}

void FFTTranspose::forward(const Fields& input, Fields& output) { execute(input, output, false); }

void FFTTranspose::inverse(const Fields& input, Fields& output) { execute(input, output, true); }

void FFTTranspose::execute(const Fields& input, Fields& output, bool inverse)
{
  if (
    !layout_ || &input == &output || input.size() != work_.size() || output.size() != work_.size())
    PRINT_INPUT_ERROR(
      "FFT transpose requires distinct input and output buffers for every partition.");
  const int count = layout_->partitions();
  const int batch = layout_->batch();
  for (int p = 0; p < count; ++p) {
    const size_t a = layout_->input(p).elements;
    const size_t b = layout_->output(p).elements;
    const size_t in = inverse ? b : a;
    const size_t out = inverse ? a : b;
    if (
      input[p].size() < in || output[p].size() < out || (in && input[p].device_id() != device(p)) ||
      (out && output[p].device_id() != device(p)))
      PRINT_INPUT_ERROR("Wrong buffer size or device for FFT transpose.");
  }

  DeviceScope guard;
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(device(p)));
    transpose(
      block_for(*layout_, p, p, inverse), batch, input[p].data(), output[p].data(), stream(p));
  }

  for (int round = 1; round < count; ++round) {
    for (int p = 0; p < count; ++p) {
      const int q = (p + round) % count;
      const auto block = block_for(*layout_, p, q, inverse);
      CHECK(gpuSetDevice(device(p)));
      CHECK(gpuEventRecord(work_[p].ready, stream(p)));
      if (block.rows && block.columns) {
        const size_t width = block.columns * sizeof(gpufftComplex);
        CHECK(gpuMemcpy2DAsync(
          work_[p].send.data(),
          width,
          input[p].data() + block.input_offset,
          block.input_stride * sizeof(gpufftComplex),
          width,
          block.rows * batch,
          gpuMemcpyDeviceToDevice,
          stream(p)));
      }
    }

    for (int p = 0; p < count; ++p) {
      const int q = (p + round) % count;
      const size_t elements = inverse ? layout_->exchange_size(q, p) : layout_->exchange_size(p, q);
      if (!elements)
        continue;
      CHECK(gpuSetDevice(device(p)));
      CHECK(gpuStreamWaitEvent(stream(p), work_[q].ready, 0));
      const size_t bytes = elements * sizeof(gpufftComplex);
      if (emulate_) {
        CHECK(gpuMemcpyAsync(
          work_[q].receive.data(),
          work_[p].send.data(),
          bytes,
          gpuMemcpyDeviceToDevice,
          stream(p)));
      } else {
        CHECK(gpuMemcpyPeerAsync(
          work_[q].receive.data(), device(q), work_[p].send.data(), device(p), bytes, stream(p)));
      }
      CHECK(gpuEventRecord(work_[p].sent, stream(p)));
    }

    for (int p = 0; p < count; ++p) {
      const int q = (p + round) % count;
      auto block = block_for(*layout_, p, q, inverse);
      if (!block.rows || !block.columns)
        continue;
      CHECK(gpuSetDevice(device(q)));
      CHECK(gpuStreamWaitEvent(stream(q), work_[p].sent, 0));
      block.input_offset = 0;
      block.input_stride = block.columns;
      transpose(block, batch, work_[q].receive.data(), output[q].data(), stream(q));
    }
  }
}

DistributedFFT::~DistributedFFT() { clear_plans(); }

void DistributedFFT::clear_plans()
{
  if (plans_.empty())
    return;
  synchronize();
  DeviceScope guard;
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
  DeviceScope guard;
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(device(p)));
    grid_[p].resize(layout.input(p).elements);
    spectrum_[p].resize(layout.output(p).elements);
    make_plan(plans_[p].plane, stream(p), 2, plane, grid_[p].size());
    make_plan(plans_[p].line, stream(p), 1, line, spectrum_[p].size());
  }
  return true;
}

void DistributedFFT::transform(bool planes, int direction)
{
  if (plans_.empty())
    PRINT_INPUT_ERROR("Distributed FFT must be prepared before execution.");
  DeviceScope guard;
  for (int p = 0; p < static_cast<int>(plans_.size()); ++p) {
    auto* data = planes ? grid(p) : spectrum(p);
    if (!data)
      continue;
    CHECK(gpuSetDevice(device(p)));
    const auto plan = planes ? plans_[p].plane : plans_[p].line;
    if (gpufftExecC2C(plan, data, data, direction) != GPUFFT_SUCCESS)
      PRINT_INPUT_ERROR("Failed to execute a distributed FFT.");
  }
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
