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
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <climits>

static Distributed_FFT::Range split_range(int size, int p, int partitions)
{
  const int begin = static_cast<size_t>(size) * p / partitions;
  const int end = static_cast<size_t>(size) * (p + 1) / partitions;
  return {begin, end - begin};
}

static gpufftHandle create_plan(int rank, int* dimensions, int batch, gpuStream_t stream)
{
  gpufftHandle plan;
  int distance = dimensions[0];
  if (rank == 2)
    distance *= dimensions[1];
  if (
    gpufftPlanMany(
      &plan, rank, dimensions, nullptr, 1, distance, nullptr, 1, distance, GPUFFT_C2C, batch) !=
      GPUFFT_SUCCESS ||
    gpufftSetStream(plan, stream) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Failed to prepare a distributed FFT plan.");
  return plan;
}

static void transform_data(gpufftHandle plan, gpufftComplex* values, int direction)
{
  if (gpufftExecC2C(plan, values, values, direction) != GPUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Distributed FFT failed.");
}

struct Distributed_FFT::Workspace {
  Layout layout;
  GPU_Vector<gpufftComplex> grid;
  GPU_Vector<gpufftComplex> spectrum;
  gpufftHandle forward_planes, forward_lines, inverse_planes, inverse_lines;

  ~Workspace()
  {
    gpu_detail::Device_Guard guard(grid.device_id());
    for (auto plan : {forward_planes, forward_lines, inverse_planes, inverse_lines}) {
      if (gpufftDestroy(plan) != GPUFFT_SUCCESS)
        fprintf(stderr, "Failed to release a distributed FFT plan.\n");
    }
  }
};

Distributed_FFT::Distributed_FFT(MultiGPU& devices, const int* dimensions, int fields)
  : work_(new Workspace[devices.number_of_partitions()]), devices_(devices), fields_(fields)
{
  const int count = devices.number_of_partitions();
  const int axis = devices.partition_direction();
  if (axis < 0 || axis > 2 || fields < 1)
    PRINT_INPUT_ERROR("Invalid distributed FFT axis or batch size.");
  int elements = fields;
  for (int d = 0; d < 3; ++d) {
    if (dimensions[d] < 1 || dimensions[d] > INT_MAX / elements)
      PRINT_INPUT_ERROR("Invalid distributed FFT mesh size.");
    elements *= dimensions[d];
  }
  const int nx = dimensions[(axis + 1) % 3];
  const int ny = dimensions[(axis + 2) % 3];
  const int nz = dimensions[axis];
  if (nz < count || nx * ny < count)
    PRINT_INPUT_ERROR("The FFT mesh is too small for the GPU partitions.");
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const auto stream = devices.stream(p);
    w.layout = {axis, nx, ny, nz, split_range(nz, p, count), split_range(nx * ny, p, count)};
    const size_t size = std::max(w.layout.grid_size(), w.layout.spectrum_size());
    w.grid.resize(size * fields);
    w.spectrum.resize(size * fields);
    int plane[2] = {ny, nx};
    int line[1] = {nz};
    w.forward_planes = create_plan(2, plane, w.layout.planes.count, stream);
    w.forward_lines = create_plan(1, line, w.layout.lines.count, stream);
    w.inverse_planes = create_plan(2, plane, fields * w.layout.planes.count, stream);
    w.inverse_lines = create_plan(1, line, fields * w.layout.lines.count, stream);
  }
}

Distributed_FFT::~Distributed_FFT() = default;

const Distributed_FFT::Layout& Distributed_FFT::layout(int p) const { return work_[p].layout; }

gpufftComplex* Distributed_FFT::grid(int p) { return work_[p].grid.data(); }

gpufftComplex* Distributed_FFT::spectrum(int p) { return work_[p].spectrum.data(); }

static __global__ void unpack_transpose(
  const gpufftComplex* input,
  gpufftComplex* output,
  int rows,
  int columns,
  int stride,
  int tiles_x,
  int tiles_y,
  int tiles)
{
  __shared__ gpufftComplex tile[32][33];
  for (int i = blockIdx.x; i < tiles; i += gridDim.x) {
    const int x = i % tiles_x * 32;
    const int y = i / tiles_x % tiles_y * 32;
    const int batch = i / (tiles_x * tiles_y);
    for (int j = threadIdx.y; j < 32; j += 8) {
      if (x + threadIdx.x < columns && y + j < rows)
        tile[j][threadIdx.x] = input[(batch * rows + y + j) * columns + x + threadIdx.x];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += 8) {
      if (y + threadIdx.x < rows && x + j < columns)
        output[(batch * columns + x + j) * stride + y + threadIdx.x] = tile[threadIdx.x][j];
    }
    __syncthreads();
  }
}

void Distributed_FFT::transform(bool inverse)
{
  const int batch = inverse ? fields_ : 1;
  const int direction = inverse ? GPUFFT_INVERSE : GPUFFT_FORWARD;
  const int count = devices_.number_of_partitions();
  const int rows = inverse ? layout(0).plane_size() : layout(0).nz;
  const int columns = inverse ? layout(0).nz : layout(0).plane_size();
  const size_t bytes = sizeof(gpufftComplex);
  Range source[MultiGPU::max_partitions];
  Range target[MultiGPU::max_partitions];
  for (int p = 0; p < count; ++p) {
    source[p] = inverse ? layout(p).lines : layout(p).planes;
    target[p] = inverse ? layout(p).planes : layout(p).lines;
  }
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(devices_.device_id(p));
    const auto& w = work_[p];
    auto* input = inverse ? spectrum(p) : grid(p);
    auto* send = inverse ? grid(p) : spectrum(p);
    transform_data(inverse ? w.inverse_lines : w.forward_planes, input, direction);
    const int height = batch * source[p].count;
    for (int q = 0; q < count; ++q) {
      const auto to = target[q];
      CHECK(gpuMemcpy2DAsync(
        send + to.begin * height,
        to.count * bytes,
        input + to.begin,
        columns * bytes,
        to.count * bytes,
        height,
        gpuMemcpyDeviceToDevice,
        devices_.stream(p)));
    }
  }
  devices_.order_partition_streams();
  for (int q = 0; q < count; ++q) {
    gpu_detail::Device_Guard guard(devices_.device_id(q));
    const auto to = target[q];
    auto* receive = inverse ? spectrum(q) : grid(q);
    for (int p = 0; p < count; ++p) {
      const auto from = source[p];
      auto* send = inverse ? grid(p) : spectrum(p);
      devices_.receive(
        p,
        q,
        send + to.begin * from.count * batch,
        receive + from.begin * to.count * batch,
        bytes * batch * from.count * to.count);
    }
  }
  devices_.order_partition_streams();
  for (int q = 0; q < count; ++q) {
    gpu_detail::Device_Guard guard(devices_.device_id(q));
    auto* receive = inverse ? spectrum(q) : grid(q);
    auto* output = inverse ? grid(q) : spectrum(q);
    const auto to = target[q];
    const int tiles_x = (to.count + 31) / 32;
    for (int p = 0; p < count; ++p) {
      const auto from = source[p];
      const int tiles_y = (from.count + 31) / 32;
      const int tiles = tiles_x * tiles_y * batch;
      unpack_transpose<<<std::min(tiles, 65535), dim3(32, 8), 0, devices_.stream(q)>>>(
        receive + from.begin * to.count * batch,
        output + from.begin,
        from.count,
        to.count,
        rows,
        tiles_x,
        tiles_y,
        tiles);
      GPU_CHECK_KERNEL
    }
    const auto& w = work_[q];
    transform_data(inverse ? w.inverse_planes : w.forward_lines, output, direction);
  }
}

void Distributed_FFT::forward() { transform(false); }

void Distributed_FFT::inverse() { transform(true); }
