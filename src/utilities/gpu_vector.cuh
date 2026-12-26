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

#include "error.cuh"
#include "gpu_macro.cuh"
#include <algorithm>
#include <limits>
#include <vector>

namespace
{
template <typename T>
void __global__ gpu_fill(const int size, const T value, T* data)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < size)
    data[i] = value;
}
} // anonymous namespace

template <typename T>
class GPU_Vector
{
public:
  GPU_Vector() = default;

  GPU_Vector(const size_t size) { resize(size); }

  GPU_Vector(const size_t size, const T value) { resize(size, value); }

  ~GPU_Vector() { clear(); }

  GPU_Vector(const GPU_Vector&) = delete;
  GPU_Vector& operator=(const GPU_Vector&) = delete;

  GPU_Vector(GPU_Vector&& other) noexcept
    : size_(other.size_),
      capacity_(other.capacity_),
      data_(other.data_),
      device_id_(other.device_id_)
  {
    other.size_ = 0;
    other.capacity_ = 0;
    other.data_ = nullptr;
    other.device_id_ = -1;
  }

  GPU_Vector& operator=(GPU_Vector&& other) noexcept
  {
    if (this != &other) {
      clear();
      size_ = other.size_;
      capacity_ = other.capacity_;
      data_ = other.data_;
      device_id_ = other.device_id_;
      other.size_ = 0;
      other.capacity_ = 0;
      other.data_ = nullptr;
      other.device_id_ = -1;
    }
    return *this;
  }

  void resize(const size_t size)
  {
    if (size > std::numeric_limits<size_t>::max() / sizeof(T)) {
      PRINT_INPUT_ERROR("GPU_Vector allocation size overflow.");
    }
    clear();
    if (size > 0) {
      CHECK(gpuGetDevice(&device_id_));
      CHECK(gpuMalloc((void**)&data_, size * sizeof(T)));
      size_ = size;
      capacity_ = size;
    }
  }

  void resize(const size_t size, const T value)
  {
    resize(size);
    fill(value);
  }

  void resize_reuse(const size_t size)
  {
    if (size > capacity_) {
      const size_t limit = std::numeric_limits<size_t>::max() / sizeof(T);
      const size_t extra = std::min(capacity_ / 8, limit - capacity_);
      resize(std::max(size, capacity_ + extra));
    } else if (size > 0) {
      int current_device;
      CHECK(gpuGetDevice(&current_device));
      if (current_device != device_id_)
        resize(size);
    }
    size_ = size;
  }

  void assign(const std::vector<T>& values)
  {
    resize_reuse(values.size());
    copy_from_host(values.data());
  }

  void copy_from_host(const T* h_data) { copy_from_host(h_data, size_, 0); }

  void copy_from_host(const T* h_data, const size_t size) { copy_from_host(h_data, size, 0); }

  void copy_from_host(const T* h_data, const size_t size, const size_t offset)
  {
    if (valid_copy(h_data, size, offset))
      CHECK(gpuMemcpy(data_ + offset, h_data, size * sizeof(T), gpuMemcpyHostToDevice));
  }

  // Page-locked host memory is required for overlap with device work.
  void copy_from_host_async(const T* h_data, const gpuStream_t stream)
  {
    copy_from_host_async(h_data, size_, stream);
  }

  void copy_from_host_async(const T* h_data, const size_t size, const gpuStream_t stream)
  {
    if (valid_copy(h_data, size))
      CHECK(gpuMemcpyAsync(data_, h_data, size * sizeof(T), gpuMemcpyHostToDevice, stream));
  }

  void copy_from_device(const T* d_data) { copy_from_device(d_data, size_); }

  void copy_from_device(const T* d_data, const size_t size)
  {
    if (valid_copy(d_data, size))
      CHECK(gpuMemcpy(data_, d_data, size * sizeof(T), gpuMemcpyDeviceToDevice));
  }

  void copy_from_device_async(const T* d_data, const gpuStream_t stream)
  {
    if (valid_copy(d_data, size_))
      CHECK(gpuMemcpyAsync(data_, d_data, size_ * sizeof(T), gpuMemcpyDeviceToDevice, stream));
  }

  void copy_to_host(T* h_data) const { copy_to_host(h_data, size_, 0); }

  void copy_to_host(T* h_data, const size_t size) const { copy_to_host(h_data, size, 0); }

  void copy_to_host(T* h_data, const size_t size, const size_t offset) const
  {
    if (valid_copy(h_data, size, offset)) {
      CHECK(gpuMemcpy(h_data, data_ + offset, size * sizeof(T), gpuMemcpyDeviceToHost));
      check_gpu_errors();
    }
  }

  // Page-locked host memory is required for overlap with device work.
  void copy_to_host_async(T* h_data, const gpuStream_t stream)
  {
    copy_to_host_async(h_data, size_, stream);
  }

  void copy_to_host_async(T* h_data, const size_t size, const gpuStream_t stream)
  {
    if (valid_copy(h_data, size))
      CHECK(gpuMemcpyAsync(h_data, data_, size * sizeof(T), gpuMemcpyDeviceToHost, stream));
  }

  void copy_to_device(T* d_data) { copy_to_device(d_data, size_); }

  void copy_to_device(T* d_data, const size_t size)
  {
    if (valid_copy(d_data, size))
      CHECK(gpuMemcpy(d_data, data_, size * sizeof(T), gpuMemcpyDeviceToDevice));
  }

  void copy_to_device_async(T* d_data, const gpuStream_t stream)
  {
    if (valid_copy(d_data, size_))
      CHECK(gpuMemcpyAsync(d_data, data_, size_ * sizeof(T), gpuMemcpyDeviceToDevice, stream));
  }

  void fill(const T value) { fill_async(value, gpuStream_t{}); }

  void fill_async(const T value, const gpuStream_t stream)
  {
    const int block_size = 128;
    const size_t max_size = std::numeric_limits<int>::max();
    for (size_t offset = 0; offset < size_;) {
      const size_t count = std::min(size_ - offset, max_size);
      const int n = static_cast<int>(count);
      const int grid_size = (n - 1) / block_size + 1;
      gpu_fill<<<grid_size, block_size, 0, stream>>>(n, value, data_ + offset);
      GPU_CHECK_KERNEL
      offset += count;
    }
  }

  size_t size() const { return size_; }
  int device_id() const { return device_id_; }
  T const* data() const { return size_ ? data_ : nullptr; }
  T* data() { return size_ ? data_ : nullptr; }

private:
  size_t size_ = 0;
  size_t capacity_ = 0;
  T* data_ = nullptr;
  int device_id_ = -1;

  void clear()
  {
    if (data_ != nullptr) {
      int current_device;
      CHECK(gpuGetDevice(&current_device));
      if (current_device != device_id_)
        CHECK(gpuSetDevice(device_id_));
      CHECK(gpuFree(data_));
      if (current_device != device_id_)
        CHECK(gpuSetDevice(current_device));
      data_ = nullptr;
    }
    size_ = 0;
    capacity_ = 0;
    device_id_ = -1;
  }

  // Only the range within this vector is known. The caller owns the external
  // buffer and is responsible for its extent, lifetime and stream ordering.
  bool valid_copy(const T* ptr, const size_t size, const size_t offset = 0) const
  {
    if (offset > size_ || size > size_ - offset) {
      PRINT_INPUT_ERROR("GPU_Vector copy range exceeds vector size.");
    }
    if (size == 0)
      return false;
    if (ptr == nullptr) {
      PRINT_INPUT_ERROR("GPU_Vector copy has a null external pointer.");
    }
    return true;
  }
};
