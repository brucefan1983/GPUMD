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

/*----------------------------------------------------------------------------80
Major contributors:
  OpenAI Codex: Common DXA scratch-array ownership using GPUMD GPU_Vector.
------------------------------------------------------------------------------*/

// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "utilities/gpu_vector.cuh"
#include <limits>
#include <vector>

namespace compact_dxa
{
// Optional DXA arrays can be empty; CUDA allocations must have a nonzero size.
template <typename T>
class DeviceArray
{
public:
  explicit DeviceArray(std::size_t count)
  {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      PRINT_INPUT_ERROR("DXA device allocation size overflow.");
    if (count)
      storage_.resize(count);
  }

  explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size())
  {
    upload(host.data(), host.size());
  }

  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  T* data() { return storage_.size() ? storage_.data() : nullptr; }

  void upload(const T* host, std::size_t count)
  {
    if (count)
      storage_.copy_from_host(host, count);
  }

  void download(T* host, std::size_t count)
  {
    if (count)
      storage_.copy_to_host(host, count);
  }

  std::vector<T> download(std::size_t count)
  {
    std::vector<T> host(count);
    download(host.data(), count);
    return host;
  }

  void fill_bytes(int value, std::size_t count)
  {
    if (count)
      CHECK(gpuMemset(data(), value, count * sizeof(T)));
  }

private:
  GPU_Vector<T> storage_;
};
} // namespace compact_dxa
