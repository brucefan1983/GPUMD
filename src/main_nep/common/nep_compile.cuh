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
#include "nep_compile_config.cuh"
#include <memory>
#include <string>

void warning_nep_compile(const std::string& message);

class NEP_Compile
{
public:
  explicit NEP_Compile(const NEP_Compile_Config& config);
  ~NEP_Compile();
  NEP_Compile(const NEP_Compile&) = delete;
  NEP_Compile& operator=(const NEP_Compile&) = delete;
  bool is_valid() const { return valid_; }
  bool load_kernel(const char* name, int& kernel);
  void select_device(int device) { device_ = device; }
  void launch(int kernel, int grid_size, int block_size, void** parameters) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool valid_ = false;
  int device_ = 0;
};

template <typename Function>
class NEP_Compiled_Function;

template <typename... Args>
class NEP_Compiled_Function<void (*)(int, Args...)>
{
public:
  bool load(NEP_Compile& library, const char* name, int block_size = 32, int threads_per_item = 1)
  {
    library_ = &library;
    block_size_ = block_size;
    threads_per_item_ = threads_per_item;
    kernel_ = -1;
    return library.load_kernel(name, kernel_);
  }

  explicit operator bool() const { return kernel_ >= 0; }

  void operator()(int N, Args... args) const
  {
    if (N == 0) {
      return;
    }
    void* parameters[] = {&N, &args...};
    const int grid_size = (static_cast<long long>(N) * threads_per_item_ - 1) / block_size_ + 1;
    library_->launch(kernel_, grid_size, block_size_, parameters);
  }

private:
  NEP_Compile* library_ = nullptr;
  int kernel_ = -1;
  int block_size_ = 32;
  int threads_per_item_ = 1;
};
