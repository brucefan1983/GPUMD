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
#include <memory>
#include <string>

struct NEP_Compile_Config;

class NEP_NVRTC
{
public:
  NEP_NVRTC(const NEP_Compile_Config& config, const std::string& source_dir);
  ~NEP_NVRTC();
  NEP_NVRTC(const NEP_NVRTC&) = delete;
  NEP_NVRTC& operator=(const NEP_NVRTC&) = delete;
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
