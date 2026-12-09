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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "nep_compile.cuh"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#if !defined(USE_HIP) && !defined(_WIN32)
#include <limits.h>
#include <unistd.h>
#endif

void warning_nep_compile(const std::string& message)
{
  std::cerr << "Warning: NEP training specialization disabled: " << message << std::endl;
}

namespace
{
#if !defined(USE_HIP) && !defined(_WIN32)

bool file_exists(const std::string& filename)
{
  std::ifstream input(filename.c_str(), std::ios::binary);
  return input.good();
}

std::string get_gpumd_source_dir(const std::string& source_file)
{
  const char* source_env = std::getenv("GPUMD_SRC");
  if (source_env != nullptr && source_env[0] != '\0') {
    const std::string source_dir(source_env);
    if (
      file_exists(source_dir + "/utilities/nep_utilities.cuh") &&
      file_exists(source_dir + "/" + source_file)) {
      return source_dir;
    }
    warning_nep_compile("GPUMD_SRC does not point to a valid GPUMD src directory.");
    return std::string();
  }

  char path[PATH_MAX];
  const ssize_t size = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (size <= 0) {
    warning_nep_compile("Cannot determine the location of the nep executable.");
    return std::string();
  }
  path[size] = '\0';

  const std::string executable(path);
  const size_t pos = executable.find_last_of('/');
  if (pos == std::string::npos) {
    warning_nep_compile("Cannot determine the GPUMD source directory.");
    return std::string();
  }

  const std::string source_dir = executable.substr(0, pos);
  if (
    !file_exists(source_dir + "/utilities/nep_utilities.cuh") ||
    !file_exists(source_dir + "/" + source_file)) {
    warning_nep_compile("Cannot find runtime-specialization sources next to the nep executable. "
                        "Run nep from the compiled src tree or set GPUMD_SRC.");
    return std::string();
  }
  return source_dir;
}

#endif
} // namespace

NEP_Compile::NEP_Compile(const NEP_Compile_Config& config)
{
#if defined(USE_HIP)
  (void)config;
  warning_nep_compile("nep_compile on is not supported by the HIP build.");
#elif defined(_WIN32)
  (void)config;
  warning_nep_compile("nep_compile on is supported on Linux only.");
#else
  if (!validate_nep_compile_config(config)) {
    return;
  }
  const std::string source_dir = get_gpumd_source_dir(config.source_file);
  if (!source_dir.empty()) {
    nvrtc_.reset(new NEP_NVRTC(config, source_dir));
  }
#endif
}

NEP_Compile::~NEP_Compile() = default;
