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

#include <iostream>
#include <string>

void warning_nep_compile(const std::string& message)
{
  std::cerr << "Warning: NEP training specialization disabled: " << message << std::endl;
}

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
  nvrtc_.reset(new NEP_NVRTC(config));
#endif
}

NEP_Compile::~NEP_Compile() = default;
