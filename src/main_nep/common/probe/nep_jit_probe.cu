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

#include <cuda_runtime.h>
#if defined(USE_HIP) || defined(_WIN32) || !defined(CUDART_VERSION) || CUDART_VERSION < 11050
#error "NEP JIT requires CUDA 11.5 or later on Linux."
#endif
#include <cuda.h>
#include <nvrtc.h>

// Keep references to the APIs used in nep_compile.cu, even with optimization.
// This program is only compiled and linked; it never initializes or uses a GPU.
template <typename Function>
void require_symbol(Function function)
{
  Function volatile symbol = function;
  (void)symbol;
}

int main()
{
  require_symbol(&nvrtcCreateProgram);
  require_symbol(&nvrtcDestroyProgram);
  require_symbol(&nvrtcCompileProgram);
  require_symbol(&nvrtcGetProgramLogSize);
  require_symbol(&nvrtcGetProgramLog);
  require_symbol(&nvrtcGetCUBINSize);
  require_symbol(&nvrtcGetCUBIN);
  require_symbol(&nvrtcGetNumSupportedArchs);
  require_symbol(&nvrtcGetSupportedArchs);
  require_symbol(&nvrtcGetErrorString);

  require_symbol(&cuInit);
  require_symbol(&cuGetErrorString);
  require_symbol(&cuModuleLoadData);
  require_symbol(&cuModuleUnload);
  require_symbol(&cuModuleGetFunction);
  require_symbol(&cuLaunchKernel);

  require_symbol(&cudaGetDevice);
  require_symbol(&cudaSetDevice);
  require_symbol(&cudaGetDeviceCount);
  require_symbol(&cudaGetDeviceProperties);
  require_symbol(&cudaGetErrorString);
  require_symbol(&cudaFree);
  require_symbol(&cudaDeviceSynchronize);
  return 0;
}
