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
#include <iostream>

void warning_nep_compile(const std::string& message)
{
  std::cerr << "Warning: NEP training specialization disabled: " << message << std::endl;
}

#ifdef USE_NEP_JIT
#include <cuda_runtime.h>
#if defined(USE_HIP) || defined(_WIN32) || !defined(CUDART_VERSION) || CUDART_VERSION < 11050
#error "NEP JIT requires CUDA 11.5 or later on Linux."
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cuda.h>
#include <map>
#include <nep_jit_sources_generated.cuh>
#include <nvrtc.h>
#include <vector>

namespace
{
std::string driver_error(CUresult result)
{
  const char* message = nullptr;
  cuGetErrorString(result, &message);
  return message ? message : std::to_string(static_cast<int>(result));
}

bool check_driver(CUresult result, const std::string& operation)
{
  if (result == CUDA_SUCCESS) {
    return true;
  }
  warning_nep_compile(operation + ": " + driver_error(result));
  return false;
}

bool check_runtime(cudaError_t result, const std::string& operation)
{
  if (result == cudaSuccess) {
    return true;
  }
  warning_nep_compile(operation + ": " + cudaGetErrorString(result));
  return false;
}

bool check_nvrtc(nvrtcResult result, const std::string& operation)
{
  if (result == NVRTC_SUCCESS) {
    return true;
  }
  warning_nep_compile(operation + ": " + nvrtcGetErrorString(result));
  return false;
}

class DeviceGuard
{
public:
  DeviceGuard()
  {
    if (!check_runtime(cudaGetDevice(&original_), "cudaGetDevice")) {
      original_ = -1;
    }
  }

  ~DeviceGuard()
  {
    if (original_ >= 0) {
      const cudaError_t result = cudaSetDevice(original_);
      if (result != cudaSuccess) {
        std::cerr << "Warning: NEP NVRTC could not restore GPU " << original_ << ": "
                  << cudaGetErrorString(result) << std::endl;
      }
    }
  }

  bool select(int device) const
  {
    return original_ >= 0 &&
           check_runtime(cudaSetDevice(device), "cudaSetDevice on GPU " + std::to_string(device));
  }

private:
  int original_ = -1;
};

struct Program {
  nvrtcProgram handle = nullptr;

  ~Program()
  {
    if (handle) {
      nvrtcDestroyProgram(&handle);
    }
  }
};

bool compile_cubin(
  const char* source_name,
  const char* source,
  const std::vector<const char*>& names,
  const std::vector<const char*>& texts,
  int architecture,
  std::vector<char>& cubin)
{
  Program program;
  if (!check_nvrtc(
        nvrtcCreateProgram(
          &program.handle,
          source,
          source_name,
          static_cast<int>(names.size()),
          texts.data(),
          names.data()),
        "nvrtcCreateProgram")) {
    return false;
  }

  const std::string target = "--gpu-architecture=sm_" + std::to_string(architecture);
  const char* options[] = {target.c_str(), "--std=c++14", "--device-as-default-execution-space"};
  const nvrtcResult result = nvrtcCompileProgram(
    program.handle, static_cast<int>(sizeof(options) / sizeof(options[0])), options);
  if (result != NVRTC_SUCCESS) {
    size_t log_size = 0;
    if (nvrtcGetProgramLogSize(program.handle, &log_size) == NVRTC_SUCCESS && log_size > 1) {
      std::vector<char> log(log_size);
      if (nvrtcGetProgramLog(program.handle, log.data()) == NVRTC_SUCCESS) {
        std::cerr << log.data();
      }
    }
    check_nvrtc(result, "nvrtcCompileProgram (sm_" + std::to_string(architecture) + ")");
    return false;
  }

  size_t cubin_size = 0;
  if (!check_nvrtc(nvrtcGetCUBINSize(program.handle, &cubin_size), "nvrtcGetCUBINSize")) {
    return false;
  }
  if (cubin_size == 0) {
    warning_nep_compile("NVRTC returned an empty CUBIN.");
    return false;
  }
  cubin.resize(cubin_size);
  return check_nvrtc(nvrtcGetCUBIN(program.handle, cubin.data()), "nvrtcGetCUBIN");
}
} // namespace

struct NEP_Compile::Impl {
  struct Module {
    CUmodule handle = nullptr;
    std::vector<CUfunction> kernels;
  };

  std::vector<Module> modules;
  std::vector<std::string> kernel_names;

  ~Impl()
  {
    if (modules.empty()) {
      return;
    }
    DeviceGuard guard;
    for (size_t device = 0; device < modules.size(); ++device) {
      if (modules[device].handle && guard.select(static_cast<int>(device))) {
        const CUresult result = cuModuleUnload(modules[device].handle);
        if (result != CUDA_SUCCESS) {
          std::cerr << "Warning: NEP NVRTC could not unload module on GPU " << device << ": "
                    << driver_error(result) << std::endl;
        }
      }
    }
  }
};

NEP_Compile::NEP_Compile(const NEP_Compile_Config& config)
{
  if (!validate_nep_compile_config(config)) {
    return;
  }
  impl_.reset(new Impl);

  const char* source = nullptr;
  std::vector<const char*> names;
  std::vector<const char*> texts;
  for (const auto& entry : nep_jit_sources::sources) {
    if (config.source_file == entry.name) {
      source = entry.text;
    } else if (entry.is_header) {
      names.push_back(entry.name);
      texts.push_back(entry.text);
    }
  }
  if (!source) {
    warning_nep_compile("Missing embedded JIT source " + config.source_file);
    return;
  }
  const std::string config_text = make_nep_compile_config_text(config);
  names.push_back("nep_special_config.cuh");
  texts.push_back(config_text.c_str());

  int device_count = 0;
  if (!check_runtime(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) {
    return;
  }
  if (device_count < 1) {
    warning_nep_compile("No CUDA device is visible.");
    return;
  }
  if (!check_driver(cuInit(0), "cuInit")) {
    return;
  }

  int num_supported = 0;
  if (!check_nvrtc(nvrtcGetNumSupportedArchs(&num_supported), "nvrtcGetNumSupportedArchs")) {
    return;
  }
  if (num_supported < 1) {
    warning_nep_compile("NVRTC reports no supported GPU architectures.");
    return;
  }
  std::vector<int> supported(num_supported);
  if (!check_nvrtc(nvrtcGetSupportedArchs(supported.data()), "nvrtcGetSupportedArchs")) {
    return;
  }

  std::vector<int> architectures(device_count);
  for (int device = 0; device < device_count; ++device) {
    cudaDeviceProp properties;
    if (!check_runtime(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties")) {
      return;
    }
    const int architecture = properties.major * 10 + properties.minor;
    if (std::find(supported.begin(), supported.end(), architecture) == supported.end()) {
      warning_nep_compile("NVRTC does not support sm_" + std::to_string(architecture) + ".");
      return;
    }
    architectures[device] = architecture;
  }

  std::map<int, std::vector<char>> cubins;
  for (const int architecture : architectures) {
    if (cubins.count(architecture) != 0) {
      continue;
    }
    printf(
      "Compile specialized %s training kernels with NVRTC (sm_%d).\n",
      config.model_name.c_str(),
      architecture);
    printf(
      "    types=%d, dim=%d, neurons=%d, n_max=(%d,%d), "
      "basis=(%d,%d), l_max=%d.\n",
      config.num_types,
      config.ann_dim,
      config.num_neurons1,
      config.n_max_radial,
      config.n_max_angular,
      config.basis_size_radial,
      config.basis_size_angular,
      config.L_max);
    fflush(stdout);
    const auto start = std::chrono::steady_clock::now();
    if (!compile_cubin(
          config.source_file.c_str(), source, names, texts, architecture, cubins[architecture])) {
      return;
    }
    const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("    Compilation time: %.3f s.\n", seconds);
  }

  DeviceGuard guard;
  impl_->modules.resize(device_count);
  for (int device = 0; device < device_count; ++device) {
    // Before CUDA 12, cudaSetDevice alone does not initialize the primary context.
    if (
      !guard.select(device) ||
      !check_runtime(
        cudaFree(nullptr), "Initialize CUDA context on GPU " + std::to_string(device)) ||
      !check_driver(
        cuModuleLoadData(&impl_->modules[device].handle, cubins.at(architectures[device]).data()),
        "cuModuleLoadData on GPU " + std::to_string(device))) {
      return;
    }
  }
  valid_ = true;
}

NEP_Compile::~NEP_Compile() = default;

bool NEP_Compile::load_kernel(const char* name, int& kernel)
{
  if (!valid_) {
    return false;
  }
  DeviceGuard guard;
  std::vector<CUfunction> functions(impl_->modules.size());
  for (size_t device = 0; device < impl_->modules.size(); ++device) {
    if (
      !guard.select(static_cast<int>(device)) ||
      !check_driver(
        cuModuleGetFunction(&functions[device], impl_->modules[device].handle, name),
        std::string("cuModuleGetFunction (") + name + ") on GPU " + std::to_string(device))) {
      return false;
    }
  }
  kernel = static_cast<int>(impl_->kernel_names.size());
  impl_->kernel_names.emplace_back(name);
  for (size_t device = 0; device < impl_->modules.size(); ++device) {
    impl_->modules[device].kernels.push_back(functions[device]);
  }
  return true;
}

void NEP_Compile::launch(int kernel, int grid_size, int block_size, void** parameters) const
{
  const CUresult result = cuLaunchKernel(
    impl_->modules[device_].kernels[kernel],
    grid_size,
    1,
    1,
    block_size,
    1,
    1,
    0,
    nullptr,
    parameters,
    nullptr);
  if (result != CUDA_SUCCESS) {
    std::cerr << "Specialized NVRTC kernel launch failed in " << impl_->kernel_names[kernel]
              << " on GPU " << device_ << ": " << driver_error(result) << std::endl;
    std::exit(1);
  }
#ifdef STRONG_DEBUG
  const cudaError_t sync_error = cudaDeviceSynchronize();
  if (sync_error != cudaSuccess) {
    std::cerr << "Specialized NVRTC kernel execution failed in " << impl_->kernel_names[kernel]
              << " on GPU " << device_ << ": " << cudaGetErrorString(sync_error) << std::endl;
    std::exit(1);
  }
#endif
}

#else

struct NEP_Compile::Impl {
};

NEP_Compile::NEP_Compile(const NEP_Compile_Config& config)
{
#if defined(USE_HIP)
  (void)config;
  warning_nep_compile("nep_compile on is not supported by the HIP build.");
#elif defined(_WIN32)
  (void)config;
  warning_nep_compile("nep_compile on is supported on Linux only.");
#else
  if (validate_nep_compile_config(config)) {
    warning_nep_compile("NVRTC specialization was unavailable when NEP was built.");
  }
#endif
}

NEP_Compile::~NEP_Compile() = default;

bool NEP_Compile::load_kernel(const char*, int&) { return false; }

void NEP_Compile::launch(int, int, int, void**) const { std::abort(); }

#endif
