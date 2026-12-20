#pragma once

#include "utilities/gpu_macro.cuh"
#ifndef USE_HIP
#include <cufft.h>
#endif
#include <memory>

class MultiGPU;

class Distributed_FFT
{
public:
  struct Range {
    int begin;
    int count;
  };

  struct Layout {
    int axis;
    int nx;
    int ny;
    int nz;
    Range planes;
    Range lines;

    __host__ __device__ int plane_size() const { return nx * ny; }
    __host__ __device__ int grid_size() const { return planes.count * plane_size(); }
    __host__ __device__ int spectrum_size() const { return lines.count * nz; }
  };

  Distributed_FFT(MultiGPU& devices, const int* dimensions, int fields);
  ~Distributed_FFT();

  const Layout& layout(int p) const;
  gpufftComplex* grid(int p);
  gpufftComplex* spectrum(int p);
  void forward();
  void inverse();

private:
  struct Workspace;
  std::unique_ptr<Workspace[]> work_;
  MultiGPU& devices_;
  int fields_;
  void transform(bool inverse);
};
