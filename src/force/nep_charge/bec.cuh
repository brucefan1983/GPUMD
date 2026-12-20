#pragma once
#include "utilities/gpu_macro.cuh"

static __device__ void
add_bec_pair(int i, int j, int owned, const float* r12, const float* f12, float* bec)
{
  float value[9];
  for (int d = 0; d < 9; ++d)
    value[d] = 0.5f * (r12[d / 3] * f12[d % 3]);
  if (i < owned) {
    for (int d = 0; d < 9; ++d)
      atomicAdd(bec + size_t(d) * owned + i, value[d]);
  }
  if (j < owned) {
    for (int d = 0; d < 9; ++d)
      atomicAdd(bec + size_t(d) * owned + j, -value[d]);
  }
}
