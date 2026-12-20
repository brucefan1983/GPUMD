#pragma once
#include "utilities/gpu_macro.cuh"

static __device__ void
add_bec_pair(int n1, int n2, size_t N, const float* r12, const float* f12, float* g_bec)
{
  float value[9];
  for (int d = 0; d < 9; ++d) {
    value[d] = 0.5f * (r12[d / 3] * f12[d % 3]);
  }
  for (int d = 0; d < 9; ++d) {
    atomicAdd(&g_bec[n1 + d * N], value[d]);
  }
  for (int d = 0; d < 9; ++d) {
    atomicAdd(&g_bec[n2 + d * N], -value[d]);
  }
}
