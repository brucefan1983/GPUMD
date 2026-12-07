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

#include "gpu_macro.cuh"
#include <cassert>
#include <cstdio>

// A full list must never be published or consumed after truncation. Fail on the
// device before the first invalid store, without synchronizing the host in the
// normal path. The trap keeps the check active even with NDEBUG.
static __device__ __forceinline__ void gpu_neighbor_capacity_trap()
{
#ifdef USE_HIP
  __builtin_trap();
#else
  __trap();
#endif
}

#define GPU_CHECK_NEIGHBOR(slot, capacity)                                                       \
  do {                                                                                           \
    const int neighbor_slot_ = (slot);                                                           \
    const int neighbor_capacity_ = (capacity);                                                   \
    if (neighbor_slot_ < 0 || neighbor_slot_ >= neighbor_capacity_) {                            \
      printf(                                                                                    \
        "\nNeighbor List Error:\n"                                                               \
        "    File:       %s\n"                                                                   \
        "    Line:       %d\n"                                                                   \
        "    Error text: %s %d.\n\n",                                                            \
        __FILE__,                                                                                \
        __LINE__,                                                                                \
        neighbor_slot_ < 0 ? "Invalid neighbor index:"                                           \
                           : "The number of neighbors exceeds the list capacity of",             \
        neighbor_slot_ < 0 ? neighbor_slot_ : neighbor_capacity_);                               \
      assert(false && "Neighbor list capacity exceeded");                                        \
      gpu_neighbor_capacity_trap();                                                              \
    }                                                                                            \
  } while (0)
