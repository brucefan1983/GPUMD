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

/**
 * NNAP interface for GPUMD
 */

#pragma once
#include "force/mlip/mlip.cuh"
#include "force/neighbor.cuh"
#include "force/potential.cuh"
#include "utilities/common.cuh"
#include <jni.h>

class NNAP : public Potential
{
public:
  struct ZBL {
    bool enabled = false;
    float rc_inner = 1.0f;
    float rc_outer = 2.0f;
    int atomic_numbers[NUM_ELEMENTS];

    bool use_typewise_cutoff = false;
    float typewise_cutoff_factor = 0.0f;
  };

  explicit NNAP(const MLIP_Config& config);
  ~NNAP() override;

  void compute(const Force_Input& input) override;
  void reset_state() override;

private:
  ZBL zbl_;

  JNIEnv* mEnv_ = NULL;
  jobject mCore_ = NULL;
  Neighbor neighbor_;
  int nn_max_ = 200;
  int num_types_ = 0;

  GPU_Vector<float> nl_dx_;
  GPU_Vector<float> nl_dy_;
  GPU_Vector<float> nl_dz_;
};
