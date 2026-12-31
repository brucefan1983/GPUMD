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
#include "force/angular_workspace.cuh"
#include "force/potential.cuh"
#include "utilities/gpu_vector.cuh"
#include <stdio.h>

struct SW_Parameters {
  float eps_A, B, sigma, rc, sigma_gamma, p, q, lambda, cos0;
};

class SW : public Potential
{
public:
  SW(FILE*, int num_of_types);
  virtual ~SW(void);

private:
  void compute_forces(
    const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&) override;

  int num_types_;
  GPU_Vector<double> pair_params_;
  GPU_Vector<double> triplet_params_;
  Angular_Workspace workspace_;
  SW_Parameters single_params_{};
  Typed_Angular_Workspace<float> single_workspace_;
};
