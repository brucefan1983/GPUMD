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

struct Tersoff1988_Parameters {
  float a, b, lambda, mu, r1, r2, pi_factor;
  float beta, n, minus_half_over_n;
  float d2, h, gamma, gamma_c2_over_d2, alpha;
  int m;
};

class Tersoff1988 : public Potential
{
public:
  Tersoff1988(FILE*, int sum_of_types);
  virtual ~Tersoff1988(void);

protected:
  void compute_forces(
    const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&) override;

  int num_types_;
  GPU_Vector<Tersoff1988_Parameters> ters_;
  Typed_Angular_Workspace<float> workspace_;
};
