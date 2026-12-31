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
#include <stdio.h>

struct SW_Parameters {
  static constexpr int max_types = 3;
  static constexpr int num_pair_params = 7;
  static constexpr int num_triplet_params = 2;
  float pair[max_types * max_types][num_pair_params];
  float triplet[max_types * max_types * max_types][num_triplet_params];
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
  SW_Parameters params_{};
  Typed_Angular_Workspace<float> workspace_;
};
