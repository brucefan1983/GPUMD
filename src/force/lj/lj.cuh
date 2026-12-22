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
#include "force/classical.cuh"
#include <stdio.h>
#include <vector>

// TODO allow a much larger MAX_TYPE -> need to allocate GPU memory
#define MAX_TYPE 10 // == max number of potentials

struct LJ_Para {
  float s6e4[MAX_TYPE][MAX_TYPE];
  float s12e4[MAX_TYPE][MAX_TYPE];
  float cutoff_square[MAX_TYPE][MAX_TYPE];
};

class LJ : public Classical_Potential
{
public:
  LJ(FILE*, int, int);
  virtual ~LJ(void);
  void compute_forces(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const std::vector<Group>&) override;

protected:
  LJ_Para lj_para_;
};
