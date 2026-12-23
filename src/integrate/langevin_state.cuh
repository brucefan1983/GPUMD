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
#include "utilities/gpu_vector.cuh"
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

class Atom;
class Group;

struct Langevin_Region {
  double bounds[6];
};

class Langevin_State
{
public:
  void initialize(int n, int seed);
  void initialize_group(const Group& group, int label);
  void apply(Atom& atom, double c1, double c2);
  void apply_group(Atom& atom, const Group& group, int label, double c1, double c2);
  static void measure_groups(const Atom& atom, const Group& group, double* ke);
  static void remove_momentum(Atom& atom);
  gpurandState* data() { return states_.data(); }

private:
  GPU_Vector<gpurandState> states_;
};
