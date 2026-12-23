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
#include "multigpu/atom_state.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

struct Langevin_Region {
  double bounds[6];
};

class Langevin_State : public Atom_State<gpurandState>
{
public:
  void initialize(MultiGPU* multi, int n, int seed);
  void initialize_group(MultiGPU* multi, const Group& group, int label, int grouping_method = 0);
  void remove_momentum(MultiGPU* multi, Atom& atom);
  void apply(MultiGPU* multi, Atom& atom, double c1, double c2);
  double apply_group(MultiGPU& multi, int label, double c1, double c2);
  void apply_group(
    Atom& atom,
    const Group& group,
    int label,
    double c1,
    double c2,
    int p = 0,
    gpuStream_t stream = nullptr);
  static void measure_groups(
    const Atom& atom, const Group& group, double* ke, int label = -1, gpuStream_t stream = nullptr);
  GPU_Vector<double>& workspace(int p, int size);
  const GPU_Vector<double>* workspaces() const { return workspace_.data(); }

private:
  void initialize_partitions(
    MultiGPU& multi, int seed, const Group* group, int label, int grouping_method);
  std::vector<GPU_Vector<double>> workspace_;
  GPU_Pinned_Vector<double> partial_;
};
