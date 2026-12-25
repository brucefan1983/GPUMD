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
#include "force/force_domain.cuh"
#include <string>

class RunInput;

class NEP_Slab
{
public:
  void initialize(const RunInput& run_input, double cutoff);
  void prepare(const Force_Domain& domain);
  void add_correction(
    const Force_Domain& domain, const GPU_Vector<float>& charge, GPU_Vector<float>& D_real);

  void check_box(const Box& box) const;
  void check_bounds(const Box& box, const double* bounds) const;
  static void compute_bounds(const Force_Domain& domain, int blocks, double* partial);
  static void compute_moments(
    const Force_Domain& domain,
    const float* charge,
    int blocks,
    double* partial,
    double origin,
    bool use_first);
  static void correct(
    const Force_Domain& domain,
    const float* charge,
    float* derivative,
    const double* totals,
    double origin,
    const double* moments);

private:
  double cutoff_ = 0.0;
  std::string unsupported_command_;
  GPU_Vector<double> partial_;
  GPU_Vector<double> totals_;
};
