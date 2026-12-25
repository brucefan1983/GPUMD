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

#include <memory>

class Box;
class MultiGPU;

struct Reciprocal_Atoms {
  int stride;
  const float* charge;
  const float* C6;
  float* D_real;
  float* D_C6;
  double* potential;
  double* force;
  double* virial;
};

class Distributed_PPPM
{
public:
  Distributed_PPPM();
  ~Distributed_PPPM();
  void compute(
    MultiGPU& devices,
    const Box& box,
    const Reciprocal_Atoms* atoms,
    float alpha,
    bool need_peratom_virial,
    double mesh_spacing,
    bool has_charge,
    bool has_vdw);

private:
  struct Mesh;
  std::unique_ptr<Mesh> mesh_;
};
