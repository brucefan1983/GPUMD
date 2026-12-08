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
#include "force/neighbor.cuh"
#include "force/potential.cuh"
#include "utilities/gpu_vector.cuh"
#include <stdio.h>

struct Tersoff_mini_Data {
  GPU_Vector<double> b;    // bond orders
  GPU_Vector<double> bp;   // derivative of bond orders
  GPU_Vector<double> f12x; // partial forces
  GPU_Vector<double> f12y;
  GPU_Vector<double> f12z;
  GPU_Vector<int> NN, NL; // neighbor list for angular-dependent potentials
};

struct Tersoff_mini_Para {
  double a[3];
  double b[3];
  double lambda[3];
  double mu[3];
  double beta[3];
  double n[3];
  double h[3];
  double r1[3];
  double r2[3];
  double pi_factor[3];
  double minus_half_over_n[3];
};

class Tersoff_mini : public Potential
{
public:
  Tersoff_mini(FILE*, int, const int num_atoms);
  virtual ~Tersoff_mini(void);
  virtual void compute(
    const int number_of_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;

protected:
  int num_types; // number of atom types
  Tersoff_mini_Data tersoff_mini_data;
  Tersoff_mini_Para para;
  NeighborManager neighbor_manager;
};
