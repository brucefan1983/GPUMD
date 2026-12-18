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

struct ADP_Data {
  GPU_Vector<double4> F_rho, rho_r, phi_r, u_r, w_r;
  GPU_Vector<double> Fp, mu, lambda;
  GPU_Vector<int> NN, NL;
};

class ADP : public Potential
{
public:
  ADP(const char* file_potential, const int number_of_atoms);
  virtual ~ADP(void);
  void compute(
    const int number_of_atoms,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;
  void initialize(const char* file_potential, const int number_of_atoms);
  void ensure_capacity(int number_of_atoms);

private:
  int nrho_, nr_;
  double drho_, dr_;
  ADP_Data data_;
  NeighborManager neighbor_manager_;
};
