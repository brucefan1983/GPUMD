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
#include <cstdio>

struct EAMAlloy_Data {

  GPU_Vector<float4> F_rho_g;    // size = Nelements * nrho
  GPU_Vector<float4> rho_r_g;    // size = Nelements * nr
  GPU_Vector<float4> phi_r_g;    // size = Nelements * Nelements * nr   (r*phi)
  GPU_Vector<float> d_F_rho_i_g; // dF/drho per atom

  int Nelements;
  std::vector<std::string> elements_list;
  int nrho;
  float drho;
  int nr;
  float dr;
  float rc;
};

class EAMAlloy : public Potential
{
public:
  EAMAlloy(const char*, const int number_of_atoms, const int max_neighbor = 400);
  virtual ~EAMAlloy(void);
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
  void initialize_eamalloy(const char*, const int);

protected:
  EAMAlloy_Data eam_data;
  NeighborManager neighbor_manager;
};
