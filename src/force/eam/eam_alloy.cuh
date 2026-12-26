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

  GPU_Vector<int> NN;
  GPU_Vector<int> NL;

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
  EAMAlloy(const char*, const int number_of_atoms);
  virtual ~EAMAlloy(void);
  void initialize_eamalloy(const char*);

protected:
  void compute_forces(
    const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&) override;

  EAMAlloy_Data eam_data_;
};
