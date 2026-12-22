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
#include "meam_neighbors.cuh"
#include "meam_parameters.cuh"

struct MeamScreeningLimits {
  MeamScreen precise;
  float minimum_minus_one;
  float maximum_minus_one;
};

struct MeamEmbeddingGradient {
  double radial;
  double weight[3], weight2[3];
  double dipole[3], quadrupole[6], octupole[10];
  double quadrupole_trace, octupole_trace[3];
};

struct MeamScreeningResult {
  int active_count;
  int error;
};

struct MEAM_Data {
  MeamSettings settings;
  double candidate_radius;
  MeamNeighborList neighbors;
  GPU_Vector<MeamElement> elements;
  GPU_Vector<MeamScreeningLimits> screens;
  GPU_Vector<double> bounds;
  GPU_Vector<MeamSpline> tables;
  GPU_Vector<double> density_table, radial_exponents;
  GPU_Vector<MeamScreeningResult> screening_result;
  GPU_Vector<int> active_atoms, active_edges, k_bonds, k_count;
  GPU_Vector<double> bond_ci, bond_cj;
  size_t list_capacity = 0;
  GPU_Vector<double> screening, inverse_re;
  GPU_Vector<int> tabulate_density;
  GPU_Vector<unsigned long long> partial_screeners, certificates;
  GPU_Vector<unsigned char> previous_blocker;
  MeamNeighborReference screen_reference;
  GPU_Vector<MeamEmbeddingGradient> gradients;
};

class MEAM : public Classical_Potential
{
public:
  MEAM(const char* filename, int number_of_types);

  double partition_cutoff() const override { return meam_data_.candidate_radius; }

  void compute(
    const int n,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& energy,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;
  void compute_domain(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const Classical_Context& context) override;

private:
  void compute_forces(const Force_Domain& domain, bool rebuilt);
  MEAM_Data meam_data_;
};
