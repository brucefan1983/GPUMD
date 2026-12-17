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

#include "force/potential.cuh"
#include "meam_neighbors.cuh"
#include "meam_parameters.cuh"
#include "force/partition/partition.cuh"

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

struct MeamStatus {
  int rebuild, refresh, error;
  size_t entries;
  MeamScreeningResult screening;
};

struct MEAM_Data {
  MeamStatus* status = nullptr;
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
  GPU_Vector<int> local_type;
  GPU_Vector<double> local_position, local_energy, local_force, local_virial;
  size_t generation = 0;

  AtomArrays packed()
  {
    return {local_type, local_position, local_energy, local_force, local_virial};
  }
};

class MEAM : public Potential
{
public:
  MEAM(Partition& partition, int direction, const char* filename, int number_of_types);
  ~MEAM() override;
  void compute(
    int n,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    float) override;

private:
  Partition& partition_;
  int direction_;
  void initialize_data(MEAM_Data& data, const MeamParameters& input);
  void prepare_local(MEAM_Data& data, const LocalPartition& local, const Box& box);
  void compute_impl(
    MEAM_Data& data, const LocalPartition& local, Box& box, const AtomArrays& atoms, bool finish);
  MEAM_Data data_[Partition::max_partitions];
};
