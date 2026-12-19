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
#include "measure/action.cuh"
#include "structure_partition.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Group;
class Atom;

class RDF : public Action
{

public:
  struct RDF_Para {
    int num_types;
    int num_RDFs;
    int num_bins;
    double volume;
    double rc;
    double rc_square;
    double dr;
    int type_index[NUM_ELEMENTS];
    int num_atoms[NUM_ELEMENTS];
    double density_global;
    double density_type[NUM_ELEMENTS];
  };

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void post_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    Atom& atom,
    Box& box) override;

  void parse(const std::vector<std::string>& tokens, const std::vector<int>& cpu_type_size);

  RDF(const std::vector<std::string>& tokens, const std::vector<int>& cpu_type_size);

private:
  int sampling_interval_ = 100;
  GPU_Vector<double> rdf_g_;
  std::vector<double> counts_;
  Structure_Cells cells_;
  RDF_Para rdf_para_;

  void find_rdf(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    Structure_Cells& cells,
    int num_centers,
    const int* centers,
    int total,
    GPU_Vector<double>& histogram);
};
