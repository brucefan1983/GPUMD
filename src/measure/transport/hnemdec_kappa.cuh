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
#include "transport_buffer.cuh"
#include "utilities/gpu_vector.cuh"

class HNEMDEC : public Action
{
public:
  int compute = -1; // 0 for heat flow algorithm, i(0<i<number_of_types+1) means producing (i-1)th
                    // element's mass flow as dissipation flux in color conductivity algorithm
  int output_interval; // average the data every so many time steps

  // the driving force vector
  double fe_x = 0.0;
  double fe_y = 0.0;
  double fe_z = 0.0;
  double fe = 0.0; // magnitude of the driving force vector

  int number_of_types = 0;
  int NUM_OF_DIFFUSION_COMPONENTS = 0;
  std::vector<double> cpu_mass_type; // atom types' mass
  TransportBuffer mass_type;
  double FACTOR = 0.0;

  TransportBuffer heat_all;
  TransportBuffer diffusion_all;

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void post_force(
    const int step,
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

  HNEMDEC(const std::vector<std::string>& tokens);
  void parse(const std::vector<std::string>& tokens);

private:
  TransportBuffer coefficient_;
  std::vector<GPU_Vector<double>> tensor_per_atom_;
  TransportBuffer tensor_sum_;
};
