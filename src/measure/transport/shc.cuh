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
#include "measure/transport/correlation.cuh"
#include "utilities/gpu_vector.cuh"
class Group;

class SHC : public Action
{
public:
  int group_num;         // number of groups
  int compute = 0;       // 0 = not computing shc; 1 = computing shc
  int group_method = -1; // -1 means not using a group method
  int group_id = 0;      // calculating SHC for atoms in group id
  int sample_interval;   // sample interval for heat current
  int Nc;                // number of correlation points
  int direction;         // transport direction: 0=x; 1=y; 2=z
  int num_omega;         // number of frequency points
  double max_omega;      // maximum angular frequency

  SHC(const std::vector<std::string>& tokens, const std::vector<Group>& group);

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

  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void find_shc(const double dt_in_ps, const double d_omega);
  void average_k();

private:
  CorrelationHistory history_;
  int num_time_origins_;                         // number of time origins for ensemble average
  int group_size_;                               // number of atoms in group_id
  GPU_Vector<double> vx_, vy_, vz_;              // Nc frames of velocity data
  GPU_Vector<double> sx_, sy_, sz_;              // Nc frames of virial data
  GPU_Vector<double> ki_negative_, ko_negative_; // The correlation functions K(t) with t < 0
  GPU_Vector<double> ki_positive_, ko_positive_; // The correlation functions K(t) with t > 0
  std::vector<double> ki_, ko_;                  // The correlation functions K(t) with all t
  std::vector<double> shc_i_, shc_o_;            // The SHC(omega)
};
