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
#include "utilities/gpu_scan.cuh"
class Atom;
class Box;

// choose between the two models
#define USE_GRAPHENE_TB
#ifdef USE_GRAPHENE_TB
#define number_of_orbitals_per_atom 1
#else
#define number_of_orbitals_per_atom 4
#endif

class LSQT : public Action
{
public:
#ifndef USE_GRAPHENE_TB
  struct TB {
    double onsite[number_of_orbitals_per_atom] = {-2.99, 3.71, 3.71, 3.71};
    double v_sss = -5.0;
    double v_sps = 4.7;
    double v_pps = 5.5;
    double v_ppp = -1.55;
    double nc = 6.5;
    double rc = 2.18;
    double r0 = 1.536329;
  };
#endif

  LSQT(const std::vector<std::string>& tokens);
  void parse(const std::vector<std::string>& tokens);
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
  void find_dos_and_velocity(Atom& atom, Box& box);
  void find_sigma(Atom& atom, Box& box, const int step);

private:
#ifndef USE_GRAPHENE_TB
  TB tb_;
#endif
  bool compute_ = false;
  int number_of_atoms_;
  int number_of_orbitals_;
  int transport_direction_;
  int number_of_moments_;
  int number_of_energy_points_;
  int number_of_steps_;
  double maximum_energy_;
  double time_step_;

  GPU_Exclusive_Scan cell_scan_;
  GPU_Vector<int> cell_count_;
  GPU_Vector<int> cell_count_sum_;
  GPU_Vector<int> cell_contents_;
  GPU_Vector<int> NN_atom_;
  GPU_Vector<int> NL_atom_;
  GPU_Vector<int> NN_;
  GPU_Vector<int> NL_;

  GPU_Vector<double> xx_;
  GPU_Vector<double> Hr_;
  GPU_Vector<double> Hi_;
  GPU_Vector<double> U_;

  GPU_Vector<double> slr_;
  GPU_Vector<double> sli_;
  GPU_Vector<double> srr_;
  GPU_Vector<double> sri_;
  GPU_Vector<double> scr_;
  GPU_Vector<double> sci_;

  std::vector<double> E_;
  std::vector<double> sigma_;
};
