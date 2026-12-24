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
#include "integrate/ensemble/ensemble_lan.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <map>
#include <math.h>
#include <string>
#include <vector>

double sum_ti_energy(MultiGPU* multi, GPU_Vector<double>* energy);

class Ensemble_TI_Base : public Ensemble_LAN
{
protected:
  void initialize_springs(const Atom& atom, const GPU_Vector<double>& thermo, bool automatic);
  void collect_spring_constants();
  void set_spring_constants(const Atom& atom, bool zero = false);
  void add_spring_force(const Box& box, Atom& atom);
  double get_espring_sum();
  void update_springs();

  double lambda_ = 0;
  std::map<std::string, double> spring_map_;
  std::vector<double> cpu_k_;
  std::vector<double> thermo_cpu_;
  Atom_State<double> k_;
  Atom_State<double, true> position_0_;

private:
  std::vector<GPU_Vector<double>> energy_;
};

class Ensemble_TI : public Ensemble_TI_Base
{
public:
  Ensemble_TI(const std::vector<std::string>& tokens);
  ~Ensemble_TI(void) override;

  void finalize_run(const Atom& atom, const Box& box) override;

  void initialize_before_first_step(
    const double time_step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atoms,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void find_thermo(
    const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo);
  void init(const Atom& atom, const GPU_Vector<double>& thermo);

protected:
  FILE* output_file_ = nullptr;
  double pe_, espring_;

private:
  void close_output_file(const bool print_message);
};
