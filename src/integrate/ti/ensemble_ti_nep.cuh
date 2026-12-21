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
#include "integrate/ensemble_lan.cuh"
#include "integrate/langevin_utilities.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <math.h>
#include <memory>
#include <string>
#include <vector>

class RunInput;

class Ensemble_TI_Nep : public Ensemble_LAN
{
public:
  Ensemble_TI_Nep(
    const std::vector<std::string>& tokens, const Atom& atom, const RunInput& run_input);
  ~Ensemble_TI_Nep(void) override;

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
  double get_pe_nep2(const int number_of_atoms);
  void add_nep2_force(Atom& atom);
  void init(const int number_of_steps, const Atom& atom, const GPU_Vector<double>& thermo);
  void find_lambda(
    const int step,
    const Box& box,
    const std::vector<Group>& group,
    Atom& atom,
    GPU_Vector<double>& thermo);
  double switch_func(double t);
  double dswitch_func(double t);

protected:
  FILE* output_file_ = nullptr;
  double lambda_ = 0, dlambda_ = 0;
  int t_equil_ = -1, t_switch_ = -1;
  double pe_, pe_nep2_;
  double F_diff_ = 0; // Helmholtz free energy difference F(NEP1) - F(NEP2) (eV/atom)
  bool auto_switch_ = true;
  std::unique_ptr<Potential> nep2_;
  // per-atom properties computed with the second potential
  GPU_Vector<double> potential_nep2_;
  GPU_Vector<double> force_nep2_;
  GPU_Vector<double> virial_nep2_;
  std::vector<double> thermo_cpu_;

private:
  void close_output_file(const bool print_message);
};
