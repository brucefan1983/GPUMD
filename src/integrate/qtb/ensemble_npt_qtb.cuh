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

#include "ensemble_qtb.cuh"
#include "integrate/ensemble_mttk.cuh"
#include "utilities/gpu_macro.cuh"
#include <string>
#include <vector>

class Ensemble_NPT_QTB : public Ensemble_MTTK
{
public:
  Ensemble_NPT_QTB(const std::vector<std::string>& tokens);

  void compute1(
    const double time_step,
    const int step,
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
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) override;

private:
  QTB_Bath bath_;
  int qtb_N_f_;
  double qtb_f_max_ = 200.0;

protected:
  void init_mttk(
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override;
  void get_target_temp(
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override;
};
