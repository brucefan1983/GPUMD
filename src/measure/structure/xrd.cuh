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
#include <array>
#include <fstream>
#include <memory>

class XRD : public Action
{
public:
  XRD(const std::vector<std::string>& tokens, const std::vector<Group>& groups);
  ~XRD() override;

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& groups,
    Atom& atom,
    Box& box,
    Force& force) override;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& groups,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

private:
  struct Storage;
  void update_factors(Atom& atom, const std::vector<Group>& groups);
  void update_mesh(const Box& box);
  void sum_amplitudes(Atom& atom, size_t start, int count);

  int interval_;
  double wavelength_;
  double angle_min_ = 1.0;
  double angle_max_ = 179.0;
  bool use_lp_ = true;
  bool manual_ = false;
  std::array<double, 3> mesh_{1.0, 1.0, 1.0};
  std::array<double, 3> spacing_{};
  int grouping_method_ = -1;
  int group_id_ = -1;
  int number_selected_ = 0;
  std::ofstream output_;
  std::unique_ptr<Storage> storage_;
};
