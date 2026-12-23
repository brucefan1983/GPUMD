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
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Measure_Sample;
class Integrate;
class Force;

class Action
{
public:
  Action(void);
  virtual ~Action(void);

  void bind(Measure_Sample& sample) { sample_ = &sample; }

  bool samples(int step) const
  {
    return end_interval_ == 1 || due(step, end_interval_) ||
           (other_interval_ && due(step, other_interval_));
  }

  std::string action_name = "";

  virtual void pre_run(
    const int /* number_of_steps */,
    const double /* time_step */,
    Integrate& /* integrate */,
    std::vector<Group>& /* group */,
    Atom& /* atom */,
    Box& /* box */,
    Force& /* force */)
  {
  }

  virtual void setup_force(
    const double /* time_step */,
    Integrate& /* integrate */,
    std::vector<Group>& /* group */,
    Atom& /* atom */,
    Box& /* box */,
    Force& /* force */)
  {
  }

  virtual void end_of_step(
    const int /* number_of_steps */,
    const int /* step */,
    const double /* global_time */,
    Integrate& /* integrate */,
    std::vector<Group>& /* group */,
    Atom& /* atom */,
    Box& /* box */,
    GPU_Vector<double>& /* thermo */,
    Force& /* force */)
  {
  }

  virtual void post_integrate1(
    const int /* step */,
    const double /* time_step */,
    Integrate& /* integrate */,
    std::vector<Group>& /* group */,
    Atom& /* atom */,
    Box& /* box */,
    Force& /* force */)
  {
  }

  virtual void pre_force(
    const int /* number_of_steps */,
    const int /* step */,
    const double /* time_step */,
    Integrate& /* integrate */,
    std::vector<Group>& /* group */,
    Atom& /* atom */,
    Box& /* box */,
    Force& /* force */)
  {
  }

  virtual void post_force(
    const int /* step */,
    const double /* time_step */,
    Integrate& /* integrate */,
    std::vector<Group>& /* group */,
    Atom& /* atom */,
    Box& /* box */,
    Force& /* force */)
  {
  }

  virtual void post_run(
    const int /* number_of_steps */,
    const double /* time_step */,
    Integrate& /* integrate */,
    Atom& /* atom */,
    Box& /* box */)
  {
  }

protected:
  void sample_every(int interval, int other = 0)
  {
    end_interval_ = interval;
    other_interval_ = other;
  }

  static bool due(int step, int interval) { return (step + 1) % interval == 0; }

  Measure_Sample* sample_ = nullptr;

private:
  int end_interval_ = 1;
  int other_interval_ = 0;
};
