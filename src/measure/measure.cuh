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
#include "action.cuh"
#include "measure/observer/potential_evaluator.cuh"
#include "measure/sample.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;
class Integrate;
class Ensemble;
class RunInput;
class Measure
{
public:
  void bind(MultiGPU& multigpu);
  struct Step {
    bool atoms = false;
    bool thermo = false;
    bool unwrapped = false;
  };
  Step plan(int step);
  double neighbor_cutoff() const;
  bool has_updates() const
  {
    return !positions_.empty() || !before_force_.empty() || !after_force_.empty();
  }
  bool needs_unwrapped_after_force() const { return unwrapped_after_force_; }
  bool parse_action(
    const std::vector<std::string>& tokens,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    const std::string& first_potential_filename,
    const RunInput& run_input);

  void pre_run(
    const int number_of_steps,
    const double time_step,
    const bool adaptive_time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void setup_force(
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void finish_output() { sample_.finish_output(); }

  void post_run(
    const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box);

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force);

  void post_integrate1(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void pre_force(
    const int number_of_steps,
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

private:
  Measure_Sample sample_;
  bool unwrapped_after_force_ = false;
  std::vector<Action*> positions_, before_force_, after_force_;
  std::vector<Action*> samples_;
  MultiGPU* multigpu_ = nullptr;
  void check_compatibility(
    const bool adaptive_time_step,
    const Integrate& integrate,
    const std::vector<Group>& group,
    const Force& force) const;

  Potential_Evaluator& get_potential_evaluator();
  std::unique_ptr<Potential_Evaluator> potential_evaluator_;
  std::vector<std::unique_ptr<Action>> actions_;
};
