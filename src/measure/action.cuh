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
#include "model/local_atoms.cuh"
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
  virtual double neighbor_cutoff() const { return 0.0; }

  void bind(MultiGPU& multigpu, Measure_Sample& sample)
  {
    sample_ = &sample;
    multigpu_ = multigpu.distributed() ? &multigpu : nullptr;
  }
  enum class Update { None, Position, BeforeForce, AfterForce };
  void apply_every_step(int sample_interval = 0, Update phase = Update::AfterForce)
  {
    update_ = phase;
    sample_every(sample_interval);
  }
  Update update_phase() const { return update_; }
  bool samples(int step) const
  {
    return end_interval_ == 1 || (end_interval_ > 0 && due(step, end_interval_)) ||
           (other_interval_ && due(step, other_interval_));
  }

  double structure_cutoff() const { return structure_cutoff_; }
  bool reads_thermo() const { return sample_data_ != Sample::Atoms; }
  bool reads_atoms() const { return sample_data_ != Sample::Thermo; }
  bool needs_unwrapped_after_force() const { return unwrapped_after_force_; }
  bool needs_unwrapped_position(int step) const
  {
    return unwrapped_interval_ > 0 && due(step, unwrapped_interval_);
  }
  bool sync_after_end_of_step() const { return sync_after_end_of_step_; }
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

  virtual void setup_force(double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&) {}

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
    sync_after_end_of_step_ = false;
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

  virtual void post_force(int, double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&) {}

  virtual void post_run(
    const int /* number_of_steps */,
    const double /* time_step */,
    Integrate& /* integrate */,
    Atom& /* atom */,
    Box& /* box */)
  {
  }

protected:
  Local_Atom_Range get_local_atoms(Atom& atom) const { return make_atom_range(multigpu_, atom); }
  int local_count() const { return multigpu_ ? multigpu_->number_of_partitions() : 1; }
  bool distributed() const { return multigpu_ != nullptr; }
  void accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width);
  void share_force_sum(std::vector<GPU_Vector<double>>& partial);
  const GPU_Vector<float>& model_bec(Atom& atom, Force& force) const;
  const GPU_Vector<float>& model_charge(Atom& atom, Force& force) const;
  Measure_Sample* sample_ = nullptr;
  MultiGPU* multigpu_ = nullptr;
  bool sync_after_end_of_step_ = true;
  enum class Sample { Atoms, Thermo, Both };
  void sample_every(int interval, Sample data = Sample::Atoms, int other = 0)
  {
    end_interval_ = interval;
    other_interval_ = other;
    sample_data_ = data;
  }

  void sample_history(int interval)
  {
    sample_every(interval);
    sync_after_end_of_step_ = false;
  }

  void sample_structure(int interval, double cutoff)
  {
    sample_every(interval);
    structure_cutoff_ = cutoff;
  }

  void request_unwrapped_after_force(Atom& atom)
  {
    atom.enable_unwrapped_position();
    unwrapped_after_force_ = true;
  }

  void request_unwrapped_position(Atom& atom, int interval)
  {
    atom.enable_unwrapped_position();
    unwrapped_interval_ = interval;
  }

  static bool due(int step, int interval) { return (step + 1) % interval == 0; }

private:
  Sample sample_data_ = Sample::Both;
  double structure_cutoff_ = 0.0;
  bool unwrapped_after_force_ = false;
  int unwrapped_interval_ = 0;
  std::vector<double> host_values_;
  Update update_ = Update::None;
  int end_interval_ = 1;
  int other_interval_ = 0;
};
