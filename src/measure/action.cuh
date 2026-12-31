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
#include "model/atom_state.cuh"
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

  static bool supports_partitions(const std::vector<std::string>& tokens, double* cutoff = nullptr);
  void bind(Measure_Sample& sample);
  enum class Update { None, Position, BeforeForce, AfterForce };
  enum class Sample { Atoms, Thermo, Both, Local };
  void apply_every_step(
    int sample_interval = 0, Update phase = Update::AfterForce, Sample data = Sample::Atoms)
  {
    update_ = phase;
    sample_every(sample_interval, data);
  }
  Update update_phase() const { return update_; }
  bool samples(int step) const
  {
    return end_interval_ == 1 || (end_interval_ > 0 && due(step, end_interval_)) ||
           (other_interval_ && due(step, other_interval_));
  }

  double structure_cutoff() const { return structure_cutoff_; }
  bool reads_thermo() const
  {
    return sample_data_ == Sample::Thermo || sample_data_ == Sample::Both;
  }
  bool needs_atom_sync() const
  {
    return sample_data_ == Sample::Atoms || sample_data_ == Sample::Both;
  }
  bool needs_unwrapped_position(int step) const
  {
    return unwrapped_interval_ > 0 && due(step, unwrapped_interval_);
  }
  bool sync_after_end_of_step() const;
  std::string action_name = "";

  virtual void
  pre_run(const int, const double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&)
  {
  }

  virtual void setup_force(double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&) {}

  virtual void end_of_step(
    const int,
    const int,
    const double,
    Integrate&,
    std::vector<Group>&,
    Atom&,
    Box&,
    GPU_Vector<double>&,
    Force&)
  {
    sync_after_end_of_step_ = false;
  }

  virtual void
  post_integrate1(const int, const double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&)
  {
  }

  virtual void pre_force(
    const int, const int, const double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&)
  {
  }

  virtual void post_force(
    int step, double, Integrate&, std::vector<Group>& group, Atom& atom, Box& box, Force& force)
  {
    reapply_force(step, group, atom, box, force);
  }
  virtual void reapply_force(int, const std::vector<Group>&, Atom&, Box&, Force&) {}
  virtual bool adds_magnetic_field() const { return false; }

  virtual void post_run(const int, const double, Integrate&, Atom&, Box&) {}

protected:
  Local_Atom_Range get_local_atoms(Atom& atom) const { return make_atom_range(atom); }
  int local_count() const;
  bool distributed() const;
  void add_atom_forces(Atom& atom, Atom_State<double, true>& forces);
  void accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width);
  void share_sum(std::vector<GPU_Vector<double>>& partial, size_t width, bool broadcast = true);
  const GPU_Vector<float>& model_bec(Atom& atom, Force& force) const;
  const GPU_Vector<float>& model_charge(Atom& atom, Force& force) const;
  Measure_Sample* sample_ = nullptr;
  bool sync_after_end_of_step_ = true;
  void sample_every(int interval, Sample data = Sample::Atoms, int other = 0)
  {
    end_interval_ = interval;
    other_interval_ = other;
    sample_data_ = data;
  }

  void sample_history(int interval, Sample data = Sample::Atoms)
  {
    sample_every(interval, data);
    sync_after_end_of_step_ = false;
  }

  void sample_structure(int interval, double cutoff)
  {
    sample_every(interval);
    structure_cutoff_ = cutoff;
  }

  void request_unwrapped_position(Atom& atom, int interval)
  {
    if (atom.position_per_atom.size())
      atom.enable_unwrapped_position();
    unwrapped_interval_ = interval;
  }

  static bool due(int step, int interval) { return (step + 1) % interval == 0; }

private:
  Sample sample_data_ = Sample::Both;
  double structure_cutoff_ = 0.0;
  int unwrapped_interval_ = 0;
  std::vector<double> host_values_;
  Update update_ = Update::None;
  int end_interval_ = 1;
  int other_interval_ = 0;
};
