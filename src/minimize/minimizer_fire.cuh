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
#include "minimizer.cuh"
#include "model/atom_state.cuh"
#include "utilities/common.cuh"

struct FIRE_Cell {
  double force[9] = {};
  double velocity[9] = {};
};

class Minimizer_FIRE : public Minimizer
{
public:
  Minimizer_FIRE(const int number_of_atoms, const int number_of_steps, const double force_tolerance)
    : Minimizer(-1, 0, number_of_atoms, number_of_steps, force_tolerance)
  {
  }

  void compute(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group) override;

  Properties relax_fixed(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group,
    bool final_virial);

protected:
  struct Cell {
    Box& box;
    double scale;
    FIRE_Cell state;
    FIRE_Strain move(bool reset, double dt, double factor, double mix);
  };

  struct Step {
    double dt = 1.0 / TIME_UNIT_CONVERSION;
    double alpha = 0.25;
    int positive = 0;
    void adapt(bool reset, bool cell);
  };

  void initialize_fire(bool replica = false, bool cell = false);
  void reset_velocity(Atom& atom, gpuStream_t stream = nullptr);
  bool converged_fixed(const Properties& values, int step, bool verbose) const;
  void advance(
    Atom& atom,
    GPU_Vector<double>& position,
    Step& control,
    gpuStream_t stream,
    Cell* cell = nullptr);

private:
  void run_fixed(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group,
    Properties* result,
    bool final_virial);

  Atom_State<double, true> velocity_;
};
