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

/*----------------------------------------------------------------------------80
The FIRE minimizer for the quench of a replica in parallel replica dynamics.

It runs on the stream of the replica with the replica force evaluation, so
that replicas on one GPU can be quenched concurrently, and it returns whether
it converged, the number of steps and the final energy, which decide the
state of the replica.
------------------------------------------------------------------------------*/

#pragma once
#include "minimizer_fire.cuh"

class Replica_Force;

class Minimizer_FIRE_Replica : private Minimizer_FIRE
{
public:
  struct Result {
    bool converged = false;
    int steps = 0;
    double total_potential = 0.0;
    double force_max = 0.0;
  };

  Minimizer_FIRE_Replica(
    const int number_of_atoms, const int number_of_steps, const double force_tolerance);

  Result
  compute(Replica_Force& force, Box& box, Atom& atom, const gpuStream_t stream, const bool verbose);

private:
  using Minimizer_FIRE::compute;
};
