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
The FIRE minimizer for the quench of a replica, see minimizer_fire_replica.cuh.
Reference: PhysRevLett 97, 170201 (2006)
           Computational Materials Science 175 (2020) 109584

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/replica/replica_force.cuh"
#include "minimizer_fire_replica.cuh"
#include "model/atom.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

Minimizer_FIRE_Replica::Minimizer_FIRE_Replica(
  const int number_of_atoms, const int number_of_steps, const double force_tolerance)
  : Minimizer_FIRE(number_of_atoms, number_of_steps, force_tolerance)
{
  initialize_fire(true);
}

Minimizer_FIRE_Replica::Result Minimizer_FIRE_Replica::compute(
  Replica_Force& force, Box& box, Atom& atom, const gpuStream_t stream, const bool verbose)
{
  if (stream == nullptr)
    PRINT_INPUT_ERROR("A replica quench requires an explicit GPU stream.");
  Result result;
  Step control;
  reset_velocity(stream);
  if (verbose)
    printf("\nEnergy minimization started.\n");
  for (int step = 0; step < number_of_steps_; ++step) {
    force.compute(
      atom.number_of_atoms,
      box,
      atom.position_per_atom,
      atom.type,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      stream);
    const auto values = measure(atom.force_per_atom, atom.potential_per_atom, nullptr, stream);
    result.force_max = values.force_max;
    result.total_potential = values.energy;
    if (!std::isfinite(result.force_max) || !std::isfinite(result.total_potential))
      PRINT_INPUT_ERROR("FIRE minimization encountered a non-finite value.");
    if (step_fixed(values, step, verbose, atom, atom.position_per_atom, control, stream)) {
      result.converged = true;
      if (!(values.force_max < force_tolerance_))
        result.force_max = 0.0;
      break;
    }
    result.steps = step + 1;
  }
  CHECK(gpuStreamSynchronize(stream));
  if (verbose)
    printf("Energy minimization finished.\n");
  return result;
}
