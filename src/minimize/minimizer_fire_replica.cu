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
References:
  Phys. Rev. Lett. 97, 170201 (2006).
  Comput. Mater. Sci. 175, 109584 (2020).

Major contributors:
  Wenhao Luo: Initial implementation.
  Zheyong Fan: Check convergence after the last quench update.
------------------------------------------------------------------------------*/

#include "force/replica/replica_force.cuh"
#include "minimizer_fire_replica.cuh"
#include "model/atom.cuh"
#include "utilities/error.cuh"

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
  reset_velocity(atom, stream);
  if (verbose)
    printf("\nEnergy minimization started.\n");
  for (;;) {
    force.compute(box, atom, stream);
    const auto values = measure(atom, false, stream);
    result.converged = converged_fixed(values, result.steps, verbose);
    if (result.converged || result.steps == number_of_steps_) {
      result.force_max = values.force_max;
      result.total_potential = values.energy;
      break;
    }
    advance(atom, atom.position_per_atom, control, stream);
    ++result.steps;
  }
  if (verbose)
    printf("Energy minimization finished.\n");
  return result;
}
