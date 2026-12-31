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
  Yongchao Wu: Initial implementation.
  Zheyong Fan: Check variable-cell FIRE convergence after the final update.
------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "minimizer_fire_box_change.cuh"
#include "model/atom.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>

FIRE_Strain Minimizer_FIRE::Cell::move(bool reset, double dt, double factor, double mix)
{
  FIRE_Strain strain = {};
  for (int i = 0; i < 9; ++i) {
    const double kick = (reset ? 0.0 : state.velocity[i]) + dt / 5.0 * state.force[i];
    state.velocity[i] = factor * kick + mix * state.force[i];
    strain.h[i] = state.velocity[i] * dt / scale;
  }

  double change[9] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        change[3 * i + j] += strain.h[3 * i + k] * box.cpu_h[3 * k + j];
  for (int i = 0; i < 9; ++i)
    box.cpu_h[i] += change[i];
  box.get_inverse();
  return strain;
}

void Minimizer_FIRE_Box_Change::compute(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group)
{
  initialize_fire(false, true);
  reset_velocity(atom);
  Cell cell{box, std::cbrt(box.get_volume()), {}};
  Step control;
  const double stress_tolerance_GPa = 1e-4;

  printf("\nEnergy minimization with changed box started.\n");

  for (int step = 0;; ++step) {
    const double volume = box.get_volume();
    if (!(volume > 0.0) || !std::isfinite(volume))
      PRINT_INPUT_ERROR("Variable-cell FIRE requires a positive finite volume.");
    const auto values = evaluate(force, box, atom, position_per_atom, group, true);
    bool finite = std::isfinite(values.energy) && std::isfinite(values.force_max);
    double stress[9];
    for (int i = 0; i < 9; ++i) {
      stress[i] = values.virial[i] / volume * 160.2176621;
      finite = finite && std::isfinite(stress[i]);
    }
    const double pressure = (stress[0] + stress[1] + stress[2]) / 3.0;
    if (!finite || !std::isfinite(pressure))
      PRINT_INPUT_ERROR("Variable-cell FIRE encountered a non-finite value.");
    double max_stress_component = 0.0;
    if (hydrostatic_strain_ == 1) {
      max_stress_component = std::abs(pressure);
      const double trace = values.virial[0] + values.virial[1] + values.virial[2];
      for (int i = 0; i < 9; ++i)
        cell.state.force[i] = i % 4 == 0 ? (trace / 3.0) / cell.scale : 0.0;
    } else {
      for (int i = 0; i < 9; ++i) {
        max_stress_component = std::max(max_stress_component, std::abs(stress[i]));
        cell.state.force[i] = values.virial[VIRIAL_ROW_MAJOR[i]] / cell.scale;
      }
    }
    const bool converged =
      values.force_max < force_tolerance_ && max_stress_component < stress_tolerance_GPa;
    const bool last = step == number_of_steps_;
    if (step % output_interval() == 0 || last || converged) {
      printf(
        "    step %d: total_potential = %.10f eV, f_max_atom = %.10f eV/A, pressure = %.6f GPa.\n",
        step,
        values.energy,
        values.force_max,
        pressure);
    }
    if (converged)
      printf(
        "  Converged! f_max_atom = %.2e < %.2e AND max_stress = %.2e GPa < %.2e GPa\n",
        values.force_max,
        force_tolerance_,
        max_stress_component,
        stress_tolerance_GPa);
    if (converged || last)
      break;
    advance(atom, position_per_atom, control, nullptr, &cell);
  }
  printf("Energy minimization finished.\n\n");
}
