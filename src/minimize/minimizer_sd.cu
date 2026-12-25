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
The SD (steepest decent) minimizer.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "minimizer_sd.cuh"
#include "model/atom.cuh"
#include "model/atom_state.cuh"
#include "model/local_atoms.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

namespace
{
constexpr double decreasing_factor = 0.2;
constexpr double increasing_factor = 1.2;
constexpr double min_position_step = 1e-8;

__global__ void update_positions(
  const int n,
  const int fixed_group,
  const int* group_id,
  const double position_step,
  const double* force,
  const double* position,
  double* trial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 3 * n) {
    const double change =
      group_id && group_id[i % n] == fixed_group ? 0.0 : force[i] * position_step;
    trial[i] = position[i] + change;
  }
}
} // namespace

void Minimizer_SD::compute(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group)
{
  initialize_reduction(2);
  const auto atoms = get_local_atoms(atom);
  const bool partitioned = atoms.size() > 1;
  auto current = evaluate(force, box, atom, position_per_atom, group);
  Atom_State<double, true> saved_position, saved_force;
  Atom_State<int, true> images;
  bool retry = false;
  double position_step = 0.1;
  printf("\nEnergy minimization started.\n");
  for (int step = 0; step < number_of_steps_; ++step) {
    const double force_max = current.force_max;
    if (force_max < force_tolerance_) {
      printf("    step %d: f_max = %g eV/A.\n", step, force_max);
      break;
    }

    if (!retry) {
      saved_position.initialize(atoms, 3);
      saved_force.initialize(atoms, 3);
      if (partitioned)
        images.initialize(atoms, 3);
    }
    for (auto local_atoms : atoms) {
      auto& atom_data = local_atoms.atom;
      const int n = atom_data.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      auto& position = partitioned ? atom_data.position_per_atom : position_per_atom;
      if (!retry) {
        position.copy_to_device_async(saved_position.data(p), local_atoms.stream);
        atom_data.force_per_atom.copy_to_device_async(saved_force.data(p), local_atoms.stream);
        if (partitioned)
          atom_data.position_image.copy_to_device_async(images.data(p), local_atoms.stream);
      }
      const int* labels =
        fixed_group_ < 0 ? nullptr : local_atoms.group(group, fixed_grouping_method_).label.data();
      update_positions<<<(3 * n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
        n,
        fixed_group_,
        labels,
        position_step / force_max,
        saved_force.data(p),
        saved_position.data(p),
        position.data());
      GPU_CHECK_KERNEL
    }
    const auto next = evaluate(force, box, atom, position_per_atom, group);
    retry = next.energy > current.energy;
    if (retry) {
      saved_position.update();
      saved_force.update();
      if (partitioned) {
        images.update();
        for (auto local_atoms : atoms)
          if (local_atoms.atom.number_of_atoms)
            local_atoms.atom.position_image.copy_from_device_async(
              images.data(local_atoms.index), local_atoms.stream);
      }
      position_step *= decreasing_factor;
    } else {
      current = next;
      position_step *= increasing_factor;
    }
    if (position_step < min_position_step) {
      printf(
        "    step %d: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
        step + 1,
        current.energy,
        force_max);
      printf("    Position step is 0, SD minimizer can't find a better solution\n");
      break;
    }

    if (step == 0) {
      printf(
        "    step 0: total_potential = %.10f eV, f_max = %.10f eV/A.\n", current.energy, force_max);
    }
    if ((step + 1) % output_interval() == 0) {
      printf(
        "    step %d: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
        step + 1,
        current.energy,
        force_max);
    }
  }

  if (retry) {
    for (auto local_atoms : atoms) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      auto& position = partitioned ? local_atoms.atom.position_per_atom : position_per_atom;
      position.copy_from_device_async(saved_position.data(local_atoms.index), local_atoms.stream);
    }
    auto& work_position = partitioned ? position_per_atom : saved_position.fields().front();
    evaluate(force, box, atom, work_position, group);
  }
  printf("Energy minimization finished.\n");
}
