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
  auto* multi = force.multigpu();
  initialize_reduction(multi, 2);
  auto current = evaluate(force, box, atom, position_per_atom, group);
  Atom trial;
  Atom_State<double, true> saved;
  Atom_State<int, true> images;
  if (!multi) {
    trial.number_of_atoms = number_of_atoms_;
    trial.position_per_atom.resize(static_cast<size_t>(number_of_atoms_) * 3);
    trial.force_per_atom.resize(static_cast<size_t>(number_of_atoms_) * 3);
    trial.potential_per_atom.resize(number_of_atoms_);
  }

  double position_step = 0.1;
  printf("\nEnergy minimization started.\n");
  for (int step = 0; step < number_of_steps_; ++step) {
    const double force_max = current.force_max;
    if (force_max < force_tolerance_) {
      printf("    step %d: f_max = %g eV/A.\n", step, force_max);
      break;
    }

    if (multi) {
      saved.initialize(make_atom_range(multi, atom), 3);
      images.initialize(make_atom_range(multi, atom), 3);
    }
    for (auto local_atoms : make_atom_range(multi, atom)) {
      auto& atom_data = local_atoms.atom;
      const int n = atom_data.number_of_atoms;
      if (!n)
        continue;
      if (multi) {
        atom_data.position_per_atom.copy_to_device_async(
          saved.data(local_atoms.index), local_atoms.stream);
        atom_data.position_image.copy_to_device_async(
          images.data(local_atoms.index), local_atoms.stream);
      }
      const int* labels =
        fixed_group_ < 0 ? nullptr : local_atoms.group(group, fixed_grouping_method_).label.data();
      update_positions<<<(3 * n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
        n,
        fixed_group_,
        labels,
        position_step / force_max,
        atom_data.force_per_atom.data(),
        multi ? atom_data.position_per_atom.data() : position_per_atom.data(),
        multi ? atom_data.position_per_atom.data() : trial.position_per_atom.data());
      GPU_CHECK_KERNEL
    }
    Properties next;
    if (multi) {
      next = evaluate(force, box, atom, position_per_atom, group);
    } else {
      force.compute(
        number_of_atoms_,
        box,
        trial.position_per_atom,
        atom.type,
        group,
        trial.potential_per_atom,
        trial.force_per_atom,
        atom.virial_per_atom);
      next = measure(trial);
    }

    if (next.energy > current.energy) {
      if (multi) {
        saved.update();
        images.update();
        for (auto local_atoms : make_atom_range(multi)) {
          if (!local_atoms.atom.number_of_atoms)
            continue;
          local_atoms.atom.position_per_atom.copy_from_device_async(
            saved.data(local_atoms.index), local_atoms.stream);
          local_atoms.atom.position_image.copy_from_device_async(
            images.data(local_atoms.index), local_atoms.stream);
        }
        current = evaluate(force, box, atom, position_per_atom, group);
      }
      position_step *= decreasing_factor;
    } else {
      if (!multi) {
        trial.position_per_atom.copy_to_device(position_per_atom.data());
        trial.force_per_atom.copy_to_device(atom.force_per_atom.data());
        trial.potential_per_atom.copy_to_device(atom.potential_per_atom.data());
      }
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

  printf("Energy minimization finished.\n");
}
