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
#include "multigpu/multigpu.cuh"
#include "utilities/gpu_macro.cuh"

#define MIN_POSITION_STEP 1e-8

const double decreasing_factor = 0.2;
const double increasing_factor = 1.2;

namespace
{

__global__ void update_positions(
  const int size,
  const double position_step,
  const double* force_per_atom,
  const double* position_per_atom,
  double* position_per_atom_temp)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < size) {
    const double position_change = force_per_atom[n] * position_step;
    position_per_atom_temp[n] = position_per_atom[n] + position_change;
  }
}

__global__ void update_positions_with_fixed_group(
  const int size,
  const int num_atoms,
  const int fixed_group,
  const int* group_id,
  const double position_step,
  const double* force_per_atom,
  const double* position_per_atom,
  double* position_per_atom_temp)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < size) {
    double position_change = 0.0;
    if (group_id[n % num_atoms] != fixed_group) {
      position_change = force_per_atom[n] * position_step;
    }
    position_per_atom_temp[n] = position_per_atom[n] + position_change;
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
  auto* multigpu = force.multigpu();
  std::vector<double> position;
  std::vector<int> image;
  if (multigpu) {
    evaluate(force, box, atom, position_per_atom, group);
  } else {
    position_per_atom_temp_.resize(static_cast<size_t>(number_of_atoms_) * 3);
    force_per_atom_temp_.resize(static_cast<size_t>(number_of_atoms_) * 3);
    potential_per_atom_temp_.resize(number_of_atoms_);
    force.compute(
      atom.number_of_atoms,
      box,
      position_per_atom,
      atom.type,
      group,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom);
  }

  double position_step = 0.1;
  int base = (number_of_steps_ >= 10) ? (number_of_steps_ / 10) : 1;

  printf("\nEnergy minimization started.\n");

  for (int step = 0; step < number_of_steps_; ++step) {
    if (!multigpu)
      calculate_force_square_max(atom.force_per_atom);
    const double force_max = sqrt(cpu_force_square_max_[0]);

    if (force_max < force_tolerance_) {
      printf("    step %d: f_max = %g eV/A.\n", step, force_max);
      break;
    }

    const int size = number_of_atoms_ * 3;

    if (multigpu) {
      multigpu->gather(&Atom::position_image, image);
      position = cpu_position_;
      const double scale = position_step / force_max;
      for (int i = 0; i < size; ++i) {
        if (
          fixed_group_ < 0 ||
          group[fixed_grouping_method_].cpu_label[i % number_of_atoms_] != fixed_group_)
          cpu_position_[i] += scale * cpu_force_[i];
      }
      multigpu->scatter(&Atom::position_per_atom, cpu_position_);
      const double energy = cpu_total_potential_[0];
      evaluate(force, box, atom, position_per_atom, group);
      if (cpu_total_potential_[0] > energy) {
        multigpu->scatter(&Atom::position_per_atom, position);
        multigpu->scatter(&Atom::position_image, image);
        evaluate(force, box, atom, position_per_atom, group);
        position_step *= decreasing_factor;
      } else {
        position_step *= increasing_factor;
      }
    } else {
      if (fixed_group_ < 0) {
        update_positions<<<(size - 1) / 128 + 1, 128>>>(
          size,
          position_step / force_max,
          atom.force_per_atom.data(),
          position_per_atom.data(),
          position_per_atom_temp_.data());
      } else {
        update_positions_with_fixed_group<<<(size - 1) / 128 + 1, 128>>>(
          size,
          number_of_atoms_,
          fixed_group_,
          group[fixed_grouping_method_].label.data(),
          position_step / force_max,
          atom.force_per_atom.data(),
          position_per_atom.data(),
          position_per_atom_temp_.data());
      }

      force.compute(
        atom.number_of_atoms,
        box,
        position_per_atom_temp_,
        atom.type,
        group,
        potential_per_atom_temp_,
        force_per_atom_temp_,
        atom.virial_per_atom);

      calculate_total_potential(atom.potential_per_atom, true);

      if (cpu_total_potential_[1] > cpu_total_potential_[0]) {
        position_step *= decreasing_factor;
      } else {
        position_per_atom_temp_.copy_to_device(position_per_atom.data());
        force_per_atom_temp_.copy_to_device(atom.force_per_atom.data());
        potential_per_atom_temp_.copy_to_device(atom.potential_per_atom.data());
        cpu_total_potential_[0] = cpu_total_potential_[1];
        position_step *= increasing_factor;
      }
    }

    const double total_potential_smaller = cpu_total_potential_[0];

    if (position_step < MIN_POSITION_STEP) {
      printf(
        "    step %d: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
        step + 1,
        total_potential_smaller,
        force_max);
      printf("    Position step is 0, SD minimizer can't find a better solution\n");
      break;
    }

    if (step == 0) {
      printf(
        "    step 0: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
        total_potential_smaller,
        force_max);
    }
    if ((step + 1) % base == 0) {
      printf(
        "    step %d: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
        step + 1,
        total_potential_smaller,
        force_max);
    }
  }

  printf("Energy minimization finished.\n");
}
