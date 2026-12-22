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
    GNU Lesser General Public License for more details. You should have received a copy of the GNU
   Lesser General Public License along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*-----------------------------------------------------------------------------------------------100
Dump energy/force/virial with all loaded potentials at a given interval.

Major contributors:
  Eric Lindgren: Initial implementation.
  Paul Erhart: Potential comparisons without changing the MD state.
  Zheyong Fan: Independent auxiliary models and shared potential evaluation.
--------------------------------------------------------------------------------------------------*/

#include "dump_observer.cuh"
#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "measure/dump/dump_thermo.cuh"
#include "measure/parse_utilities.cuh"
#include "measure/sample.cuh"
#include "model/box.cuh"
#include "potential_evaluator.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <vector>

Dump_Observer::Dump_Observer(
  const std::vector<std::string>& tokens,
  const Atom& atom,
  const RunInput& run_input,
  Potential_Evaluator& evaluator,
  Force& force)
  : evaluator_(evaluator)
{
  parse(tokens);
  auxiliary_potentials_ = load_observer_potentials(tokens, 5, atom, run_input, force);
  action_name = "dump_observer";
}

void Dump_Observer::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  printf("Dump observer.\n");

  if (num_param < 5) {
    PRINT_INPUT_ERROR("dump_observer requires two intervals and two output flags.");
  }
  if (!is_valid_int(tokens[1], &dump_interval_thermo_)) {
    PRINT_INPUT_ERROR("dump interval thermo should be an integer.");
  }
  if (dump_interval_thermo_ <= 0) {
    PRINT_INPUT_ERROR("dump interval thermo should > 0.");
  }
  if (!is_valid_int(tokens[2], &dump_interval_exyz_)) {
    PRINT_INPUT_ERROR("dump interval exyz should be an integer.");
  }
  if (dump_interval_exyz_ <= 0) {
    PRINT_INPUT_ERROR("dump interval exyz should > 0.");
  }

  printf("    .out every %d steps.\n", dump_interval_thermo_);
  printf("    .exyz every %d steps.\n", dump_interval_exyz_);

  if (!is_valid_int(tokens[3], &has_velocity_)) {
    PRINT_INPUT_ERROR("has_velocity should be an integer.");
  }
  if (has_velocity_ == 0) {
    printf("    without velocity data.\n");
  } else {
    printf("    with velocity data.\n");
  }

  if (!is_valid_int(tokens[4], &has_force_)) {
    PRINT_INPUT_ERROR("has_force should be an integer.");
  }
  if (has_force_ == 0) {
    printf("    without force data.\n");
  } else {
    printf("    with force data.\n");
  }
}

void Dump_Observer::pre_run(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  const int number_of_files = 1 + auxiliary_potentials_.size();
  for (int i = 0; i < number_of_files; i++) {
    const std::string file_number = (number_of_files == 1) ? "" : std::to_string(i);
    std::string exyz_filename = "observer" + file_number + ".xyz";
    exyz_files_.push_back(my_fopen(exyz_filename.c_str(), "a"));
    std::string thermo_filename = "observer" + file_number + ".out";
    thermo_files_.push_back(my_fopen(thermo_filename.c_str(), "a"));
  }
  cpu_total_virial_.resize(6);
  if (has_force_) {
    cpu_force_per_atom_.resize(atom.number_of_atoms * 3);
  }
  evaluator_.resize(atom.number_of_atoms, multigpu_);
}

void Dump_Observer::end_of_step(
  const int,
  const int step,
  const double global_time,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force& force)
{
  const bool write_thermo_now = (step + 1) % dump_interval_thermo_ == 0;
  const bool write_exyz_now = (step + 1) % dump_interval_exyz_ == 0;
  if (!write_thermo_now && !write_exyz_now)
    return;

  const int number_of_atoms_for_temperature =
    integrate.get_number_of_atoms_for_temperature(atom.number_of_atoms, group);
  const double temperature_target = integrate.get_target_temperature_of_step();

  const int number_of_potentials = 1 + auxiliary_potentials_.size();
  const auto& positions = evaluator_.prepare_positions(force, box, atom);
  for (int potential_index = 0; potential_index < number_of_potentials; potential_index++) {
    Potential& potential =
      potential_index == 0 ? force.get_potential(0) : *auxiliary_potentials_[potential_index - 1];
    evaluator_.compute(force, potential, box, positions, atom, group);
    evaluator_.find_thermo(integrate, box, atom, group);
    if (write_exyz_now) {
      write_exyz(global_time, box, atom, potential_index);
    }
    if (write_thermo_now) {
      // Ensemble::find_thermo stores the temperature, also under PIMD.
      write_thermo_row(
        thermo_files_[potential_index],
        evaluator_.get_thermo(),
        false,
        temperature_target,
        number_of_atoms_for_temperature,
        box);
    }
  }
}

void Dump_Observer::output_line2(const double time, const Box& box, FILE* fid_)
{
  // time
  fprintf(fid_, "Time=%.8f", time * TIME_UNIT_CONVERSION); // output time is in units of fs

  // PBC
  fprintf(
    fid_, " pbc=\"%c %c %c\"", box.pbc_x ? 'T' : 'F', box.pbc_y ? 'T' : 'F', box.pbc_z ? 'T' : 'F');

  // box
  fprintf(
    fid_,
    " Lattice=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\"",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);

  // energy and virial (symmetric tensor) in eV, and stress (symmetric tensor) in eV/A^3
  double cpu_thermo[8];
  evaluator_.get_thermo().copy_to_host(cpu_thermo, 8);
  evaluator_.sum_virial(cpu_total_virial_.data());

  fprintf(fid_, " energy=%.8f", cpu_thermo[1]);
  fprintf(
    fid_,
    " virial=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\"",
    cpu_total_virial_[0],
    cpu_total_virial_[3],
    cpu_total_virial_[4],
    cpu_total_virial_[3],
    cpu_total_virial_[1],
    cpu_total_virial_[5],
    cpu_total_virial_[4],
    cpu_total_virial_[5],
    cpu_total_virial_[2]);
  fprintf(
    fid_,
    " stress=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\"",
    cpu_thermo[2],
    cpu_thermo[5],
    cpu_thermo[6],
    cpu_thermo[5],
    cpu_thermo[3],
    cpu_thermo[7],
    cpu_thermo[6],
    cpu_thermo[7],
    cpu_thermo[4]);

  // Properties
  fprintf(fid_, " Properties=species:S:1:pos:R:3");

  if (has_velocity_) {
    fprintf(fid_, ":vel:R:3");
  }
  if (has_force_) {
    fprintf(fid_, ":forces:R:3");
  }

  // Over
  fprintf(fid_, "\n");
}

void Dump_Observer::write_exyz(
  const double global_time, const Box& box, Atom& atom, const int file_index)
{
  const int num_atoms_total = atom.number_of_atoms;
  FILE* fid_ = exyz_files_[file_index];
  if (multigpu_) {
    atom.cpu_position_per_atom = sample_->get(*multigpu_, &Atom::position_per_atom);
    if (has_velocity_)
      atom.cpu_velocity_per_atom = sample_->get(*multigpu_, &Atom::velocity_per_atom);
  } else {
    sample_->position.get(atom.position_per_atom, atom.cpu_position_per_atom);
    if (has_velocity_)
      sample_->velocity.get(atom.velocity_per_atom, atom.cpu_velocity_per_atom);
  }
  if (has_force_)
    evaluator_.copy_force(cpu_force_per_atom_);

  // line 1
  fprintf(fid_, "%d\n", num_atoms_total);

  // line 2
  output_line2(global_time, box, fid_);

  for (int n = 0; n < num_atoms_total; n++) {
    fprintf(fid_, "%s", atom.get_symbol(n).c_str());
    for (int d = 0; d < 3; ++d) {
      fprintf(fid_, " %.8f", atom.cpu_position_per_atom[n + num_atoms_total * d]);
    }
    if (has_velocity_) {
      const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
      for (int d = 0; d < 3; ++d) {
        fprintf(
          fid_, " %.8f", atom.cpu_velocity_per_atom[n + num_atoms_total * d] * natural_to_A_per_fs);
      }
    }
    if (has_force_) {
      for (int d = 0; d < 3; ++d) {
        fprintf(fid_, " %.8f", cpu_force_per_atom_[n + num_atoms_total * d]);
      }
    }
    fprintf(fid_, "\n");
  }

  fflush(fid_);
}

void Dump_Observer::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  for (auto* fid : exyz_files_) {
    fclose(fid);
  }
  for (auto* fid : thermo_files_) {
    fclose(fid);
  }
}
