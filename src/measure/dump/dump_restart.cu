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

/*-----------------------------------------------------------------------------------------------100
Dump a restart file

Major contributors:
  Zheyong Fan: Initial implementation.
  Chengbing Chen: Spin-state restart data.
--------------------------------------------------------------------------------------------------*/

#include "dump_restart.cuh"
#include "measure/sample.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <vector>

Dump_Restart::Dump_Restart(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "dump_restart";
  sync_after_end_of_step_ = false;
}

void Dump_Restart::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2) {
    PRINT_INPUT_ERROR("dump_restart should have 1 parameter.");
  }
  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("restart dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("restart dump interval should > 0.");
  }
  dump_ = true;
  printf("Dump restart every %d steps.\n", dump_interval_);
}

void Dump_Restart::pre_run(
  const int, const double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&)
{
  if (dump_) {
    // nothing
  }
}

static void write_restart(const Atom& atom, const Box& box, const std::vector<Group>& group)
{
  FILE* fid = my_fopen("restart.xyz", "w");

  const int number_of_atoms = atom.number_of_atoms;
  fprintf(fid, "%d\n", number_of_atoms);

  fprintf(
    fid, "pbc=\"%c %c %c\" ", box.pbc_x ? 'T' : 'F', box.pbc_y ? 'T' : 'F', box.pbc_z ? 'T' : 'F');

  fprintf(
    fid,
    "Lattice=\"%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\" ",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);

  fprintf(fid, "Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3");
  if (atom.has_spin) {
    fprintf(fid, ":spin:R:3");
    if (atom.spin_velocity_initialized) {
      fprintf(fid, ":spin_vel:R:3");
    }
  }
  if (!group.empty()) {
    fprintf(fid, ":group:I:%d", int(group.size()));
  }
  fprintf(fid, "\n");

  for (int n = 0; n < number_of_atoms; n++) {
    const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
    fprintf(
      fid,
      "%s %.17g %.17g %.17g %.17g %.17g %.17g %.17g ",
      atom.get_symbol(n).c_str(),
      atom.cpu_position_per_atom[n],
      atom.cpu_position_per_atom[n + number_of_atoms],
      atom.cpu_position_per_atom[n + 2 * number_of_atoms],
      atom.cpu_mass[n],
      atom.cpu_velocity_per_atom[n] * natural_to_A_per_fs,
      atom.cpu_velocity_per_atom[n + number_of_atoms] * natural_to_A_per_fs,
      atom.cpu_velocity_per_atom[n + 2 * number_of_atoms] * natural_to_A_per_fs);

    if (atom.has_spin) {
      fprintf(
        fid,
        "%.17g %.17g %.17g ",
        atom.cpu_spin_per_atom[n],
        atom.cpu_spin_per_atom[n + number_of_atoms],
        atom.cpu_spin_per_atom[n + 2 * number_of_atoms]);
      if (atom.spin_velocity_initialized) {
        const double natural_to_per_fs = 1.0 / TIME_UNIT_CONVERSION;
        fprintf(
          fid,
          "%.17g %.17g %.17g ",
          atom.cpu_spin_velocity_per_atom[n] * natural_to_per_fs,
          atom.cpu_spin_velocity_per_atom[n + number_of_atoms] * natural_to_per_fs,
          atom.cpu_spin_velocity_per_atom[n + 2 * number_of_atoms] * natural_to_per_fs);
      }
    }

    for (const auto& g : group) {
      fprintf(fid, "%d ", g.cpu_label[n]);
    }

    fprintf(fid, "\n");
  }

  fflush(fid);
  fclose(fid);
}

void Dump_Restart::end_of_step(
  const int,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force&)
{
  if (!dump_)
    return;
  if ((step + 1) % dump_interval_ != 0)
    return;

  if (multigpu_) {
    atom.cpu_position_per_atom = sample_->get(*multigpu_, &Atom::position_per_atom);
    atom.cpu_velocity_per_atom = sample_->get(*multigpu_, &Atom::velocity_per_atom);
    if (atom.has_spin) {
      atom.cpu_spin_per_atom = sample_->get(*multigpu_, &Atom::spin_per_atom);
      if (atom.spin_velocity_initialized) {
        atom.cpu_spin_velocity_per_atom = sample_->get(*multigpu_, &Atom::spin_velocity_per_atom);
      }
    }
  } else {
    sample_->position.get(atom.position_per_atom, atom.cpu_position_per_atom);
    sample_->velocity.get(atom.velocity_per_atom, atom.cpu_velocity_per_atom);
    if (atom.has_spin) {
      sample_->spin.get(atom.spin_per_atom, atom.cpu_spin_per_atom);
      if (atom.spin_velocity_initialized) {
        sample_->spin_velocity.get(atom.spin_velocity_per_atom, atom.cpu_spin_velocity_per_atom);
      }
    }
  }
  write_restart(atom, box, group);
}

void Dump_Restart::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (dump_) {
    dump_ = false;
  }
}
