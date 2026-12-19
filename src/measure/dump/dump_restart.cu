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

  atom.position_per_atom.copy_to_host(atom.cpu_position_per_atom.data());
  atom.velocity_per_atom.copy_to_host(atom.cpu_velocity_per_atom.data());
  if (atom.has_spin) {
    atom.spin_per_atom.copy_to_host(atom.cpu_spin_per_atom.data());
    if (atom.spin_velocity_initialized) {
      atom.spin_velocity_per_atom.copy_to_host(atom.cpu_spin_velocity_per_atom.data());
    }
  }
  write_restart(atom, box, group);
}

#ifdef USE_MULTIGPU
void Dump_Restart::end_of_step(
  const int step, MultiGPU& multigpu, Atom& atom, const Box& box, const std::vector<Group>& group)
{
  if (!dump_ || (step + 1) % dump_interval_ != 0)
    return;

  const size_t N = atom.number_of_atoms;
  std::vector<unsigned char> seen(N);
  size_t count = 0;
  std::vector<int> global_id;
  std::vector<double> position, velocity;
  for (int p = 0; p < multigpu.number_of_partitions(); ++p) {
    auto& part = multigpu.partition(p);
    const size_t n = part.atom.number_of_atoms;
    if (n == 0)
      continue;
    count += n;
    gpu_detail::Device_Guard guard(part.device_id);
    global_id.resize(n);
    position.resize(3 * n);
    velocity.resize(3 * n);
    part.stream.synchronize();
    part.global_id.copy_to_host(global_id.data(), n);
    part.atom.position_per_atom.copy_to_host(position.data(), 3 * n);
    part.atom.velocity_per_atom.copy_to_host(velocity.data(), 3 * n);
    for (size_t i = 0; i < n; ++i) {
      const size_t id = global_id[i];
      if (id >= N || seen[id]) {
        PRINT_INPUT_ERROR("Invalid global atom index in dump_restart.");
      }
      seen[id] = 1;
      for (int d = 0; d < 3; ++d) {
        atom.cpu_position_per_atom[id + d * N] = position[i + d * n];
        atom.cpu_velocity_per_atom[id + d * N] = velocity[i + d * n];
      }
    }
  }
  if (count != N) {
    PRINT_INPUT_ERROR("Missing atoms in dump_restart.");
  }
  write_restart(atom, box, group);
}
#endif

void Dump_Restart::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (dump_) {
    dump_ = false;
  }
}
