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
Dump thermo data to a file at a given interval.

Major contributors:
  Zheyong Fan: Initial implementation.
  Paul Erhart: Corrected kinetic-energy output with moving atom groups.
--------------------------------------------------------------------------------------------------*/

#include "dump_thermo.cuh"
#include "integrate/integrate.cuh"
#include "model/box.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"

Dump_Thermo::Dump_Thermo(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "dump_thermo";
}

void Dump_Thermo::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2) {
    PRINT_INPUT_ERROR("dump_thermo should have 1 parameter.");
  }
  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("thermo dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("thermo dump interval should > 0.");
  }
  printf("Dump thermo every %d steps.\n", dump_interval_);
}

static void write_thermo_row(
  FILE* fid,
  const double* thermo,
  const bool thermo_holds_kinetic_energy,
  const double temperature_target,
  const int number_of_atoms_for_temperature,
  const Box& box)
{
  double energy_kin, temperature;
  if (thermo_holds_kinetic_energy) {
    energy_kin = thermo[0];
    temperature = temperature_target;
  } else {
    energy_kin = 1.5 * number_of_atoms_for_temperature * K_B * thermo[0];
    temperature = thermo[0];
  }

  // stress components are in Voigt notation: xx, yy, zz, yz, xz, xy
  fprintf(
    fid,
    "%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e",
    temperature,
    energy_kin,
    thermo[1],
    thermo[2] * PRESSURE_UNIT_CONVERSION,
    thermo[3] * PRESSURE_UNIT_CONVERSION,
    thermo[4] * PRESSURE_UNIT_CONVERSION,
    thermo[7] * PRESSURE_UNIT_CONVERSION,
    thermo[6] * PRESSURE_UNIT_CONVERSION,
    thermo[5] * PRESSURE_UNIT_CONVERSION);

  fprintf(
    fid,
    "%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e\n",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);
  fflush(fid);
}

void write_thermo_row(
  FILE* fid,
  GPU_Vector<double>& gpu_thermo,
  const bool thermo_holds_kinetic_energy,
  const double temperature_target,
  const int number_of_atoms_for_temperature,
  const Box& box)
{
  double thermo[8];
  gpu_thermo.copy_to_host(thermo, 8);
  write_thermo_row(
    fid,
    thermo,
    thermo_holds_kinetic_energy,
    temperature_target,
    number_of_atoms_for_temperature,
    box);
}

void Dump_Thermo::pre_run(
  const int,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  Force&)
{
  fid_ = my_fopen("thermo.out", "a");
  fprintf(fid_, "# dump_thermo %d\n", dump_interval_);
  fprintf(fid_, "# format_version 1\n");
  fprintf(fid_, "# num_atoms %d\n", atom.number_of_atoms);
  fprintf(fid_, "# dt_output %.10e fs\n", time_step * dump_interval_ * TIME_UNIT_CONVERSION);
  if (is_pimd(integrate.get_type())) {
    fprintf(
      fid_,
      "# columns T_target KE_quantum PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n");
  } else {
    fprintf(fid_, "# columns T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n");
  }
}

void Dump_Thermo::end_of_step(
  const int,
  const int step,
  const double,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>& gpu_thermo,
  Force&)
{
  if ((step + 1) % dump_interval_ != 0)
    return;

  write_thermo_row(
    fid_,
    gpu_thermo,
    is_pimd(integrate.get_type()),
    integrate.get_target_temperature_of_step(),
    integrate.get_number_of_atoms_for_temperature(atom.number_of_atoms, group),
    box);
}

#ifdef USE_MULTIGPU
void Dump_Thermo::end_of_step(const int step, MultiGPU& multigpu, const Atom& atom, const Box& box)
{
  if ((step + 1) % dump_interval_ != 0)
    return;

  const double volume = box.get_volume();
  for (int p = 0; p < multigpu.number_of_partitions(); ++p) {
    auto& part = multigpu.partition(p);
    const Atom& local = part.atom;
    if (local.number_of_atoms == 0)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    part.thermo_calculator.compute(
      atom.number_of_atoms,
      volume,
      local.mass,
      local.potential_per_atom,
      local.velocity_per_atom,
      local.virial_per_atom,
      part.thermo,
      part.stream.get());
  }

  double thermo[8] = {};
  for (int p = 0; p < multigpu.number_of_partitions(); ++p) {
    auto& part = multigpu.partition(p);
    if (part.atom.number_of_atoms == 0)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    double local[8];
    part.stream.synchronize();
    part.thermo.copy_to_host(local, 8);
    for (int d = 0; d < 8; ++d) {
      thermo[d] += local[d];
    }
  }
  write_thermo_row(fid_, thermo, false, 0.0, atom.number_of_atoms, box);
}
#endif

void Dump_Thermo::post_run(const int, const double, Integrate&, Atom&, Box&) { fclose(fid_); }
