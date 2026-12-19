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
Dump polarizability at a given interval.

Major contributors:
  Eric Lindgren: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "dump_polarizability.cuh"
#include "measure/parse_utilities.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <vector>

Dump_Polarizability::Dump_Polarizability(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "dump_polarizability";
}

void Dump_Polarizability::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  dump_ = true;
  printf("Dump polarizability\n");

  if (num_param != 3) {
    PRINT_INPUT_ERROR("dump_polarizability should have 2 parameters.");
  }
  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("dump interval should be positive.");
  }
  file_potential_ = tokens[2];
  printf("   every %d steps.\n", dump_interval_);
  printf("   response potential: %s.\n", file_potential_.c_str());
}

void Dump_Polarizability::pre_run(
  const int, const double time_step, Integrate&, std::vector<Group>&, Atom& atom, Box& box, Force&)
{
  if (dump_) {
    std::string filename_ = "polarizability.out";
    file_ = my_fopen(filename_.c_str(), "a");
    fprintf(file_, "# dump_polarizability %d\n", dump_interval_);
    fprintf(file_, "# format_version 1\n");
    fprintf(file_, "# num_atoms %d\n", atom.number_of_atoms);
    fprintf(
      file_,
      "# cell %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e\n",
      box.cpu_h[0],
      box.cpu_h[3],
      box.cpu_h[6],
      box.cpu_h[1],
      box.cpu_h[4],
      box.cpu_h[7],
      box.cpu_h[2],
      box.cpu_h[5],
      box.cpu_h[8]);
    fprintf(file_, "# dt_output %.10e fs\n", time_step * dump_interval_ * TIME_UNIT_CONVERSION);
    fprintf(file_, "# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n");
    cpu_pol_.resize(6);

    nep_response_.initialize(file_potential_, atom, multigpu_);
    if (!nep_response_[0].is_polarizability()) {
      PRINT_INPUT_ERROR("dump_polarizability requires model nep_polarizability.");
    }
  }
}

void Dump_Polarizability::end_of_step(
  const int,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force&)
{
  // Only evaluate the response at requested output steps.
  if (!dump_)
    return;
  if (((step + 1) % dump_interval_ != 0))
    return;
  nep_response_.sum(multigpu_, atom, box, cpu_pol_);
  write_polarizability(step);
}

void Dump_Polarizability::write_polarizability(const int step)
{
  if ((step + 1) % dump_interval_ != 0)
    return;

  // Write the same polarizability values as the NEP executable:
  // xx, yy, zz, xy, yz, zx
  fprintf(
    file_,
    "%d%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e\n",
    step,
    cpu_pol_[0],
    cpu_pol_[1],
    cpu_pol_[2],
    cpu_pol_[3],
    cpu_pol_[4],
    cpu_pol_[5]);
  fflush(file_);
}

void Dump_Polarizability::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (dump_) {
    fclose(file_);
    dump_ = false;
  }
}
