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
On-line dislocation identification and Burgers-family statistics.
Major contributors:
  Alexander Stukowski: Original dislocation extraction algorithm in OVITO.
  OpenAI Codex: GPUMD action, device-coordinate dispatch, and output.
  Rui Zhao: Integration requirements and validation on NVIDIA V100.
--------------------------------------------------------------------------------------------------*/
#ifndef USE_HIP
#include "dxa.cuh"
#include "dxa/analysis.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstring>

namespace
{
const char* const lattice_names[] = {"", "fcc", "hcp", "bcc", "cubic_diamond", "hexagonal_diamond"};

FILE* open_output()
{
  static const char header[] =
    "step\tvolume_A3\ttotal_length_A\ttotal_segments\tdensity_m-2\tfamily_id\tfamily"
    "\tfamily_length_A\tfamily_segments\tlattice\ttrial\tstretch\tonly_perfect\tsmoothing"
    "\tspacing\tpbc_x\tpbc_y\tpbc_z\tbackend";
  FILE* out = my_fopen("dxa.out", "a+");
  if (fseek(out, 0, SEEK_SET) != 0)
    PRINT_INPUT_ERROR("Cannot seek dxa.out.");
  char line[sizeof(header) + 2];
  if (fgets(line, sizeof(line), out)) {
    if (!std::strchr(line, '\n'))
      PRINT_INPUT_ERROR("Incompatible or incomplete dxa.out header.");
    line[std::strcspn(line, "\r\n")] = '\0';
    if (std::strcmp(line, header) != 0)
      PRINT_INPUT_ERROR("Incompatible dxa.out header.");
  } else if (ferror(out)) {
    PRINT_INPUT_ERROR("Cannot read dxa.out.");
  } else if (fprintf(out, "%s\n", header) < 0) {
    PRINT_INPUT_ERROR("Cannot write dxa.out header.");
  }
  if (fseek(out, 0, SEEK_END) != 0)
    PRINT_INPUT_ERROR("Cannot append dxa.out.");
  return out;
}
} // namespace

Dxa::Dxa(const std::vector<std::string>& tokens)
{
  action_name = "compute_dxa";
  if (tokens.size() != 3 && tokens.size() != 8)
    PRINT_INPUT_ERROR(
      "compute_dxa requires interval lattice [trial stretch only_perfect smoothing spacing].");
  if (!is_valid_int(tokens[1], &interval_) || interval_ < 1)
    PRINT_INPUT_ERROR("compute_dxa interval must be a positive integer.");
  options_.lattice = 0;
  for (int i = 1; i <= 5; ++i) {
    if (tokens[2] == lattice_names[i])
      options_.lattice = i;
  }
  if (!options_.lattice)
    PRINT_INPUT_ERROR(
      "compute_dxa lattice must be fcc, hcp, bcc, cubic_diamond or hexagonal_diamond.");
  if (tokens.size() == 8) {
    if (!is_valid_int(tokens[3], &options_.trial) || options_.trial < 3)
      PRINT_INPUT_ERROR("compute_dxa trial must be an integer of at least 3.");
    if (!is_valid_int(tokens[4], &options_.stretch) || options_.stretch < 0)
      PRINT_INPUT_ERROR("compute_dxa stretch must be a nonnegative integer.");
    if (
      !is_valid_int(tokens[5], &options_.only_perfect) ||
      (options_.only_perfect != 0 && options_.only_perfect != 1))
      PRINT_INPUT_ERROR("compute_dxa only_perfect must be 0 or 1.");
    if (!is_valid_int(tokens[6], &options_.smoothing) || options_.smoothing < 0)
      PRINT_INPUT_ERROR("compute_dxa smoothing must be a nonnegative integer.");
    if (
      !is_valid_real(tokens[7], &options_.spacing) || !std::isfinite(options_.spacing) ||
      options_.spacing < 0)
      PRINT_INPUT_ERROR("compute_dxa spacing must be finite and nonnegative.");
  }
  printf(
    "Compute DXA every %d steps using reference lattice %s.\n",
    interval_,
    lattice_names[options_.lattice]);
}

Dxa::~Dxa()
{
  if (output_ && fclose(output_) != 0)
    PRINT_INPUT_ERROR("Cannot close dxa.out.");
}

void Dxa::end_of_step(
  int,
  int step,
  int,
  int,
  double,
  double,
  Integrate&,
  Box& box,
  std::vector<Group>&,
  GPU_Vector<double>&,
  Atom& atom,
  Force&)
{
  if ((step + 1) % interval_ != 0)
    return;
  const double volume = box.get_volume();
  if (!(volume > 0) || !std::isfinite(volume) || atom.number_of_atoms < 1)
    PRINT_INPUT_ERROR("compute_dxa requires atoms and a finite, nonsingular cell.");
  const int n = atom.number_of_atoms;
  positions_.resize(static_cast<size_t>(n) * 3);
  atom.position_per_atom.copy_to_host(positions_.data(), positions_.size());
  const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  compact_dxa::Totals result;
  {
    const auto front = compact_dxa::build_front(
      positions_.data(), n, box.cpu_h, pbc, options_.lattice, options_.only_perfect != 0);
    result = compact_dxa::analyze_back(
      front,
      options_.lattice,
      options_.trial,
      options_.stretch,
      options_.smoothing,
      options_.spacing);
  }
  if (!output_)
    output_ = open_output();
  for (const auto& family : result.families) {
    fprintf(
      output_,
      "%d\t%.17g\t%.17g\t%d\t%.17g\t%d\t%s\t%.17g\t%d\t%s"
      "\t%d\t%d\t%d\t%d\t%.17g\t%d\t%d\t%d\tcuda_dxa\n",
      step + 1,
      volume,
      result.length,
      result.segments,
      result.length / volume * 1e20,
      family.id,
      family.name,
      family.length,
      family.segments,
      lattice_names[options_.lattice],
      options_.trial,
      options_.stretch,
      options_.only_perfect,
      options_.smoothing,
      options_.spacing,
      box.pbc_x,
      box.pbc_y,
      box.pbc_z);
  }
  if (ferror(output_) || fflush(output_) != 0)
    PRINT_INPUT_ERROR("Cannot write dxa.out.");
}
#endif
