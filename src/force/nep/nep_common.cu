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

#include "nep_common.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <fstream>
#include <vector>

std::unique_ptr<DFTD3> create_nep_dftd3(const RunInput& run_input)
{
  const auto* line = run_input.find_first("dftd3");
  if (!line) {
    return nullptr;
  }
  const auto& tokens = line->tokens;
  if (tokens.size() != 4 && tokens.size() != 5) {
    PRINT_INPUT_ERROR("dftd3 must have 3 parameters and an optional damping (bj or zero).");
  }
  std::string functional = tokens[1];
  const float rc_potential = get_double_from_token(tokens[2], __FILE__, __LINE__);
  const float rc_coordination_number = get_double_from_token(tokens[3], __FILE__, __LINE__);
  auto dftd3 = std::make_unique<DFTD3>();
  dftd3->initialize(
    functional,
    rc_potential,
    rc_coordination_number,
    get_first_potential_filename(run_input),
    tokens.size() == 5 ? tokens[4] : "bj");
  return dftd3;
}

void write_nep_neighbor_info(
  const NEP_Parameters::ParaMB& paramb,
  int N,
  GPU_Vector<int>& NN_radial,
  GPU_Vector<int>& NN_angular,
  bool small_box)
{
  static int num_calls[2][2] = {};
  const int step = num_calls[small_box][paramb.model_type == 3]++;
  if (step % 1000 != 0 || N <= 0) {
    return;
  }
  std::vector<int> counts(N);
  NN_radial.copy_to_host(counts.data(), N);
  const int radial = *std::max_element(counts.begin(), counts.end());
  NN_angular.copy_to_host(counts.data(), N);
  const int angular = *std::max_element(counts.begin(), counts.end());
  std::ofstream output_file("neighbor.out", std::ios_base::app);
  output_file << "Neighbor info at step " << step << ": "
              << "radial(max=" << paramb.MN_radial << ",actual=" << radial
              << "), angular(max=" << paramb.MN_angular << ",actual=" << angular << ")."
              << std::endl;
}
