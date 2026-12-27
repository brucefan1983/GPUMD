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

#pragma once
#include <vector>

struct Eco_PIMD_Result {
  std::vector<double> mode_factors;

  std::vector<double> independent_frequencies;

  double rmse_trotter = 0.0;
  double rmse_eco = 0.0;
  int number_of_iterations = 0;
};

Eco_PIMD_Result find_eco_pimd_frequencies(
  int number_of_beads,
  double x_max,
  const std::vector<double>& initial_frequencies = std::vector<double>());
