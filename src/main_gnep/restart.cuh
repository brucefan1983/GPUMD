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
#include <array>
#include <random>
#include <string>
#include <vector>

class Parameters;
struct Structure;

// Host snapshot owned by the output thread until the next training report.
struct GNEPRestart {
  std::vector<float> parameters, m, v;
  float beta1, beta2, eps, norm_average;
  int step = 0;
  std::vector<int> batch_indices;
  std::mt19937 shuffle_rng;

  void initialize(
    Parameters& para,
    const std::vector<Structure>& train,
    const std::vector<Structure>& test,
    int num_batches);
  void format_parameters(const float* values, int count);
  const char* parameter_line(int index) const { return parameter_lines_[index].data(); }
  bool write(const std::vector<float>& scaler, int epoch, float lr) const;

private:
  std::vector<std::array<char, 24>> parameter_lines_;
  std::string model_, plan_, data_;
};
