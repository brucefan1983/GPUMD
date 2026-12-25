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
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "error.cuh"
#include "run_input.cuh"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <utility>

bool RunInputLine::first_subrun_only() const
{
  if (tokens.empty())
    return false;
  const auto& key = tokens[0];
  return key == "replicate" || key == "velocity" || key == "velocity_ramp" || key == "change_box" ||
         key == "minimize" || key == "compute_phonon" || key == "compute_hessian" ||
         key == "compute_cohesive" || key == "compute_elastic";
}

RunInput::RunInput(const std::string& filename)
{
  std::ifstream input(filename);
  if (!input.is_open()) {
    std::cout << "Failed to open " << filename << "." << std::endl;
    exit(1);
  }

  std::string raw_line;
  int line_number = 0;
  while (std::getline(input, raw_line)) {
    append_line(raw_line, ++line_number);
  }
}

RunInput::RunInput(const std::vector<std::string>& raw_lines)
{
  for (int n = 0; n < static_cast<int>(raw_lines.size()); ++n) {
    append_line(raw_lines[n], n + 1);
  }
}

void RunInput::append_line(const std::string& raw_line, int line_number)
{
  RunInputLine line;
  line.raw_line = raw_line;
  line.tokens = get_tokens_without_comments(raw_line);
  line.line_number = line_number;
  lines_.emplace_back(std::move(line));
}

const std::vector<RunInputLine>& RunInput::lines() const { return lines_; }

const RunInputLine* RunInput::find_first(const std::string& keyword) const
{
  for (const auto& line : lines_) {
    if (!line.tokens.empty() && line.tokens[0] == keyword) {
      return &line;
    }
  }
  return nullptr;
}

bool RunInput::contains(const std::string& keyword) const { return find_first(keyword) != nullptr; }

std::string get_last_potential_filename(const RunInput& run_input)
{
  std::string filename_potential;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "potential") {
      filename_potential = line.tokens[1];
    }
  }
  if (filename_potential.empty()) {
    PRINT_INPUT_ERROR("There is no 'potential' keyword in run.in.");
  }
  return filename_potential;
}
