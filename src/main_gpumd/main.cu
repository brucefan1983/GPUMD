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

#include "deposition.cuh"
#include "integrate/replica/replica.cuh"
#include "mc/gcmc_driver.cuh"
#include "run.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/main_common.cuh"
#include "utilities/run_input.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

void print_welcome_information();

static void check_initialization_order(const RunInput& run_input)
{
  bool has_velocity = false;
  bool velocity_closed = false;
  bool potential_closed = false;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.empty())
      continue;
    const auto& key = line.tokens[0];
    if (key == "run" || key == "minimize") {
      velocity_closed = true;
      potential_closed = true;
    } else if (
      key == "change_box" || key == "velocity_ramp" || key == "correct_velocity" ||
      key == "add_random_force" || key == "ensemble") {
      velocity_closed = true;
    } else if (key == "velocity") {
      if (has_velocity)
        PRINT_INPUT_ERROR("velocity can only appear once.");
      if (velocity_closed)
        PRINT_INPUT_ERROR(("run.in line " + std::to_string(line.line_number) +
                           ": velocity must appear before velocity_ramp, correct_velocity, "
                           "change_box, add_random_force, minimize, ensemble or run.")
                            .c_str());
      has_velocity = true;
    } else if (key == "potential" && potential_closed) {
      PRINT_INPUT_ERROR(("run.in line " + std::to_string(line.line_number) +
                         ": all potential commands must appear before the first minimize or run.")
                          .c_str());
    }
  }
}

int main()
{
  print_welcome_information();
  print_compile_information();
  print_gpu_information(false);

  print_line_1();
  printf("Started running GPUMD.\n");
  print_line_2();

  CHECK(gpuDeviceSynchronize());
  const auto time_begin = std::chrono::high_resolution_clock::now();

  RunInput run_input("run.in");
  const bool multi_replica = has_multi_replica(run_input);
  if (!multi_replica) {
    check_initialization_order(run_input);
  }
  if (multi_replica) {
    run_replica(run_input);
  } else if (has_gcmc(run_input)) {
    if (MultiGPU::requested_partitions() > 1)
      printf("Using GPU 0 only: mc gcmc.\n");
    run_gcmc(run_input);
  } else if (!run_input.contains("deposit")) {
    Run run(run_input, MultiGPU::requested_partitions());
  } else {
    if (run_input.contains("add_indenter")) {
      PRINT_INPUT_ERROR("add_indenter is not supported with deposit.");
    }
    if (MultiGPU::requested_partitions() > 1)
      printf("Using GPU 0 only: deposit.\n");
    Deposition deposition;
    deposition.initialize(run_input);
    for (int i = 0; i < deposition.num_subruns; ++i) {
      RunInput subrun_input = deposition.prepare_subrun(run_input, i);
      Run run(subrun_input);
    }
  }

  CHECK(gpuDeviceSynchronize());
  check_gpu_errors();
  const auto time_finish = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> time_used = time_finish - time_begin;

  print_line_1();
  printf("Time used = %f s.\n", time_used.count());
  print_line_2();

  print_line_1();
  printf("Finished running GPUMD.\n");
  print_line_2();

  return EXIT_SUCCESS;
}

void print_welcome_information()
{
  printf("\n");
  printf("***************************************************************\n");
  printf("*                 Welcome to use GPUMD                        *\n");
  printf("*     (Graphics Processing Units Molecular Dynamics)          *\n");
  printf("*                   version 5.9.1                             *\n");
  printf("*              This is the gpumd executable                   *\n");
  printf("***************************************************************\n");
  printf("\n");
}
