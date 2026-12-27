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

#include "run.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/main_common.cuh"
#include "utilities/run_input.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>

void print_welcome_information();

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
  run_gpumd(run_input);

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
