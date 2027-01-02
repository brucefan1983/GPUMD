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
  Erik Fransson: Error checks of the GPU solver calls.
------------------------------------------------------------------------------*/

#include "cusolver_wrapper.cuh"
#include "error.cuh"
#include "gpu_macro.cuh"
#include "gpu_vector.cuh"
#ifdef USE_HIP
#include <hipsolver/hipsolver.h>
#else
#include <cusolverDn.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check_solver(const int status, const char* operation)
{
  if (status != 0) {
    fprintf(stderr, "GPU Solver Error:\n");
    fprintf(stderr, "    File:       %s\n", __FILE__);
    fprintf(stderr, "    Operation:  %s\n", operation);
    fprintf(stderr, "    Error code: %d\n", status);
    exit(1);
  }
}

static void check_solver_info(const GPU_Vector<int>& info, const char* operation)
{
  std::vector<int> info_cpu(info.size());
  info.copy_to_host(info_cpu.data());
  for (size_t n = 0; n < info_cpu.size(); ++n) {
    if (info_cpu[n] != 0) {
      fprintf(stderr, "GPU Solver Error:\n");
      fprintf(stderr, "    File:       %s\n", __FILE__);
      fprintf(stderr, "    Operation:  %s\n", operation);
      fprintf(stderr, "    Info:       %d\n", info_cpu[n]);
      fprintf(stderr, "    Matrix:     %zu\n", n);
      exit(1);
    }
  }
}

void eig_hermitian_QR(size_t N, double* AR, double* AI, double* W_cpu)
{
  size_t N2 = N * N;
  GPU_Vector<gpuDoubleComplex> A(N2);
  std::vector<gpuDoubleComplex> A_cpu(N2);

  for (size_t n = 0; n < N2; ++n) {
    A_cpu[n].x = AR[n];
    A_cpu[n].y = AI[n];
  }
  A.copy_from_host(A_cpu.data());

  GPU_Vector<double> W(N);

  gpusolverDnHandle_t handle = NULL;
  check_solver(gpusolverDnCreate(&handle), "gpusolverDnCreate");
  gpusolverEigMode_t jobz = GPUSOLVER_EIG_MODE_NOVECTOR;
  gpusolverFillMode_t uplo = GPUSOLVER_FILL_MODE_LOWER;

  int lwork = 0;
  check_solver(
    gpusolverDnZheevd_bufferSize(handle, jobz, uplo, N, A.data(), N, W.data(), &lwork),
    "gpusolverDnZheevd_bufferSize");
  GPU_Vector<gpuDoubleComplex> work(lwork);

  GPU_Vector<int> info(1);
  check_solver(
    gpusolverDnZheevd(
      handle, jobz, uplo, N, A.data(), N, W.data(), work.data(), lwork, info.data()),
    "gpusolverDnZheevd");
  check_solver_info(info, "gpusolverDnZheevd");
  W.copy_to_host(W_cpu);

  check_solver(gpusolverDnDestroy(handle), "gpusolverDnDestroy");
}

void eigenvectors_symmetric_Jacobi(size_t N, double* A_cpu, double* W_cpu, double* eigenvectors_cpu)
{
  size_t N2 = N * N;
  GPU_Vector<double> A(N2);
  A.copy_from_host(A_cpu);

  GPU_Vector<double> W(N);

  gpusolverDnHandle_t handle = NULL;
  check_solver(gpusolverDnCreate(&handle), "gpusolverDnCreate");
  gpusolverEigMode_t jobz = GPUSOLVER_EIG_MODE_VECTOR;
  gpusolverFillMode_t uplo = GPUSOLVER_FILL_MODE_LOWER;

  gpusolverSyevjInfo_t para = NULL;
  check_solver(gpusolverDnCreateSyevjInfo(&para), "gpusolverDnCreateSyevjInfo");

  int lwork = 0;
  check_solver(
    gpusolverDnDsyevj_bufferSize(handle, jobz, uplo, N, A.data(), N, W.data(), &lwork, para),
    "gpusolverDnDsyevj_bufferSize");
  GPU_Vector<double> work(lwork);

  GPU_Vector<int> info(1);
  check_solver(
    gpusolverDnDsyevj(
      handle, jobz, uplo, N, A.data(), N, W.data(), work.data(), lwork, info.data(), para),
    "gpusolverDnDsyevj");
  check_solver_info(info, "gpusolverDnDsyevj");
  W.copy_to_host(W_cpu);
  A.copy_to_host(eigenvectors_cpu);

  check_solver(gpusolverDnDestroy(handle), "gpusolverDnDestroy");
  check_solver(gpusolverDnDestroySyevjInfo(para), "gpusolverDnDestroySyevjInfo");
}

void eig_hermitian_Jacobi_batch(size_t N, size_t batch_size, double* AR, double* AI, double* W_cpu)
{
  size_t M = N * N * batch_size;
  GPU_Vector<gpuDoubleComplex> A(M);
  std::vector<gpuDoubleComplex> A_cpu(M);
  for (size_t n = 0; n < M; ++n) {
    A_cpu[n].x = AR[n];
    A_cpu[n].y = AI[n];
  }
  A.copy_from_host(A_cpu.data());

  GPU_Vector<double> W(N * batch_size);

  gpusolverDnHandle_t handle = NULL;
  check_solver(gpusolverDnCreate(&handle), "gpusolverDnCreate");
  gpusolverEigMode_t jobz = GPUSOLVER_EIG_MODE_NOVECTOR;
  gpusolverFillMode_t uplo = GPUSOLVER_FILL_MODE_LOWER;

  gpusolverSyevjInfo_t para = NULL;
  check_solver(gpusolverDnCreateSyevjInfo(&para), "gpusolverDnCreateSyevjInfo");

  int lwork = 0;
  check_solver(
    gpusolverDnZheevjBatched_bufferSize(
      handle, jobz, uplo, N, A.data(), N, W.data(), &lwork, para, batch_size),
    "gpusolverDnZheevjBatched_bufferSize");
  GPU_Vector<gpuDoubleComplex> work(lwork);

  GPU_Vector<int> info(batch_size);
  check_solver(
    gpusolverDnZheevjBatched(
      handle,
      jobz,
      uplo,
      N,
      A.data(),
      N,
      W.data(),
      work.data(),
      lwork,
      info.data(),
      para,
      batch_size),
    "gpusolverDnZheevjBatched");
  check_solver_info(info, "gpusolverDnZheevjBatched");
  W.copy_to_host(W_cpu);

  check_solver(gpusolverDnDestroy(handle), "gpusolverDnDestroy");
  check_solver(gpusolverDnDestroySyevjInfo(para), "gpusolverDnDestroySyevjInfo");
}
