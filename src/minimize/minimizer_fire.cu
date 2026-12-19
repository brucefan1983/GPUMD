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
The FIRE (fast inertial relaxation engine) minimizer
Reference: PhysRevLett 97, 170201 (2006)
           Computational Materials Science 175 (2020) 109584

Major contributors:
  Shuning Pan: Initial implementation.
------------------------------------------------------------------------------*/

#include "minimizer_fire.cuh"
#include "model/atom.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/gpu_macro.cuh"

namespace
{
__global__ void gpu_multiply(const int size, double a, double* b, double* c)
{
  int n = blockDim.x * blockIdx.x + threadIdx.x;
  if (n < size)
    c[n] = b[n] * a;
}

__global__ void gpu_vector_sum(const int size, double* a, double* b, double* c)
{
  int n = blockDim.x * blockIdx.x + threadIdx.x;
  if (n < size)
    c[n] = a[n] + b[n];
}

__global__ void gpu_pairwise_product(const int size, double* a, double* b, double* c)
{
  int n = blockDim.x * blockIdx.x + threadIdx.x;
  if (n < size)
    c[n] = a[n] * b[n];
}

void pairwise_product(GPU_Vector<double>& a, GPU_Vector<double>& b, GPU_Vector<double>& c)
{
  int size = a.size();
  gpu_pairwise_product<<<(size - 1) / 128 + 1, 128>>>(size, a.data(), b.data(), c.data());
}

__global__ void gpu_sum(const int size, double* a, double* result)
{
  int number_of_batches = (size - 1) / 1024 + 1;
  int tid = threadIdx.x;
  int n, batch;
  __shared__ double data[1024];
  data[tid] = 0.0;
  for (batch = 0; batch < number_of_batches; ++batch) {
    n = tid + batch * 1024;
    if (n < size)
      data[tid] += a[n];
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      data[tid] += data[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0)
    *result = data[0];
}

double sum(GPU_Vector<double>& a, GPU_Vector<double>& result)
{
  double ret;
  gpu_sum<<<1, 1024>>>(a.size(), a.data(), result.data());
  result.copy_to_host(&ret);
  return ret;
}

double dot(
  GPU_Vector<double>& a,
  GPU_Vector<double>& b,
  GPU_Vector<double>& temp,
  GPU_Vector<double>& result)
{
  pairwise_product(a, b, temp);
  return sum(temp, result);
}

void scalar_multiply(const double& a, GPU_Vector<double>& b, GPU_Vector<double>& c)
{
  int size = b.size();
  gpu_multiply<<<(size - 1) / 128 + 1, 128>>>(size, a, b.data(), c.data());
}

void vector_sum(GPU_Vector<double>& a, GPU_Vector<double>& b, GPU_Vector<double>& c)
{
  int size = a.size();
  gpu_vector_sum<<<(size - 1) / 128 + 1, 128>>>(size, a.data(), b.data(), c.data());
}
} // namespace

void Minimizer_FIRE::compute(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group)
{
  double next_dt;
  const int size = number_of_atoms_ * 3;
  int base = (number_of_steps_ >= 10) ? (number_of_steps_ / 10) : 1;
  auto* multigpu = force.multigpu();
  const int workspace_size = multigpu ? 0 : size;
  if (multigpu)
    cpu_velocity_.assign(size, 0.0);
  GPU_Vector<double> v(workspace_size, 0);
  GPU_Vector<double> temp1(workspace_size);
  GPU_Vector<double> temp2(workspace_size);
  GPU_Vector<double> dot_result(1);

  printf("\nEnergy minimization started.\n");

  for (int step = 0; step < number_of_steps_; ++step) {
    evaluate(force, box, atom, position_per_atom, group);
    const double force_max = sqrt(cpu_force_square_max_[0]);

    if (step == 0 || (step + 1) % base == 0 || force_max < force_tolerance_) {
      printf(
        "    step %d: total_potential = %.10f eV, f_max = %.10f eV/A.\n",
        step == 0 ? 0 : (step + 1),
        cpu_total_potential_[0],
        force_max);
      if (force_max < force_tolerance_)
        break;
    }

    P_ = multigpu ? power() : dot(v, atom.force_per_atom, temp1, dot_result);

    if (P_ > 0) {
      if (N_neg_ > N_min_) {
        next_dt = dt_ * f_inc_;
        if (next_dt < dt_max_)
          dt_ = next_dt;
        alpha_ *= f_alpha_;
      }
      N_neg_++;
    } else {
      next_dt = dt_ * f_dec_;
      if (next_dt > dt_min_)
        dt_ = next_dt;
      alpha_ = alpha_start_;
      if (multigpu) {
        for (int i = 0; i < size; ++i) {
          cpu_position_[i] += -0.5 * dt_ * cpu_velocity_[i];
          cpu_velocity_[i] = 0.0;
        }
      } else {
        scalar_multiply(-0.5 * dt_, v, temp1);
        vector_sum(position_per_atom, temp1, position_per_atom);
        v.fill(0);
      }
      N_neg_ = 0;
    }

    if (multigpu) {
      update_velocity(dt_, m_, alpha_, 0.0);
      for (int i = 0; i < size; ++i)
        cpu_position_[i] += dt_ * cpu_velocity_[i];
      multigpu->scatter(&Atom::position_per_atom, cpu_position_);
      continue;
    }

    // md step
    // implicit Euler integration
    double F_modulus = sqrt(dot(atom.force_per_atom, atom.force_per_atom, temp1, dot_result));
    double v_modulus = sqrt(dot(v, v, temp1, dot_result));
    // dv = F/m*dt
    scalar_multiply(dt_ / m_, atom.force_per_atom, temp2);
    vector_sum(v, temp2, v);
    scalar_multiply(1 - alpha_, v, temp1);
    scalar_multiply(alpha_ * v_modulus / F_modulus, atom.force_per_atom, temp2);
    vector_sum(temp1, temp2, v);
    // dx = v*dt
    scalar_multiply(dt_, v, temp1);
    vector_sum(position_per_atom, temp1, position_per_atom);
  }

  printf("Energy minimization finished.\n");
}
