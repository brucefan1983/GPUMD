#pragma once
#include "utilities/gpu_macro.cuh"

static __device__ __forceinline__ double
verlet_velocity(double v, double force, double mass_inv, double time_step_half)
{
  return v + force * mass_inv * time_step_half;
}

static __global__ void gpu_velocity_verlet(
  const bool is_step1,
  const int number_of_particles,
  const double time_step,
  const double* g_mass,
  double* g_x,
  double* g_y,
  double* g_z,
  double* g_vx,
  double* g_vy,
  double* g_vz,
  const double* g_fx,
  const double* g_fy,
  const double* g_fz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    const double time_step_half = time_step * 0.5;
    const double mass_inv = 1.0 / g_mass[i];
    const double vx = verlet_velocity(g_vx[i], g_fx[i], mass_inv, time_step_half);
    const double vy = verlet_velocity(g_vy[i], g_fy[i], mass_inv, time_step_half);
    const double vz = verlet_velocity(g_vz[i], g_fz[i], mass_inv, time_step_half);
    g_vx[i] = vx;
    g_vy[i] = vy;
    g_vz[i] = vz;
    if (is_step1) {
      g_x[i] += vx * time_step;
      g_y[i] += vy * time_step;
      g_z[i] += vz * time_step;
    }
  }
}
