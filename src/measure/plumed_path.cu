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
Whole-path PLUMED bias in the GPUMD scaled-temperature PIMD convention.

Major contributors:
  Pengchao Zhang: Initial implementation.
------------------------------------------------------------------------------*/

#ifdef USE_PLUMED

#include "plumed.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

static __global__ void gpu_pack_path(
  const Box box,
  const int n,
  const int p,
  const bool centroid_only,
  const double lambda,
  double* const* bead,
  double* packed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int d = blockIdx.y;
  if (i >= n) {
    return;
  }
  const int j = d * n + i;
  const double ref = bead[0][j];
  const double length = box.cpu_h[4 * d];
  const bool periodic = d == 0 ? box.pbc_x : (d == 1 ? box.pbc_y : box.pbc_z);
  double mean = 0.0;
  double min_dx = 0.0;
  double max_dx = 0.0;
  for (int b = 1; b < p; ++b) {
    double dx = bead[b][j] - ref;
    if (periodic) {
      dx -= length * nearbyint(dx / length);
    }
    min_dx = fmin(min_dx, dx);
    max_dx = fmax(max_dx, dx);
    mean += dx;
  }
  mean /= p;
  // A spread of half a cell or more admits competing periodic images.
  const bool ambiguous = periodic && max_dx - min_dx >= 0.5 * length;
  const double safe_ref = ambiguous ? NAN : ref;
  if (centroid_only) {
    packed[j] = safe_ref + mean;
  } else {
    const double base = safe_ref + (1.0 - lambda) * mean;
    packed[(d * p) * n + i] = base;
    for (int b = 1; b < p; ++b) {
      double dx = bead[b][j] - ref;
      if (periodic) {
        dx -= length * nearbyint(dx / length);
      }
      packed[(d * p + b) * n + i] = base + lambda * dx;
    }
  }
}

static __global__ void gpu_pack_triclinic_path(
  const Box box,
  const int n,
  const int p,
  const bool centroid_only,
  const double lambda,
  double* const* bead,
  double* packed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const double ref0[3] = {bead[0][i], bead[0][n + i], bead[0][2 * n + i]};
  double mean[3] = {0.0, 0.0, 0.0};
  double lo[3] = {0.0, 0.0, 0.0};
  double hi[3] = {0.0, 0.0, 0.0};
  for (int b = 1; b < p; ++b) {
    const double dr[3] = {
      bead[b][i] - ref0[0], bead[b][n + i] - ref0[1], bead[b][2 * n + i] - ref0[2]};
    double s[3] = {0.0, 0.0, 0.0};
    for (int d = 0; d < 3; ++d) {
      for (int j = 0; j < 3; ++j) {
        s[d] += box.cpu_h[9 + 3 * d + j] * dr[j];
      }
      s[d] -= nearbyint(s[d]);
      lo[d] = fmin(lo[d], s[d]);
      hi[d] = fmax(hi[d], s[d]);
    }
    for (int d = 0; d < 3; ++d) {
      double dx = 0.0;
      for (int j = 0; j < 3; ++j) {
        dx += box.cpu_h[3 * d + j] * s[j];
      }
      mean[d] += dx;
      if (!centroid_only) {
        packed[(d * p + b) * n + i] = lambda * dx;
      }
    }
  }
  const bool ambiguous =
    hi[0] - lo[0] >= 0.5 || hi[1] - lo[1] >= 0.5 || hi[2] - lo[2] >= 0.5;
  for (int d = 0; d < 3; ++d) {
    mean[d] /= p;
    const double ref = ambiguous ? NAN : ref0[d];
    if (centroid_only) {
      packed[d * n + i] = ref + mean[d];
    } else {
      const double base = ref + (1.0 - lambda) * mean[d];
      packed[(d * p) * n + i] = base;
      for (int b = 1; b < p; ++b) {
        packed[(d * p + b) * n + i] += base;
      }
    }
  }
}

static __global__ void gpu_add_path_bias_forces(
  const int n,
  const int p,
  const bool centroid_only,
  const double lambda,
  const double* gradient_force,
  double* const* bead_force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int d = blockIdx.y;
  if (i >= n) {
    return;
  }
  const int j = d * n + i;
  if (centroid_only) {
    const double f = gradient_force[j];
    for (int b = 0; b < p; ++b) {
      bead_force[b][j] += f;
    }
    return;
  }
  if (lambda == 1.0) {
    for (int b = 0; b < p; ++b) {
      bead_force[b][j] += p * gradient_force[(d * p + b) * n + i];
    }
    return;
  }
  double sum = 0.0;
  for (int b = 0; b < p; ++b) {
    sum += gradient_force[(d * p + b) * n + i];
  }
  const double common = (1.0 - lambda) * sum;
  const double scale = p * lambda;
  for (int b = 0; b < p; ++b) {
    bead_force[b][j] += scale * gradient_force[(d * p + b) * n + i] + common;
  }
}

static __global__ void gpu_add_path_bias_virial(
  const int n,
  const int p,
  const double v0,
  const double v1,
  const double v2,
  const double v3,
  const double v4,
  const double v5,
  const double v6,
  const double v7,
  const double v8,
  double* const* bead_virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (i >= n || b >= p) {
    return;
  }
  const double inv_n = 1.0 / n;
  double* g_v = bead_virial[b];
  g_v[i + n * 0] += v0 * inv_n;
  g_v[i + n * 1] += v1 * inv_n;
  g_v[i + n * 2] += v2 * inv_n;
  g_v[i + n * 3] += v3 * inv_n;
  g_v[i + n * 4] += v4 * inv_n;
  g_v[i + n * 5] += v5 * inv_n;
  g_v[i + n * 6] += v6 * inv_n;
  g_v[i + n * 7] += v7 * inv_n;
  g_v[i + n * 8] += v8 * inv_n;
}

void PLUMED::prepare_path(Integrate& integrate, Atom& atom, Box& box)
{
  if (!is_pimd(integrate.get_type()) || interval != 1) {
    PRINT_INPUT_ERROR("Path bias requires a PIMD-family ensemble and interval 1.");
  }
  if (restart != 0 && restart != 1) {
    PRINT_INPUT_ERROR("plumed restart parameter should be 0 or 1.");
  }
  if (integrate.get_fixed_group() >= 0 || integrate.get_move_group() >= 0) {
    PRINT_INPUT_ERROR("Path bias requires unconstrained PIMD without fixed or moving groups.");
  }
  if (box.pbc_x != box.pbc_y || box.pbc_y != box.pbc_z) {
    PRINT_INPUT_ERROR("Path bias requires a fully periodic or nonperiodic box.");
  }
  variable_cell = integrate.get_type() == EnsembleType::PIMD &&
                  integrate.get_num_target_pressure_components() > 0;
  if (variable_cell && !box.pbc_x) {
    PRINT_INPUT_ERROR("Path pressure control requires a fully periodic box.");
  }

  beads = integrate.get_number_of_beads();
  physical_atoms = atom.number_of_atoms;
  if (
    beads < 2 || physical_atoms <= 0 ||
    physical_atoms > std::numeric_limits<int>::max() / (3 * beads)) {
    PRINT_INPUT_ERROR("Invalid logical atom count in PLUMED path bias.");
  }
  if (
    atom.position_beads.size() != static_cast<size_t>(beads) ||
    atom.force_beads.size() != static_cast<size_t>(beads) ||
    atom.virial_beads.size() != static_cast<size_t>(beads)) {
    PRINT_INPUT_ERROR("PIMD bead arrays are not initialized for PLUMED path bias.");
  }

  n_atom = physical_atoms * (path_mode == PathMode::coordinate_mean ? 1 : beads);
  path_work.resize(3 * n_atom);

  std::vector<double*> pos_ptrs(beads);
  std::vector<double*> force_ptrs(beads);
  std::vector<double*> virial_ptrs(beads);
  for (int b = 0; b < beads; ++b) {
    pos_ptrs[b] = atom.position_beads[b].data();
    force_ptrs[b] = atom.force_beads[b].data();
    virial_ptrs[b] = atom.virial_beads[b].data();
  }
  bead_positions.resize(beads);
  bead_forces.resize(beads);
  bead_virials.resize(beads);
  bead_positions.copy_from_host(pos_ptrs.data());
  bead_forces.copy_from_host(force_ptrs.data());
  bead_virials.copy_from_host(virial_ptrs.data());

}

void PLUMED::calculate_path(int plumed_step, Box& box)
{
  const dim3 grid((physical_atoms + 127) / 128, 3);
  const bool centroid_only = path_mode == PathMode::coordinate_mean;
  if (box.is_orthogonal || !box.pbc_x) {
    gpu_pack_path<<<grid, 128>>>(
      box,
      physical_atoms,
      beads,
      centroid_only,
      contraction,
      bead_positions.data(),
      path_work.data());
  } else {
    gpu_pack_triclinic_path<<<grid.x, 128>>>(
      box,
      physical_atoms,
      beads,
      centroid_only,
      contraction,
      bead_positions.data(),
      path_work.data());
  }
  GPU_CHECK_KERNEL
  path_work.copy_to_host(cpu_q_vector.data());

  for (const double x : cpu_q_vector) {
    if (!std::isfinite(x)) {
      PRINT_INPUT_ERROR("Nonfinite or image-ambiguous PIMD bias coordinates.");
    }
  }

  std::fill(cpu_f_vector.begin(), cpu_f_vector.end(), 0.0);
  std::fill(cpu_v_vector.begin(), cpu_v_vector.end(), 0.0);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      cpu_b_vector[3 * i + j] = box.pbc_x ? box.cpu_h[3 * j + i] : 0.0;
    }
  }
  stop_flag = 0;

  plumed_cmd(plumed_main, "setStep", &plumed_step);
  plumed_cmd(plumed_main, "setMasses", cpu_m_vector.data());
  plumed_cmd(plumed_main, "setBox", cpu_b_vector.data());
  plumed_cmd(plumed_main, "setVirial", cpu_v_vector.data());
  plumed_cmd(plumed_main, "setPositionsX", cpu_q_vector.data());
  plumed_cmd(plumed_main, "setPositionsY", cpu_q_vector.data() + n_atom);
  plumed_cmd(plumed_main, "setPositionsZ", cpu_q_vector.data() + 2 * n_atom);
  plumed_cmd(plumed_main, "setForcesX", cpu_f_vector.data());
  plumed_cmd(plumed_main, "setForcesY", cpu_f_vector.data() + n_atom);
  plumed_cmd(plumed_main, "setForcesZ", cpu_f_vector.data() + 2 * n_atom);
  plumed_cmd(plumed_main, "setStopFlag", &stop_flag);
  plumed_cmd(plumed_main, "prepareCalc", nullptr);
  int needs_energy = 0;
  plumed_cmd(plumed_main, "isEnergyNeeded", &needs_energy);
  if (needs_energy) {
    PRINT_INPUT_ERROR("Path bias does not support energy-dependent PLUMED actions.");
  }
  plumed_cmd(plumed_main, "performCalc", nullptr);
  plumed_cmd(plumed_main, "getBias", &bias_energy);
  if (stop_flag) {
    PRINT_INPUT_ERROR("PLUMED requested that the path simulation stop.");
  }
  if (!std::isfinite(bias_energy)) {
    PRINT_INPUT_ERROR("Nonfinite whole-path bias energy.");
  }

  bool nonzero_force = false;
  for (const double f : cpu_f_vector) {
    if (!std::isfinite(f)) {
      PRINT_INPUT_ERROR("Nonfinite PLUMED force in path bias.");
    }
    if (f != 0.0) {
      nonzero_force = true;
    }
  }
  for (const double v : cpu_v_vector) {
    if (!std::isfinite(v)) {
      PRINT_INPUT_ERROR("Nonfinite path bias virial.");
    }
  }

  if (nonzero_force) {
    path_work.copy_from_host(cpu_f_vector.data());
    gpu_add_path_bias_forces<<<grid, 128>>>(
      physical_atoms,
      beads,
      centroid_only,
      contraction,
      path_work.data(),
      bead_forces.data());
    GPU_CHECK_KERNEL
  }

  // PLUMED reports the affine virial W in opposite sign convention to GPUMD.
  // Ensemble_PIMD adds -(1/P) sum_b (r_b - c) x F_b to atom.virial_per_atom,
  // which removes the internal displacement work -sum_{i,b} u_{ib} x f_{ib}
  // from W for any contraction lambda. Symmetrize off-diagonal components so
  // both xy/yx (and xz/zx, yz/zy) match the exact symmetric shear virial
  // -sym(W + sum_{i,b} u_{ib} x f_{ib}) used by GPUMD pressure/barostats.
  double asym_xy = 0.0;
  double asym_xz = 0.0;
  double asym_yz = 0.0;
  if (!centroid_only && contraction != 0.0 && nonzero_force) {
    const double inv_p = 1.0 / beads;
    for (int i = 0; i < physical_atoms; ++i) {
      double c[3] = {0.0, 0.0, 0.0};
      for (int d = 0; d < 3; ++d) {
        const int base = d * n_atom + i;
        const double ref = cpu_q_vector[base];
        double sum_dq = 0.0;
        for (int b = 1; b < beads; ++b) {
          sum_dq += cpu_q_vector[base + b * physical_atoms] - ref;
        }
        c[d] = ref + sum_dq * inv_p;
      }
      for (int b = 0; b < beads; ++b) {
        const int idx_x = b * physical_atoms + i;
        const int idx_y = n_atom + idx_x;
        const int idx_z = 2 * n_atom + idx_x;
        const double ux = cpu_q_vector[idx_x] - c[0];
        const double uy = cpu_q_vector[idx_y] - c[1];
        const double uz = cpu_q_vector[idx_z] - c[2];
        const double fx = cpu_f_vector[idx_x];
        const double fy = cpu_f_vector[idx_y];
        const double fz = cpu_f_vector[idx_z];
        asym_xy += 0.5 * (ux * fy - uy * fx);
        asym_xz += 0.5 * (ux * fz - uz * fx);
        asym_yz += 0.5 * (uy * fz - uz * fy);
      }
    }
  }

  const double w_xy = -0.5 * (cpu_v_vector[1] + cpu_v_vector[3]);
  const double w_xz = -0.5 * (cpu_v_vector[2] + cpu_v_vector[6]);
  const double w_yz = -0.5 * (cpu_v_vector[5] + cpu_v_vector[7]);
  const double virial[9] = {
    -cpu_v_vector[0],
    -cpu_v_vector[4],
    -cpu_v_vector[8],
    w_xy + asym_xy,
    w_xz + asym_xz,
    w_yz + asym_yz,
    w_xy - asym_xy,
    w_xz - asym_xz,
    w_yz - asym_yz};

  bool nonzero_virial = false;
  for (const double v : virial) {
    if (!std::isfinite(v)) {
      PRINT_INPUT_ERROR("Nonfinite symmetrized path bias virial.");
    }
    if (v != 0.0) {
      nonzero_virial = true;
    }
  }
  if (nonzero_virial) {
    const dim3 virial_grid((physical_atoms + 127) / 128, beads);
    gpu_add_path_bias_virial<<<virial_grid, 128>>>(
      physical_atoms,
      beads,
      virial[0],
      virial[1],
      virial[2],
      virial[3],
      virial[4],
      virial[5],
      virial[6],
      virial[7],
      virial[8],
      bead_virials.data());
    GPU_CHECK_KERNEL
  }
}

#endif
