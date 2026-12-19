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
NEP-spin model loading and evaluation of energies, atomic forces,
magnetic forces, and virials.

References:
Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).

Major contributors:
  Chengbing Chen: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/partition/partition.cuh"
#include "nep_spin.cuh"
#include "nep_spin_small_box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
#include "utilities/nep_spin/spin_kernels.cuh"
#include "utilities/nep_spin/spin_md_layouts.cuh"
#include "utilities/nep_spin/spin_warp.cuh"
#include "utilities/nep_utilities.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace
{

// Map row-major tensors to the GPUMD per-atom virial planes.
__device__ __forceinline__ int virial_internal_component(const int row_major)
{
  return row_major == 0   ? 0
         : row_major == 1 ? 3
         : row_major == 2 ? 4
         : row_major == 3 ? 6
         : row_major == 4 ? 1
         : row_major == 5 ? 5
         : row_major == 6 ? 7
         : row_major == 7 ? 8
                          : 2;
}

constexpr const char* kElementSymbols[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

__global__ void find_local_neighbors_spin(
  const int N,
  const int centers,
  size_t candidate_stride,
  const Box box,
  const float cutoff_radial_square,
  const float cutoff_angular_square,
  const float cutoff_spin_square,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int* __restrict__ NN_global,
  const int* __restrict__ NL_global,
  int* NN_radial,
  int* NL_radial,
  int* NN_angular,
  int* NL_angular,
  int* NN_spin,
  int* NL_spin,
  const int radial_capacity,
  const int angular_capacity,
  NEP_Neighbor_Error* error,
  bool trap_on_error)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= centers) {
    return;
  }

  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
    error->record(NEP_Neighbor_Error::Position, n1, 0, 0, trap_on_error);
    return;
  }
  int count_radial = 0;
  int count_angular = 0;
  int count_spin = 0;

  for (int slot = 0; slot < NN_global[n1]; ++slot) {
    const int n2 = NL_global[candidate_stride * slot + n1];
    double x12 = x[n2] - x1;
    double y12 = y[n2] - y1;
    double z12 = z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    const float distance_square = x12 * x12 + y12 * y12 + z12 * z12;

    if (distance_square < cutoff_radial_square) {
      const int slot = count_radial++;
      if (slot < radial_capacity) {
        NL_radial[static_cast<std::size_t>(N) * slot + n1] = n2;
      }
    }
    if (distance_square < cutoff_angular_square) {
      const int slot = count_angular++;
      if (slot < angular_capacity) {
        NL_angular[static_cast<std::size_t>(N) * slot + n1] = n2;
      }
    }
    if (distance_square < cutoff_spin_square) {
      const int slot = count_spin++;
      if (slot < radial_capacity) {
        NL_spin[static_cast<std::size_t>(N) * slot + n1] = n2;
      }
    }
  }

  error->check_counts(
    n1, count_radial, count_angular, radial_capacity, angular_capacity, trap_on_error);
  NN_radial[n1] = count_radial;
  NN_angular[n1] = count_angular;
  NN_spin[n1] = count_spin;
}

__device__ __forceinline__ void apply_mic_spin_small_box(
  const Box& box, const NEP_Spin::ExpandedBox& ebox, double& x12, double& y12, double& z12)
{
  double sx12 =
    (box.cpu_h[9] * x12 + box.cpu_h[10] * y12 + box.cpu_h[11] * z12) / ebox.num_cells[0];
  double sy12 =
    (box.cpu_h[12] * x12 + box.cpu_h[13] * y12 + box.cpu_h[14] * z12) / ebox.num_cells[1];
  double sz12 =
    (box.cpu_h[15] * x12 + box.cpu_h[16] * y12 + box.cpu_h[17] * z12) / ebox.num_cells[2];
  if (box.pbc_x == 1)
    sx12 -= nearbyint(sx12);
  if (box.pbc_y == 1)
    sy12 -= nearbyint(sy12);
  if (box.pbc_z == 1)
    sz12 -= nearbyint(sz12);
  x12 = box.cpu_h[0] * ebox.num_cells[0] * sx12 + box.cpu_h[1] * ebox.num_cells[1] * sy12 +
        box.cpu_h[2] * ebox.num_cells[2] * sz12;
  y12 = box.cpu_h[3] * ebox.num_cells[0] * sx12 + box.cpu_h[4] * ebox.num_cells[1] * sy12 +
        box.cpu_h[5] * ebox.num_cells[2] * sz12;
  z12 = box.cpu_h[6] * ebox.num_cells[0] * sx12 + box.cpu_h[7] * ebox.num_cells[1] * sy12 +
        box.cpu_h[8] * ebox.num_cells[2] * sz12;
}

__global__ void find_neighbor_list_spin_small_box(
  const NEP_Spin::ParaMB paramb,
  const float spin_cutoff,
  const int N,
  const Box box,
  const NEP_Spin::ExpandedBox ebox,
  const int capacity,
  const int* type,
  const double* x,
  const double* y,
  const double* z,
  int* NN_radial,
  int* NL_radial,
  int* NN_angular,
  int* NL_angular,
  int* NN_spin,
  int* NL_spin,
  double* r12_radial,
  double* r12_angular,
  double* r12_spin,
  NEP_Neighbor_Error* error)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }
  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
    error->record(NEP_Neighbor_Error::Position, n1, 0, 0);
    return;
  }
  const int t1 = type[n1];
  const int plane_size = N * capacity;
  int count_radial = 0;
  int count_angular = 0;
  int count_spin = 0;
  for (int n2 = 0; n2 < N; ++n2) {
    for (int ia = 0; ia < ebox.num_cells[0]; ++ia) {
      for (int ib = 0; ib < ebox.num_cells[1]; ++ib) {
        for (int ic = 0; ic < ebox.num_cells[2]; ++ic) {
          if (n1 == n2 && ia == 0 && ib == 0 && ic == 0) {
            continue;
          }
          double x12 = x[n2] + box.cpu_h[0] * ia + box.cpu_h[1] * ib + box.cpu_h[2] * ic - x1;
          double y12 = y[n2] + box.cpu_h[3] * ia + box.cpu_h[4] * ib + box.cpu_h[5] * ic - y1;
          double z12 = z[n2] + box.cpu_h[6] * ia + box.cpu_h[7] * ib + box.cpu_h[8] * ic - z1;
          apply_mic_spin_small_box(box, ebox, x12, y12, z12);
          const double d2 = x12 * x12 + y12 * y12 + z12 * z12;
          const int t2 = type[n2];
          const float rc_radial = 0.5f * (paramb.rc_radial[t1] + paramb.rc_radial[t2]);
          const float rc_angular = 0.5f * (paramb.rc_angular[t1] + paramb.rc_angular[t2]);
          if (d2 < rc_radial * rc_radial) {
            const int slot = count_radial++;
            if (slot < capacity) {
              const int index = n1 + N * slot;
              NL_radial[index] = n2;
              r12_radial[index] = x12;
              r12_radial[plane_size + index] = y12;
              r12_radial[2 * plane_size + index] = z12;
            }
          }
          if (d2 < rc_angular * rc_angular) {
            const int slot = count_angular++;
            if (slot < capacity && slot < paramb.MN_angular) {
              const int index = n1 + N * slot;
              NL_angular[index] = n2;
              r12_angular[index] = x12;
              r12_angular[plane_size + index] = y12;
              r12_angular[2 * plane_size + index] = z12;
            }
          }
          if (d2 < spin_cutoff * spin_cutoff) {
            const int slot = count_spin++;
            if (slot < capacity) {
              const int index = n1 + N * slot;
              NL_spin[index] = n2;
              r12_spin[index] = x12;
              r12_spin[plane_size + index] = y12;
              r12_spin[2 * plane_size + index] = z12;
            }
          }
        }
      }
    }
  }
  NN_radial[n1] = count_radial;
  NN_angular[n1] = count_angular;
  NN_spin[n1] = count_spin;
  error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
}

template <bool DefaultAngular = false>
__global__ void find_structural_descriptor(
  const NEP_Spin::ParaMB paramb,
  const NEP_Spin::ANN ann,
  const int N,
  const int centers,
  const Box box,
  const int* NN_radial,
  const int* NL_radial,
  const int* NN_angular,
  const int* NL_angular,
  const double* r12_radial,
  const double* r12_angular,
  const int r12_plane_size,
  const int* type,
  const double* x,
  const double* y,
  const double* z,
  float* descriptor,
  float* sum_fxyz)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= centers) {
    return;
  }
  const int t1 = type[n1];
  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  // Each worker owns one radial or angular channel; at most 14 angular invariants.
  float q[MAX_NUM_N] = {0.0f};

  if (blockIdx.y <= paramb.n_max_radial) {
    const int n = blockIdx.y;
    float q_radial = 0.0f;
    for (int i1 = 0; i1 < NN_radial[n1]; ++i1) {
      const int n2 = NL_radial[static_cast<size_t>(N) * i1 + n1];
      const int slot = N * i1 + n1;
      double x12 = r12_radial ? r12_radial[slot] : x[n2] - x1;
      double y12 = r12_radial ? r12_radial[r12_plane_size + slot] : y[n2] - y1;
      double z12 = r12_radial ? r12_radial[2 * r12_plane_size + slot] : z[n2] - z1;
      if (!r12_radial) {
        apply_mic(box, x12, y12, z12);
      }
      const float d12 = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
      const int t2 = type[n2];
      const float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      const float rcinv = 1.0f / rc;
      float fc12;
      find_fc(rc, rcinv, d12, fc12);
      float fn12[MAX_NUM_N];
      find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      const int basis_count = (paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1);
      float gn12 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_radial; ++k) {
        const int basis = n * (paramb.basis_size_radial + 1) + k;
        gn12 += fn12[k] * ann.c_type_pair[(t1 * paramb.num_types + t2) * basis_count + basis];
      }
      q_radial += gn12;
    }
    descriptor[static_cast<size_t>(N) * n + n1] = q_radial;
    return;
  }

  const int n = blockIdx.y - paramb.n_max_radial - 1;
  {
    const int lmax = DefaultAngular ? 4 : paramb.L_max;
    const int basis = DefaultAngular ? 8 : paramb.basis_size_angular;
    float s[DefaultAngular ? 24 : NUM_OF_ABC] = {0.0f};
    const int abc_count = (lmax + 1) * (lmax + 1) - 1;
    for (int i1 = 0; i1 < NN_angular[n1]; ++i1) {
      const int n2 = NL_angular[n1 + N * i1];
      const int slot = N * i1 + n1;
      double x12 = r12_angular ? r12_angular[slot] : x[n2] - x1;
      double y12 = r12_angular ? r12_angular[r12_plane_size + slot] : y[n2] - y1;
      double z12 = r12_angular ? r12_angular[2 * r12_plane_size + slot] : z[n2] - z1;
      if (!r12_angular) {
        apply_mic(box, x12, y12, z12);
      }
      const float d12 = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
      const int t2 = type[n2];
      const float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
      const float rcinv = 1.0f / rc;
      float fc12;
      find_fc(rc, rcinv, d12, fc12);
      float fn12[DefaultAngular ? 9 : MAX_NUM_N];
      find_fn(basis, rcinv, d12, fc12, fn12);
      float gn12 = 0.0f;
      for (int k = 0; k <= basis; ++k) {
        int c_index = paramb.num_c_radial;
        c_index += (t1 * paramb.num_types + t2) * ((paramb.n_max_angular + 1) * (basis + 1));
        c_index += n * (basis + 1) + k;
        gn12 += fn12[k] * ann.c_type_pair[c_index];
      }
      accumulate_s(lmax, d12, x12, y12, z12, gn12, s);
    }
    find_q(
      lmax,
      paramb.has_q_222,
      paramb.has_q_1111,
      paramb.has_q_112,
      paramb.has_q_123,
      paramb.has_q_233,
      paramb.has_q_134,
      1,
      0,
      s,
      q);
    for (int abc = 0; abc < abc_count; ++abc) {
      sum_fxyz[static_cast<size_t>(N) * (n * abc_count + abc) + n1] = s[abc];
    }
  }
  const int channels = paramb.n_max_angular + 1;
  for (int d = 0; d < paramb.dim_angular / channels; ++d)
    descriptor[static_cast<size_t>(N) * (paramb.n_max_radial + 1 + d * channels + n) + n1] = q[d];
}

template <class Real = float, int Capacity = NEP_Spin_Model_File::COMPACT_ANN_DIM>
__global__ void find_potential(
  const int N,
  const int centers,
  const int descriptor_dim,
  const int hidden_neurons,
  const int num_types,
  const int* type,
  const float* descriptor,
  const float* parameters,
  const float* q_scaler,
  const double* energy_reference,
  double* potential,
  float* Fp,
  const double* wide_spin = nullptr,
  int structural_dim = 0)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= centers) {
    return;
  }
  const int atom_type = type[atom];
  const std::size_t type_block = static_cast<std::size_t>(hidden_neurons) * (descriptor_dim + 2);
  const float* w0 = parameters + static_cast<std::size_t>(atom_type) * type_block;
  const float* b0 = w0 + static_cast<std::size_t>(hidden_neurons) * descriptor_dim;
  const float* w1 = b0 + hidden_neurons;
  const float* b1 = parameters + static_cast<std::size_t>(num_types) * type_block;
  Real q[Capacity] = {0.0f};
  for (int d = 0; d < descriptor_dim; ++d) {
    q[d] = wide_spin && d >= structural_dim
             ? wide_spin[static_cast<std::size_t>(N) * (d - structural_dim) + atom] * q_scaler[d]
             : descriptor[static_cast<std::size_t>(N) * d + atom] * q_scaler[d];
  }
  Real energy = 0.0f;
  Real fp[Capacity] = {0.0f};
  for (int neuron = 0; neuron < hidden_neurons; ++neuron) {
    Real projection = 0.0f;
    for (int d = 0; d < descriptor_dim; ++d) {
      projection += w0[neuron * descriptor_dim + d] * q[d];
    }
    const Real activation = tanh(projection - b0[neuron]);
    const Real activation_derivative = 1.0f - activation * activation;
    energy += w1[neuron] * activation;
    for (int d = 0; d < descriptor_dim; ++d) {
      fp[d] += w1[neuron] * activation_derivative * w0[neuron * descriptor_dim + d];
    }
  }
  energy -= b1[0];
  potential[atom] += static_cast<double>(energy) + static_cast<double>(energy_reference[atom_type]);
  for (int d = 0; d < descriptor_dim; ++d) {
    Fp[static_cast<std::size_t>(N) * d + atom] = fp[d] * q_scaler[d];
  }
}

template <int lanes_per_atom>
__global__ void find_potential_warp(
  const int N,
  const int centers,
  const int descriptor_dim,
  const int hidden_neurons,
  const int num_types,
  const int* __restrict__ type,
  const float* __restrict__ descriptor,
  const float* __restrict__ parameters,
  const float* __restrict__ q_scaler,
  const double* __restrict__ energy_reference,
  double* potential,
  float* __restrict__ Fp)
{
  static_assert(32 % lanes_per_atom == 0, "one warp must contain complete atom tiles");
  constexpr int warps_per_block = 4;
  constexpr int atoms_per_warp = 32 / lanes_per_atom;
  constexpr int atoms_per_block = warps_per_block * atoms_per_warp;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int atom_lane = lane / lanes_per_atom;
  const int work_lane = lane - atom_lane * lanes_per_atom;
  const int atom_local = warp * atoms_per_warp + atom_lane;
  const int atom = blockIdx.x * atoms_per_block + atom_local;
  const nep_spin::WarpMask atom_mask = nep_spin::tile_mask(lanes_per_atom);

  extern __shared__ float state[];
  float* q = state + static_cast<std::size_t>(atom_local) * descriptor_dim;
  float* hidden_delta = state + static_cast<std::size_t>(atoms_per_block) * descriptor_dim +
                        static_cast<std::size_t>(atom_local) * hidden_neurons;

  if (atom < centers) {
    for (int d = work_lane; d < descriptor_dim; d += lanes_per_atom) {
      q[d] = descriptor[static_cast<std::size_t>(N) * d + atom] * q_scaler[d];
    }
  }
  __syncwarp(atom_mask);
  if (atom >= centers) {
    return;
  }

  const int atom_type = type[atom];
  const std::size_t type_block = static_cast<std::size_t>(hidden_neurons) * (descriptor_dim + 2);
  const float* w0 = parameters + static_cast<std::size_t>(atom_type) * type_block;
  const float* b0 = w0 + static_cast<std::size_t>(hidden_neurons) * descriptor_dim;
  const float* w1 = b0 + hidden_neurons;
  const float* b1 = parameters + static_cast<std::size_t>(num_types) * type_block;

  float energy = 0.0f;
  for (int neuron = work_lane; neuron < hidden_neurons; neuron += lanes_per_atom) {
    float projection = 0.0f;
    for (int d = 0; d < descriptor_dim; ++d) {
      projection += w0[neuron * descriptor_dim + d] * q[d];
    }
    const float activation = tanhf(projection - b0[neuron]);
    const float delta = w1[neuron] * (1.0f - activation * activation);
    hidden_delta[neuron] = delta;
    energy += w1[neuron] * activation;
  }
  for (int offset = lanes_per_atom / 2; offset > 0; offset >>= 1) {
    energy += __shfl_down_sync(atom_mask, energy, offset, lanes_per_atom);
  }
  __syncwarp(atom_mask);

  if (work_lane == 0) {
    energy -= b1[0];
    potential[atom] +=
      static_cast<double>(energy) + static_cast<double>(energy_reference[atom_type]);
  }
  for (int d = work_lane; d < descriptor_dim; d += lanes_per_atom) {
    float fp = 0.0f;
    for (int neuron = 0; neuron < hidden_neurons; ++neuron) {
      fp += hidden_delta[neuron] * w0[neuron * descriptor_dim + d];
    }
    Fp[static_cast<std::size_t>(N) * d + atom] = fp * q_scaler[d];
  }
}

template <int atoms_per_warp, int edge_lanes, bool l4_q222_only>
__global__ void find_force_angular_warp(
  const NEP_Spin::ParaMB paramb,
  const NEP_Spin::ANN ann,
  const int N,
  const int centers,
  const int owned,
  size_t result_stride,
  const Box box,
  const int* NN_angular,
  const int* NL_angular,
  const int* __restrict__ type,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const float* __restrict__ Fp,
  const float* __restrict__ sum_fxyz,
  double* force,
  double* virial)
{
  static_assert(atoms_per_warp * edge_lanes == 32, "one tile must fill one warp");
  constexpr int warps_per_block = 4;
  constexpr int centers_per_block = warps_per_block * atoms_per_warp;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int atom_lane = lane / edge_lanes;
  const int edge_lane = lane - atom_lane * edge_lanes;
  const nep_spin::WarpMask center_mask = nep_spin::tile_mask(edge_lanes);
  const int center_local = warp * atoms_per_warp + atom_lane;
  const int n1 = blockIdx.x * centers_per_block + center_local;

  const int abc_count = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
  const int sum_count = (paramb.n_max_angular + 1) * abc_count;
  const int state_size = paramb.dim_angular + sum_count;
  extern __shared__ float center_state[];
  float* center_Fp = center_state + center_local * state_size;
  float* center_sum_fxyz = center_Fp + paramb.dim_angular;

  if (n1 < centers) {
    for (int d = edge_lane; d < paramb.dim_angular; d += edge_lanes) {
      center_Fp[d] = Fp[static_cast<size_t>(N) * (paramb.n_max_radial + 1 + d) + n1];
    }
    for (int d = edge_lane; d < sum_count; d += edge_lanes) {
      center_sum_fxyz[d] = sum_fxyz[static_cast<size_t>(N) * d + n1];
    }
  }
  __syncwarp();

  if (n1 >= centers) {
    return;
  }
  const int t1 = type[n1];
  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  float center_force[3] = {};
  for (int i1 = edge_lane; i1 < NN_angular[n1]; i1 += edge_lanes) {
    const int index = i1 * N + n1;
    const int n2 = NL_angular[index];
    double x12 = x[n2] - x1;
    double y12 = y[n2] - y1;
    double z12 = z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    float r12[3] = {float(x12), float(y12), float(z12)};
    const float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
    float f12[3] = {0.0f};
    float fc12;
    float fcp12;
    const int t2 = type[n2];
    const float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
    const float rcinv = 1.0f / rc;
    nep_spin::find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

    float fn12[MAX_NUM_N];
    float fnp12[MAX_NUM_N];
    nep_spin::find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float gn12 = 0.0f;
      float gnp12 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_angular; ++k) {
        int c_index = paramb.num_c_radial;
        c_index += (t1 * paramb.num_types + t2) *
                   ((paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1));
        c_index += n * (paramb.basis_size_angular + 1) + k;
        gn12 += fn12[k] * ann.c_type_pair[c_index];
        gnp12 += fnp12[k] * ann.c_type_pair[c_index];
      }
      // The pointer already selects radial row n, so the helper uses zero row stride.
      if (l4_q222_only) {
        accumulate_f12<0>(
          4,
          true,
          false,
          false,
          false,
          false,
          false,
          5,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          center_Fp,
          center_sum_fxyz + n * abc_count,
          f12);
      } else {
        accumulate_f12<0>(
          paramb.L_max,
          paramb.has_q_222,
          paramb.has_q_1111,
          paramb.has_q_112,
          paramb.has_q_123,
          paramb.has_q_233,
          paramb.has_q_134,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          center_Fp,
          center_sum_fxyz + n * abc_count,
          f12);
      }
    }
    // One directed response contributes +f12 to its center and -f12 to its
    // neighbor. The neighbor-owned virial is (-r12) tensor f12.
    for (int d = 0; d < 3; ++d) {
      center_force[d] += f12[d];
      if (n2 < owned)
        atomicAdd(force + d * result_stride + n2, -static_cast<double>(f12[d]));
    }
    if (n2 < owned) {
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          const int component = virial_internal_component(3 * a + b);
          atomicAdd(virial + component * result_stride + n2, -static_cast<double>(r12[a] * f12[b]));
        }
      }
    }
  }
  for (int offset = edge_lanes / 2; offset > 0; offset >>= 1) {
    for (int d = 0; d < 3; ++d) {
      center_force[d] += __shfl_down_sync(center_mask, center_force[d], offset, edge_lanes);
    }
  }
  if (edge_lane == 0 && n1 < owned) {
    for (int d = 0; d < 3; ++d) {
      atomicAdd(force + d * result_stride + n1, static_cast<double>(center_force[d]));
    }
  }
}

static __global__ void find_force_radial(
  NEP_Spin::ParaMB paramb,
  NEP_Spin::ANN annmb,
  const int N,
  const int owned,
  size_t result_stride,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < owned) {
    int t1 = g_type[n1];
    float s_fx = 0.0f;
    float s_fy = 0.0f;
    float s_fz = 0.0f;
    float s_sxx = 0.0f;
    float s_sxy = 0.0f;
    float s_sxz = 0.0f;
    float s_syx = 0.0f;
    float s_syy = 0.0f;
    float s_syz = 0.0f;
    float s_szx = 0.0f;
    float s_szy = 0.0f;
    float s_szz = 0.0f;
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      int t2 = g_type[n2];
      double x12 = g_x[n2] - x1;
      double y12 = g_y[n2] - y1;
      double z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {float(x12), float(y12), float(z12)};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f12[3] = {0.0f};
      float f21[3] = {0.0f};
      float fc12, fcp12;
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      nep_spin::find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      nep_spin::find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        float gnp21 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index_12 = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          int c_index_21 = get_c_index(
            t2 * paramb.num_types + t1, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index_12];
          gnp21 += fnp12[k] * annmb.c_type_pair[c_index_21];
        }
        float tmp12 = g_Fp[static_cast<size_t>(N) * n + n1] * gnp12 * d12inv;
        float tmp21 = g_Fp[static_cast<size_t>(N) * n + n2] * gnp21 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
          f21[d] -= tmp21 * r12[d];
        }
      }
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx += r12[0] * f21[0];
      s_syy += r12[1] * f21[1];
      s_szz += r12[2] * f21[2];
      s_sxy += r12[0] * f21[1];
      s_sxz += r12[0] * f21[2];
      s_syx += r12[1] * f21[0];
      s_syz += r12[1] * f21[2];
      s_szx += r12[2] * f21[0];
      s_szy += r12[2] * f21[1];
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * result_stride] += s_sxx;
    g_virial[n1 + 1 * result_stride] += s_syy;
    g_virial[n1 + 2 * result_stride] += s_szz;
    g_virial[n1 + 3 * result_stride] += s_sxy;
    g_virial[n1 + 4 * result_stride] += s_sxz;
    g_virial[n1 + 5 * result_stride] += s_syz;
    g_virial[n1 + 6 * result_stride] += s_syx;
    g_virial[n1 + 7 * result_stride] += s_szx;
    g_virial[n1 + 8 * result_stride] += s_szy;
  }
}

static __global__ void find_partial_force_angular(
  NEP_Spin::ParaMB paramb,
  NEP_Spin::ANN annmb,
  const int N,
  const int centers,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* __restrict__ g_sum_fxyz,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < centers) {

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_Fp[static_cast<size_t>(N) * (paramb.n_max_radial + 1 + d) + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz
          [static_cast<size_t>(N) * (n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_angular[n1 + N * i1];
      double x12 = g_x[n2] - x1;
      double y12 = g_y[n2] - y1;
      double z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {float(x12), float(y12), float(z12)};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      nep_spin::find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      nep_spin::find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        float gn12 = 0.0f;
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            paramb.n_max_angular,
            paramb.basis_size_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_f12(
          paramb.L_max,
          paramb.has_q_222,
          paramb.has_q_1111,
          paramb.has_q_112,
          paramb.has_q_123,
          paramb.has_q_233,
          paramb.has_q_134,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Fp,
          sum_fxyz,
          f12);
      }
      g_f12x[index] = f12[0];
      g_f12y[index] = f12[1];
      g_f12z[index] = f12[2];
    }
  }
}

template <bool SmallBox>
__global__ void find_spin_zbl_force(
  const NEP_Spin::ParaMB paramb,
  const int atom_count,
  const int owned,
  size_t candidate_stride,
  const NEP_Spin::ZBL zbl,
  const Box box,
  const int* neighbor_count,
  const int* neighbor_list,
  const int* type,
  const double* x,
  const double* y,
  const double* z,
  const double* r12x,
  const double* r12y,
  const double* r12z,
  double* force_x,
  double* force_y,
  double* force_z,
  double* virial,
  double* potential)
{
  const int atom1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom1 >= owned) {
    return;
  }
  float energy = 0.0f;
  float force_sum[3] = {};
  float virial_sum[9] = {};
  const int type1 = type[atom1];
  const int atomic_number1 = zbl.atomic_numbers[type1];
  const float atomic_number_power1 = powf(static_cast<float>(atomic_number1), 0.23f);
  for (int neighbor = 0; neighbor < neighbor_count[atom1]; ++neighbor) {
    const size_t index = atom1 + candidate_stride * neighbor;
    const int atom2 = neighbor_list[index];
    float displacement[3];
    if (SmallBox) {
      displacement[0] = static_cast<float>(r12x[index]);
      displacement[1] = static_cast<float>(r12y[index]);
      displacement[2] = static_cast<float>(r12z[index]);
    } else {
      double dx = x[atom2] - x[atom1], dy = y[atom2] - y[atom1], dz = z[atom2] - z[atom1];
      apply_mic(box, dx, dy, dz);
      displacement[0] = dx;
      displacement[1] = dy;
      displacement[2] = dz;
    }
    const float distance = sqrtf(
      displacement[0] * displacement[0] + displacement[1] * displacement[1] +
      displacement[2] * displacement[2]);
    const float inverse_distance = 1.0f / distance;
    const int type2 = type[atom2];
    const int atomic_number2 = zbl.atomic_numbers[type2];
    const float inverse_screening_length =
      (atomic_number_power1 + powf(static_cast<float>(atomic_number2), 0.23f)) * 2.134563f;
    const float charge_product = K_C_SP * atomic_number1 * atomic_number2;
    float pair_energy = 0.0f;
    float pair_derivative = 0.0f;
    float inner_cutoff = zbl.rc_inner;
    float outer_cutoff = zbl.rc_outer;
    if (paramb.use_typewise_cutoff_zbl) {
      outer_cutoff = min(
        (COVALENT_RADIUS[atomic_number1 - 1] + COVALENT_RADIUS[atomic_number2 - 1]) *
          paramb.typewise_cutoff_zbl_factor,
        outer_cutoff);
      inner_cutoff = 0.0f;
    }
    find_f_and_fp_zbl(
      charge_product,
      inverse_screening_length,
      inner_cutoff,
      outer_cutoff,
      distance,
      inverse_distance,
      pair_energy,
      pair_derivative);
    const float force_scale = 0.5f * pair_derivative * inverse_distance;
    const float pair_force[3] = {
      displacement[0] * force_scale, displacement[1] * force_scale, displacement[2] * force_scale};
    energy += 0.5f * pair_energy;
    if (SmallBox) {
      atomicAdd(&force_x[atom1], static_cast<double>(pair_force[0]));
      atomicAdd(&force_y[atom1], static_cast<double>(pair_force[1]));
      atomicAdd(&force_z[atom1], static_cast<double>(pair_force[2]));
      atomicAdd(&force_x[atom2], static_cast<double>(-pair_force[0]));
      atomicAdd(&force_y[atom2], static_cast<double>(-pair_force[1]));
      atomicAdd(&force_z[atom2], static_cast<double>(-pair_force[2]));
      atomicAdd(&virial[atom2], static_cast<double>(-displacement[0] * pair_force[0]));
      atomicAdd(&virial[atom_count + atom2], static_cast<double>(-displacement[1] * pair_force[1]));
      atomicAdd(
        &virial[2 * atom_count + atom2], static_cast<double>(-displacement[2] * pair_force[2]));
      atomicAdd(
        &virial[3 * atom_count + atom2], static_cast<double>(-displacement[0] * pair_force[1]));
      atomicAdd(
        &virial[4 * atom_count + atom2], static_cast<double>(-displacement[0] * pair_force[2]));
      atomicAdd(
        &virial[5 * atom_count + atom2], static_cast<double>(-displacement[1] * pair_force[2]));
      atomicAdd(
        &virial[6 * atom_count + atom2], static_cast<double>(-displacement[1] * pair_force[0]));
      atomicAdd(
        &virial[7 * atom_count + atom2], static_cast<double>(-displacement[2] * pair_force[0]));
      atomicAdd(
        &virial[8 * atom_count + atom2], static_cast<double>(-displacement[2] * pair_force[1]));
    } else {
      force_sum[0] += 2.0f * pair_force[0];
      force_sum[1] += 2.0f * pair_force[1];
      force_sum[2] += 2.0f * pair_force[2];
      virial_sum[0] -= displacement[0] * pair_force[0];
      virial_sum[1] -= displacement[1] * pair_force[1];
      virial_sum[2] -= displacement[2] * pair_force[2];
      virial_sum[3] -= displacement[0] * pair_force[1];
      virial_sum[4] -= displacement[0] * pair_force[2];
      virial_sum[5] -= displacement[1] * pair_force[2];
      virial_sum[6] -= displacement[1] * pair_force[0];
      virial_sum[7] -= displacement[2] * pair_force[0];
      virial_sum[8] -= displacement[2] * pair_force[1];
    }
  }
  potential[atom1] += energy;
  if (!SmallBox) {
    force_x[atom1] += force_sum[0];
    force_y[atom1] += force_sum[1];
    force_z[atom1] += force_sum[2];
#pragma unroll
    for (int component = 0; component < 9; ++component) {
      virial[component * atom_count + atom1] += virial_sum[component];
    }
  }
}

} // namespace

static __global__ void scatter_spin(
  int n, int stride, PartitionLayout layout, const int* order, const double* spin, double* local)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= stride)
    return;
  const int id = i < layout.outer_right.local_end ? order[layout.source_index(i)] : -1;
  for (size_t d = 0; d < 3; ++d)
    local[i + d * stride] = id < 0 ? 0.0 : spin[id + d * n];
}

static __global__ void gather_mforce(
  int n,
  int stride,
  PartitionLayout::Slice owned,
  const int* order,
  const double* local,
  double* mforce)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned.local_end)
    return;
  const int id = order[owned.global_offset + i];
  for (size_t d = 0; d < 3; ++d)
    mforce[id + d * n] += local[i + d * stride];
}

template <int atoms_per_warp, int edge_lanes, bool l4_q222_only>
void NEP_Spin::launch_force_angular_warp(
  const int N,
  const NEP_Spin::ParaMB& paramb,
  const NEP_Spin::ANN& ann,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const Data& data,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  const int grid_size,
  const int block_size,
  const std::size_t shared_size,
  gpuStream_t stream)
{
  find_force_angular_warp<atoms_per_warp, edge_lanes, l4_q222_only>
    <<<grid_size, block_size, shared_size, stream>>>(
      paramb,
      ann,
      N,
      data.centers,
      data.owned,
      force.size() / 3,
      box,
      data.NN_angular.data(),
      data.NL_angular.data(),
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      data.Fp.data(),
      data.sum_fxyz.data(),
      force.data(),
      virial.data());
}

void NEP_Spin::launch_structural_descriptors(
  const int n,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  Data& data,
  const double* radial_edges,
  const double* angular_edges,
  int plane,
  gpuStream_t stream)
{
  const dim3 grid((data.centers + 63) / 64, paramb_.n_max_radial + paramb_.n_max_angular + 2);
  auto launch = [&](auto shape) {
    find_structural_descriptor<decltype(shape)::value><<<grid, 64, 0, stream>>>(
      paramb_,
      data.ann,
      n,
      data.centers,
      box,
      data.NN_radial.data(),
      data.NL_radial.data(),
      data.NN_angular.data(),
      data.NL_angular.data(),
      radial_edges,
      angular_edges,
      plane,
      type.data(),
      position.data(),
      position.data() + n,
      position.data() + 2 * n,
      data.descriptor.data(),
      data.sum_fxyz.data());
  };
  if (paramb_.L_max == 4 && paramb_.basis_size_angular == 8)
    launch(std::true_type{});
  else
    launch(std::false_type{});
  GPU_CHECK_KERNEL
}

static constexpr bool md_warp_density(int harmonics, int spin_components)
{
  // Distribute matrices that would occupy at least 96 scalars per neighbor lane.
  return harmonics * spin_components >= 96;
}

static constexpr bool md_cache_rows(int lanes, bool quadratic, bool fp32)
{
  return fp32 && !quadratic && lanes > 1;
}

static constexpr int md_force_lanes(int l, int order)
{
  // The adjoint needs more work per group than the forward contraction to fill a warp.
  return l == 0 ? 1 : (nep_spin::large_polynomial_density(l, order) ? 32 : 4);
}

// Specialize only the two polynomial ranks. Channel count and SOC coupling
// stay in the model tables, so all such models share the same kernels.
template <int L, int Order>
struct MDPolynomialLayout : nep_spin::View {
  enum : int {
    lmax = L,
    harmonic_capacity = (L + 1) * (L + 1),
    spin_lmax = L < Order ? L : Order,
    spin_components = nep_spin::PrimitiveBasis(L, Order).components,
    primitive_count = nep_spin::PrimitiveBasis(L, Order).count,
    spin_capacity = spin_components,
    // SOC has at most four parity sectors per rank; no-SOC has the full product.
    component_capacity =
      harmonic_capacity *
      ((spin_lmax + 1) * (spin_lmax + 1) > 4 ? (spin_lmax + 1) * (spin_lmax + 1) : 4),
    tile = md_force_lanes(L, Order),
    edge_cached = false
  };
  explicit MDPolynomialLayout(nep_spin::View v) : View(v) {}
  const float* edge_radial = nullptr;
  __device__ __forceinline__ nep_spin::Primitive primitive(int i) const
  {
    constexpr nep_spin::PrimitiveBasis basis(L, Order);
    return basis.entries[i];
  }
  __device__ nep_spin::Sector sector(int i) const { return sectors[i]; }
  __device__ nep_spin::Term term(int i) const { return terms[i]; }
  __device__ nep_spin::Term quadratic_term(int i) const { return terms[i]; }
  __device__ nep_spin::Center center(int i) const { return centers[i]; }
  __device__ nep_spin::Harmonic harmonic(int i) const { return harmonics[i]; }
};

// One full warp writes and consumes different moment components of the same center.
template <int L, int Order>
struct nep_spin::CenterMomentRows<MDPolynomialLayout<L, Order>>
  : std::integral_constant<bool, MDPolynomialLayout<L, Order>::tile == 32> {
};

template <int L, class Launch>
static void launch_md_order(nep_spin::View v, Launch launch)
{
  switch (v.order) {
    case 1:
      launch(MDPolynomialLayout<L, 1>(v), std::false_type{});
      break;
    case 2:
      launch(MDPolynomialLayout<L, 2>(v), std::integral_constant<bool, (L >= 2)>{});
      break;
    case 3:
      launch(MDPolynomialLayout<L, 3>(v), std::false_type{});
      break;
    case 4:
      launch(MDPolynomialLayout<L, 4>(v), std::false_type{});
      break;
    default:
      PRINT_INPUT_ERROR("Unsupported spin order for MD.");
  }
}

// The L2/O2 term and primitive tables are independent of C. Only the
// descriptor-column stride changes when a sector has more or fewer channels.
template <class Base>
struct MDQuadraticChannels : Base {
  int channels;
  explicit MDQuadraticChannels(int count) : channels(count) {}
  __device__ __forceinline__ nep_spin::Sector sector(int i) const
  {
    constexpr int local_columns = nep_spin::PrimitiveBasis(Base::lmax, Base::order).scalars;
    auto entry = Base::sector(i);
    entry.norm_column =
      local_columns + (entry.norm_column - local_columns) / Base::channels * channels;
    if (entry.scalar_column >= 0)
      entry.scalar_column =
        local_columns + (entry.scalar_column - local_columns) / Base::channels * channels;
    return entry;
  }
};

template <class Launch>
static void launch_md_layout(nep_spin::View v, bool soc, Launch launch)
{
  if (v.lmax == 2 && v.order == 2) {
    if (soc)
      launch(MDQuadraticChannels<nep_spin::MDLayoutSOC<2>>(v.channels), std::true_type{});
    else
      launch(MDQuadraticChannels<nep_spin::MDLayoutNoSOC<2>>(v.channels), std::true_type{});
  } else {
    switch (v.lmax) {
      case 0:
        launch_md_order<0>(v, launch);
        break;
      case 1:
        launch_md_order<1>(v, launch);
        break;
      case 2:
        launch_md_order<2>(v, launch);
        break;
      case 3:
        launch_md_order<3>(v, launch);
        break;
      case 4:
        launch_md_order<4>(v, launch);
        break;
      default:
        PRINT_INPUT_ERROR("Unsupported spin angular rank for MD.");
    }
  }
}

void NEP_Spin::RadialCache::reserve(std::size_t requested)
{
  // Remember a failed request so an optional workspace never retries every MD step.
  if (requested == bytes || (storage && requested < bytes))
    return;
  storage.reset();
  bytes = requested;
  if (requested == 0)
    return;
  void* ptr = nullptr;
  const auto status = gpuMalloc(&ptr, bytes);
  if (status == gpuErrorMemoryAllocation) {
    const auto pending = gpuGetLastError();
    if (pending != gpuErrorMemoryAllocation)
      CHECK(pending);
    return;
  }
  CHECK(status);
  storage.reset(ptr);
}

// Pass policy tags as arguments so kernel template parameters never depend on lambda captures.
template <bool WhenTrue = true, bool WhenFalse = false, class Launch, class... Args>
static void dispatch_md_flag(bool condition, const Launch& launch, const Args&... args)
{
  if (condition)
    launch(args..., std::integral_constant<bool, WhenTrue>{});
  else
    launch(args..., std::integral_constant<bool, WhenFalse>{});
}

void NEP_Spin::launch_spin_descriptors(
  const int N,
  const NEP_Spin::Model& model,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& spin,
  Data& data,
  const double* slot_r12,
  int r12_plane_size,
  gpuStream_t stream)
{
  const int plane = r12_plane_size;
  auto evaluate = [&](auto layout, auto* radial, auto* output, int offset) {
    using Layout = decltype(layout);
    using Real = typename std::remove_pointer<decltype(radial)>::type;
    using Edge = nep_spin::RadialEdge<Real>;
    const int neighbors = slot_r12 ? plane / N : data.capacity;
    const size_t tiles = (size_t(neighbors) + Layout::tile - 1) / Layout::tile;
    const size_t count = tiles * Layout::tile * static_cast<size_t>(N) * layout.channels;
    data.radial_edges.reserve(count * sizeof(Edge));
    auto* edges = static_cast<Edge*>(data.radial_edges.storage.get());
    constexpr bool warp_density = std::is_base_of<nep_spin::View, Layout>::value &&
                                  md_warp_density(Layout::harmonic_capacity, Layout::spin_capacity);
    constexpr int lanes = warp_density ? 32 : Layout::tile;
    const size_t work = static_cast<size_t>(data.centers) * (model.spin_n_max + 1) * lanes;
    nep_spin::descriptors<warp_density, true><<<(work + 63) / 64, 64, 0, stream>>>(
      layout,
      N,
      offset,
      model.num_types,
      model.spin_basis_size,
      box,
      type.data(),
      data.spin_type_active.data(),
      position.data(),
      spin.data(),
      data.NN_spin.data(),
      data.NL_spin.data(),
      slot_r12,
      plane,
      data.spin_cutoff_pair.data(),
      radial,
      data.parameters.data() + model.model_parameter_count - model.spin_projection_parameter_count,
      data.spin_moments.data(),
      output,
      warp_density ? data.spin_layout.forward.view() : nep_spin::ProjectionView{},
      data.spin_layout.transpose.paired()
        ? data.spin_moments.data() + size_t(N) * layout.channels * layout.components
        : nullptr,
      edges,
      data.centers);
  };
  if (data.wide_spin_descriptors.size()) {
    evaluate(
      MDPolynomialLayout<4, 4>(data.spin_layout.view),
      data.wide_radial.data(),
      data.wide_spin_descriptors.data(),
      0);
    GPU_CHECK_KERNEL
    return;
  }
  auto launch = [&](auto layout, auto) {
    evaluate(
      layout, data.radial_coefficients.data(), data.descriptor.data(), model.struct_descriptor_dim);
  };
  launch_md_layout(data.spin_layout.view, model.spin_soc, launch);
  GPU_CHECK_KERNEL
}

void NEP_Spin::launch_spin_forces(
  const int N,
  const NEP_Spin::Model& model,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& spin,
  Data& data,
  GPU_Vector<double>& force,
  GPU_Vector<double>& mforce,
  GPU_Vector<double>& virial,
  const double* slot_r12,
  int r12_plane_size,
  gpuStream_t stream)
{
  const int plane = r12_plane_size;
  auto launch_kernel = [&](auto layout, auto* radial, auto quadratic, auto fused, auto cached) {
    using Layout = decltype(layout);
    using Real = typename std::remove_pointer<decltype(radial)>::type;
    auto* edges = static_cast<nep_spin::RadialEdge<Real>*>(data.radial_edges.storage.get());
    constexpr int batch = decltype(fused)::value ? 3 : 1;
    const int batches = (model.spin_n_max + batch) / batch;
    nep_spin::forces<
      Layout,
      true,
      decltype(quadratic)::value,
      decltype(fused)::value,
      decltype(cached)::value,
      true>
      <<<(static_cast<size_t>(data.centers) * batches * Layout::tile + 63) / 64, 64, 0, stream>>>(
        layout,
        N,
        model.struct_descriptor_dim,
        model.num_types,
        model.spin_basis_size,
        box,
        type.data(),
        data.spin_type_active.data(),
        position.data(),
        spin.data(),
        data.NN_spin.data(),
        data.NL_spin.data(),
        slot_r12,
        plane,
        data.spin_cutoff_pair.data(),
        radial,
        data.parameters.data() + model.model_parameter_count -
          model.spin_projection_parameter_count,
        data.spin_moments.data(),
        data.Fp.data(),
        force.data(),
        mforce.data(),
        virial.data(),
        false,
        !decltype(cached)::value && Layout::tile > 1 &&
            Layout::tile != nep_spin::SpinProjection::width
          ? data.spin_layout.adjoint_order.data()
          : nullptr,
        decltype(cached)::value ||
            (!decltype(quadratic)::value && Layout::tile == nep_spin::SpinProjection::width)
          ? data.spin_layout.transpose.view()
          : nep_spin::ProjectionView{},
        edges,
        data.centers,
        data.owned,
        force.size() / 3);
  };
  auto select_rows = [&](auto layout, auto* radial, auto quadratic, auto fused) {
    using Layout = decltype(layout);
    using Real = typename std::remove_pointer<decltype(radial)>::type;
    constexpr bool cache_rows =
      md_cache_rows(Layout::tile, decltype(quadratic)::value, std::is_same<Real, float>::value);
    constexpr bool compact = nep_spin::compact_fused_rows(
      Layout::tile, Layout::harmonic_capacity * Layout::spin_capacity, decltype(fused)::value);
    dispatch_md_flag<cache_rows, cache_rows && !compact>(
      data.spin_layout.transpose.paired(), launch_kernel, layout, radial, quadratic, fused);
  };
  auto launch = [&](auto layout, auto* radial, auto quadratic) {
    using Layout = decltype(layout);
    using Real = typename std::remove_pointer<decltype(radial)>::type;
    // Medium-sized matrices fit the narrow tile better when it owns just one channel.
    constexpr bool can_fuse =
      !decltype(quadratic)::value && std::is_same<Real, float>::value &&
      (Layout::tile == nep_spin::SpinProjection::width || Layout::harmonic_capacity <= 4);
    dispatch_md_flag<can_fuse>(model.spin_n_max > 0, select_rows, layout, radial, quadratic);
  };
  if (data.wide_radial.size())
    launch(
      MDPolynomialLayout<4, 4>(data.spin_layout.view), data.wide_radial.data(), std::false_type{});
  else
    launch_md_layout(data.spin_layout.view, model.spin_soc, [&](auto layout, auto quadratic) {
      launch(layout, data.radial_coefficients.data(), quadratic);
    });
  GPU_CHECK_KERNEL
}

int NEP_Spin::Body_Channels::count(void) const
{
  return l_max_3body + static_cast<int>(has_q_222) + static_cast<int>(has_q_1111) +
         static_cast<int>(has_q_112) + static_cast<int>(has_q_123) + static_cast<int>(has_q_233) +
         static_cast<int>(has_q_134);
}

NEP_Spin::NEP_Spin(Partition& partition, const char* file_potential, int direction)
  : partition_(partition), direction_(direction)
{
  try {
    read_model(file_potential);
  } catch (const std::exception& error) {
    PRINT_INPUT_ERROR(error.what());
  }
  rc = std::max({model_.cutoff_radial, model_.cutoff_angular, model_.spin_cutoff});
  printf(
    "Use NEP-spin potential with %d atom type%s.\n",
    model_.num_types,
    model_.num_types == 1 ? "" : "s");
  printf(
    "    structural/spin descriptor dimensions = %d/%d.\n",
    model_.struct_descriptor_dim,
    model_.spin_descriptor_dim);
  printf(
    "    radial/angular/spin cutoffs = %g/%g/%g A.\n",
    model_.cutoff_radial,
    model_.cutoff_angular,
    model_.spin_cutoff);
}

NEP_Spin::~NEP_Spin()
{
  for (int p = 0; p < partition_.num_partitions(); ++p) {
    partition_.set_device(p);
    CHECK(gpuEventDestroy(data_[p]->ready));
    CHECK(gpuStreamDestroy(data_[p]->spin_stream));
    data_[p].reset();
  }
  partition_.set_device(0);
}

void NEP_Spin::read_model(const char* file_potential)
{
  std::ifstream input(file_potential);
  NEP_Spin_Model_File file;
  std::string error;
  if (!file.read(input, error)) {
    throw std::runtime_error(error);
  }
  model_.elements = file.elements;
  model_.num_types = file.elements.size();
  model_.cutoff_radial = file.rc_radial;
  model_.cutoff_angular = file.rc_angular;
  if (file.max_radial <= 0 || file.max_angular <= 0) {
    throw std::runtime_error("NEP_Spin neighbor capacities must be positive");
  }
  model_.n_max_radial = file.n_max[0];
  model_.n_max_angular = file.n_max[1];
  model_.basis_size_radial = file.basis_size[0];
  model_.basis_size_angular = file.basis_size[1];
  model_.body.l_max_3body = file.l_max[0];
  model_.body.has_q_222 = file.l_max[1] != 0;
  model_.body.has_q_1111 = file.l_max[2] != 0;
  model_.body.has_q_112 = file.l_max[3] != 0;
  model_.body.has_q_123 = file.l_max[4] != 0;
  model_.body.has_q_233 = file.l_max[5] != 0;
  model_.body.has_q_134 = file.l_max[6] != 0;
  model_.hidden_neurons = file.num_neurons;
  model_.spin_basis_size = file.spin_basis_size;
  model_.spin_n_max = file.spin_n_max;
  model_.spin_cutoff_by_type.assign(file.spin_cutoff.begin(), file.spin_cutoff.end());
  model_.spin_cutoff = *std::max_element(file.spin_cutoff.begin(), file.spin_cutoff.end());
  model_.spin_order = file.spin_order;
  model_.spin_soc = file.spin_soc;
  model_.spin_type_active = file.spin_type;
  model_.energy_reference = file.energy_reference;
  model_.struct_descriptor_dim = file.dim_struct;
  model_.spin_descriptor_dim = file.dim_spin;
  model_.descriptor_dim = file.dim;
  zbl_.enabled = file.enable_zbl;
  zbl_.num_types = model_.num_types;
  zbl_.rc_inner = file.zbl_rc_inner;
  zbl_.rc_outer = file.zbl_rc_outer;
  paramb_.use_typewise_cutoff_zbl = file.use_typewise_cutoff_zbl;
  paramb_.typewise_cutoff_zbl_factor = file.typewise_cutoff_zbl_factor;
  for (int type = 0; type < model_.num_types; ++type) {
    for (int element = 0; element < NUM_ELEMENTS; ++element) {
      if (model_.elements[type] == kElementSymbols[element]) {
        zbl_.atomic_numbers[type] = element + 1;
        break;
      }
    }
  }

  const std::size_t types = static_cast<std::size_t>(model_.num_types);
  const std::size_t type_pairs = types * types;
  model_.ann_parameter_count =
    static_cast<std::size_t>(model_.descriptor_dim + 2) * model_.hidden_neurons * types + 1;
  model_.radial_parameter_count =
    static_cast<std::size_t>(model_.n_max_radial + 1) * (model_.basis_size_radial + 1) * type_pairs;
  model_.angular_parameter_count = static_cast<std::size_t>(model_.n_max_angular + 1) *
                                   (model_.basis_size_angular + 1) * type_pairs;
  model_.spin_projection_parameter_count =
    static_cast<std::size_t>(file.projection_parameter_count);
  model_.model_parameter_count = model_.ann_parameter_count + model_.radial_parameter_count +
                                 model_.angular_parameter_count +
                                 model_.spin_projection_parameter_count;

  paramb_.num_types = model_.num_types;
  paramb_.num_types_sq = model_.num_types * model_.num_types;
  paramb_.n_max_radial = model_.n_max_radial;
  paramb_.n_max_angular = model_.n_max_angular;
  paramb_.basis_size_radial = model_.basis_size_radial;
  paramb_.basis_size_angular = model_.basis_size_angular;
  paramb_.L_max = model_.body.l_max_3body;
  paramb_.num_L = model_.body.count();
  paramb_.has_q_222 = model_.body.has_q_222;
  paramb_.has_q_1111 = model_.body.has_q_1111;
  paramb_.has_q_112 = model_.body.has_q_112;
  paramb_.has_q_123 = model_.body.has_q_123;
  paramb_.has_q_233 = model_.body.has_q_233;
  paramb_.has_q_134 = model_.body.has_q_134;
  paramb_.dim_angular = (model_.n_max_angular + 1) * model_.body.count();
  paramb_.num_c_radial = static_cast<int>(model_.radial_parameter_count);
  paramb_.rc_radial_max = model_.cutoff_radial;
  paramb_.rc_radial_max_inv = 1.0f / model_.cutoff_radial;
  for (int type = 0; type < model_.num_types; ++type) {
    paramb_.rc_radial[type] = model_.cutoff_radial;
    paramb_.rc_angular[type] = model_.cutoff_angular;
  }

  paramb_.MN_radial = file.max_radial;
  paramb_.MN_angular = file.max_angular;
  std::vector<float> spin_cutoff_pair(
    static_cast<std::size_t>(model_.num_types) * model_.num_types);
  for (int type_i = 0; type_i < model_.num_types; ++type_i) {
    for (int type_j = 0; type_j < model_.num_types; ++type_j) {
      spin_cutoff_pair[type_i * model_.num_types + type_j] = static_cast<float>(
        0.5 * (model_.spin_cutoff_by_type[type_i] + model_.spin_cutoff_by_type[type_j]));
    }
  }

  for (int p = 0; p < partition_.num_partitions(); ++p) {
    partition_.set_device(p);
    data_.push_back(std::make_unique<Data>());
    initialize_data(*data_.back(), file, spin_cutoff_pair);
  }
  partition_.set_device(0);
  model_.spin_moment_count = data_[0]->spin_layout.view.components * (model_.spin_n_max + 1);
}

void NEP_Spin::initialize_data(
  Data& data, const NEP_Spin_Model_File& file, const std::vector<float>& spin_cutoff_pair)
{
  CHECK(gpuStreamCreateWithFlags(&data.spin_stream, gpuStreamNonBlocking));
  CHECK(gpuEventCreateWithFlags(&data.ready, gpuEventDisableTiming));
  data.neighbor_error.resize(1, {});
  data.spin_cutoff_pair.resize(spin_cutoff_pair.size());
  data.spin_cutoff_pair.copy_from_host(spin_cutoff_pair.data());
  const int l = file.spin_l_max;
  const int harmonics = (l + 1) * (l + 1);
  const int spins = nep_spin::PrimitiveBasis(l, file.spin_order).components;
  const int lanes = md_force_lanes(l, file.spin_order);
  const bool warp_density = md_warp_density(harmonics, spins);
  const bool cache_rows = md_cache_rows(
    lanes,
    l >= 2 && file.spin_order == 2,
    !nep_spin::needs_wide_forward(model_.spin_soc, l, file.spin_order));
  const float* projection =
    file.parameters.data() + file.parameters.size() - file.projection_parameter_count;
  const int radial_count =
    model_.num_types * model_.num_types * (model_.spin_n_max + 1) * (model_.spin_basis_size + 1);
  data.spin_layout.initialize(
    model_.spin_n_max + 1,
    l,
    model_.spin_order,
    model_.spin_soc,
    lanes,
    projection + radial_count,
    warp_density,
    cache_rows);
  data.parameters.resize(file.parameters.size() + file.q_scaler.size());
  data.parameters.copy_from_host(file.parameters.data(), file.parameters.size());
  data.parameters.copy_from_host(
    file.q_scaler.data(), file.q_scaler.size(), static_cast<int>(file.parameters.size()));

  const auto& energy_reference = model_.energy_reference;
  data.energy_reference.resize(energy_reference.size());
  data.energy_reference.copy_from_host(energy_reference.data());
  if (std::any_of(file.spin_walls.begin(), file.spin_walls.end(), [](const Spin_Walls& wall) {
        return wall.enabled();
      })) {
    data.spin_walls.resize(file.spin_walls.size());
    data.spin_walls.copy_from_host(file.spin_walls.data());
  }
  // MD keeps model parameters fixed: stage independent c_spin once, then reuse on every step.
  auto stage_radial = [&](auto* output) {
    nep_spin::copy_spin_radial<<<(radial_count + 127) / 128, 128>>>(
      radial_count,
      data.parameters.data() + model_.model_parameter_count -
        model_.spin_projection_parameter_count,
      output);
    GPU_CHECK_KERNEL
  };
  if (nep_spin::needs_wide_forward(model_.spin_soc, file.spin_l_max, model_.spin_order)) {
    data.wide_radial.resize(radial_count);
    stage_radial(data.wide_radial.data());
  } else {
    data.radial_coefficients.resize(radial_count);
    stage_radial(data.radial_coefficients.data());
  }
  data.spin_type_active.resize(model_.spin_type_active.size());
  data.spin_type_active.copy_from_host(model_.spin_type_active.data());

  data.ann.dim = model_.descriptor_dim;
  data.ann.num_neurons1 = model_.hidden_neurons;
  data.ann.num_para_ann = static_cast<int>(model_.ann_parameter_count);
  data.ann.num_para = static_cast<int>(model_.model_parameter_count);
  float* pointer = data.parameters.data();
  for (int type = 0; type < model_.num_types; ++type) {
    data.ann.w0[type] = pointer;
    pointer += model_.hidden_neurons * model_.descriptor_dim;
    data.ann.b0[type] = pointer;
    pointer += model_.hidden_neurons;
    data.ann.w1[type] = pointer;
    pointer += model_.hidden_neurons;
  }
  data.ann.b1 = pointer;
  data.ann.c_type_pair = data.parameters.data() + model_.ann_parameter_count;
  data.ann.q_scaler = data.parameters.data() + model_.model_parameter_count;
}

void NEP_Spin::resize_workspace(Data& data, const LocalPartition& local)
{
  const size_t stride = local.atoms.type.size();
  data.centers = local.layout.num_centers();
  data.owned = local.layout.num_owned();
  const bool resize = data.NN_radial.size() != stride;
  if (resize) {
    data.NN_radial.resize(stride);
    data.NN_angular.resize(stride);
    data.NN_spin.resize(stride);
    data.descriptor.resize(stride * model_.descriptor_dim);
    data.Fp.resize(stride * model_.descriptor_dim);
    if (data.wide_radial.size())
      data.wide_spin_descriptors.resize(stride * model_.spin_descriptor_dim);
    const auto& layout = data.spin_layout.view;
    const int harmonics = (layout.lmax + 1) * (layout.lmax + 1);
    const int extra = data.spin_layout.transpose.paired() ? harmonics * layout.channels : 0;
    data.spin_moments.resize(stride * (model_.spin_moment_count + extra));
    const int l = model_.body.l_max_3body;
    const size_t count = stride * (model_.n_max_angular + 1) * ((l + 1) * (l + 1) - 1);
    data.sum_fxyz.resize(std::max<size_t>(1, count));
  }
  if (local.direct) {
    if (resize || data.capacity)
      small_box_capacity_ = 0;
    data.capacity = 0;
    return;
  }
  const auto& neighbors = local.neighbors;
  const size_t capacity = std::max<size_t>(1, neighbors.NL.size() / neighbors.stride());
  if (!resize && capacity <= static_cast<size_t>(data.capacity))
    return;
  if (stride > static_cast<size_t>(std::numeric_limits<int>::max()) / capacity)
    PRINT_INPUT_ERROR("NEP-Spin neighbor indices exceed int.");
  data.capacity = capacity;
  const size_t slots = stride * capacity;
  data.NL_radial.resize(slots);
  data.NL_angular.resize(slots);
  data.NL_spin.resize(slots);
  data.f12x.resize(slots);
  data.f12y.resize(slots);
  data.f12z.resize(slots);
}

void NEP_Spin::compute(
  const int,
  Box&,
  const GPU_Vector<int>&,
  const GPU_Vector<double>&,
  GPU_Vector<double>&,
  GPU_Vector<double>&,
  GPU_Vector<double>&,
  const std::vector<Group>&,
  const float)
{
  PRINT_INPUT_ERROR("NEP_Spin requires spin inputs.");
}

void NEP_Spin::initialize_small_box(const Box& box)
{
  const int atoms = data_[0]->NN_radial.size();
  const int neighbors = get_nep_image_count(atoms, rc, box, expanded_box_.num_cells, false);
  const int slots = std::max(1, std::min(neighbors, paramb_.MN_radial));
  if (slots > small_box_capacity_)
    resize_small_box_storage(slots);
}

void NEP_Spin::resize_small_box_storage(int capacity)
{
  Data& data = *data_[0];
  const size_t atoms = data.NN_radial.size();
  if (
    capacity <= 0 || atoms > static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                               (3 * static_cast<std::size_t>(capacity))) {
    PRINT_INPUT_ERROR("NEP_Spin small-box displacement storage exceeds int indexing.");
  }
  const std::size_t plane_size = atoms * static_cast<std::size_t>(capacity);
  if (plane_size > std::numeric_limits<std::size_t>::max() / (3 * sizeof(double))) {
    PRINT_INPUT_ERROR("NEP_Spin small-box displacement storage overflows size_t.");
  }
  small_box_capacity_ = capacity;
  data.NL_radial.resize(plane_size);
  data.NL_angular.resize(plane_size);
  data.NL_spin.resize(plane_size);
  data.r12_radial.resize(3 * plane_size);
  data.r12_angular.resize(3 * plane_size);
  data.r12_spin.resize(3 * plane_size);
  data.f12x.resize(plane_size);
  data.f12y.resize(plane_size);
  data.f12z.resize(plane_size);
}

void NEP_Spin::compute_local(
  int p,
  const LocalPartition& local,
  const Box& box,
  const GPU_Vector<double>& spin,
  GPU_Vector<double>& mforce)
{
  Data& data = *data_[p];
  resize_workspace(data, local);
  const auto& type = local.atoms.type;
  const auto& position = local.atoms.position;
  auto& potential = local.atoms.potential;
  auto& force = local.atoms.force;
  auto& virial = local.atoms.virial;
  const int N = type.size();
  const int owned = local.layout.num_owned();
  const int centers = local.layout.num_centers();
  const size_t result_stride = potential.size();
  const gpuStream_t stream = local.stream;
  constexpr int block_size = 64;
  const int grid_size = (centers - 1) / block_size + 1;
  auto finish = [&]() {
    if (data.spin_walls.size()) {
      add_spin_wall<<<grid_size, block_size, 0, stream>>>(
        N,
        type.data(),
        spin.data(),
        data.spin_walls.data(),
        potential.data(),
        mforce.data(),
        owned,
        result_stride);
      GPU_CHECK_KERNEL
    }
  };
  auto launch_potential = [&]() {
    auto launch = [&](auto precision, const double* wide) {
      auto launch_dim = [&](auto capacity) {
        find_potential<decltype(precision), decltype(capacity)::value>
          <<<grid_size, block_size, 0, stream>>>(
            N,
            centers,
            model_.descriptor_dim,
            model_.hidden_neurons,
            model_.num_types,
            type.data(),
            data.descriptor.data(),
            data.parameters.data(),
            data.parameters.data() + model_.model_parameter_count,
            data.energy_reference.data(),
            potential.data(),
            data.Fp.data(),
            wide,
            model_.struct_descriptor_dim);
      };
      if (model_.descriptor_dim <= NEP_Spin_Model_File::COMPACT_ANN_DIM)
        launch_dim(std::integral_constant<int, NEP_Spin_Model_File::COMPACT_ANN_DIM>{});
      else
        launch_dim(std::integral_constant<int, NEP_Spin_Model_File::MAX_DIM_SPIN>{});
    };
    if (data.wide_spin_descriptors.size())
      launch(double{}, data.wide_spin_descriptors.data());
    else
      launch(float{}, nullptr);
  };
  if (local.direct) {
    initialize_small_box(box);
    find_neighbor_list_spin_small_box<<<grid_size, block_size, 0, stream>>>(
      paramb_,
      static_cast<float>(model_.spin_cutoff),
      N,
      box,
      expanded_box_,
      small_box_capacity_,
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      data.NN_radial.data(),
      data.NL_radial.data(),
      data.NN_angular.data(),
      data.NL_angular.data(),
      data.NN_spin.data(),
      data.NL_spin.data(),
      data.r12_radial.data(),
      data.r12_angular.data(),
      data.r12_spin.data(),
      data.neighbor_error.data());
    GPU_CHECK_KERNEL
    check_nep_neighbors(data.neighbor_error, stream);
    const int plane_size = N * small_box_capacity_;
    launch_structural_descriptors(
      N, box, type, position, data, data.r12_radial.data(), data.r12_angular.data(), plane_size);
    launch_spin_descriptors(
      N, model_, box, type, position, spin, data, data.r12_spin.data(), plane_size);
    launch_potential();
    GPU_CHECK_KERNEL
    spin_find_force_radial_small_box<<<grid_size, block_size, 0, stream>>>(
      paramb_,
      data.ann,
      N,
      data.NN_radial.data(),
      data.NL_radial.data(),
      type.data(),
      data.r12_radial.data(),
      data.r12_radial.data() + plane_size,
      data.r12_radial.data() + 2 * plane_size,
      data.Fp.data(),
      force.data(),
      force.data() + N,
      force.data() + 2 * N,
      virial.data());
    GPU_CHECK_KERNEL
    spin_find_force_angular_small_box<<<grid_size, block_size, 0, stream>>>(
      paramb_,
      data.ann,
      N,
      data.NN_angular.data(),
      data.NL_angular.data(),
      type.data(),
      data.r12_angular.data(),
      data.r12_angular.data() + plane_size,
      data.r12_angular.data() + 2 * plane_size,
      data.Fp.data(),
      data.sum_fxyz.data(),
      force.data(),
      force.data() + N,
      force.data() + 2 * N,
      virial.data());
    GPU_CHECK_KERNEL
    launch_spin_forces(
      N,
      model_,
      box,
      type,
      position,
      spin,
      data,
      force,
      mforce,
      virial,
      data.r12_spin.data(),
      plane_size);
    if (zbl_.enabled) {
      find_spin_zbl_force<true><<<grid_size, block_size, 0, stream>>>(
        paramb_,
        N,
        N,
        N,
        zbl_,
        box,
        data.NN_radial.data(),
        data.NL_radial.data(),
        type.data(),
        nullptr,
        nullptr,
        nullptr,
        data.r12_radial.data(),
        data.r12_radial.data() + plane_size,
        data.r12_radial.data() + 2 * plane_size,
        force.data(),
        force.data() + N,
        force.data() + 2 * N,
        virial.data(),
        potential.data());
      GPU_CHECK_KERNEL
    }
    finish();
    return;
  }

  const auto& candidates = local.neighbors;
  constexpr int neighbor_block_size = 128;
  const int neighbor_grid_size = (centers - 1) / neighbor_block_size + 1;
  find_local_neighbors_spin<<<neighbor_grid_size, neighbor_block_size, 0, stream>>>(
    N,
    centers,
    candidates.stride(),
    box,
    static_cast<float>(model_.cutoff_radial * model_.cutoff_radial),
    static_cast<float>(model_.cutoff_angular * model_.cutoff_angular),
    static_cast<float>(model_.spin_cutoff * model_.spin_cutoff),
    position.data(),
    position.data() + N,
    position.data() + 2 * N,
    candidates.NN.data(),
    candidates.NL.data(),
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    data.NN_spin.data(),
    data.NL_spin.data(),
    paramb_.MN_radial,
    paramb_.MN_angular,
    data.neighbor_error.data(),
    !local.single_partition);
  GPU_CHECK_KERNEL
  if (local.single_partition) {
    check_nep_neighbors(data.neighbor_error, stream);
  }

  CHECK(gpuEventRecord(data.ready, stream));
  CHECK(gpuStreamWaitEvent(data.spin_stream, data.ready, 0));
  launch_spin_descriptors(N, model_, box, type, position, spin, data, nullptr, 0, data.spin_stream);
  CHECK(gpuEventRecord(data.ready, data.spin_stream));
  launch_structural_descriptors(N, box, type, position, data, nullptr, nullptr, 0, stream);
  CHECK(gpuStreamWaitEvent(stream, data.ready, 0));
  constexpr int potential_lanes_per_atom = 4;
  constexpr int potential_block_size = 128;
  constexpr int potential_atoms_per_block = potential_block_size / potential_lanes_per_atom;
  const int potential_grid_size = (centers - 1) / potential_atoms_per_block + 1;
  const std::size_t potential_shared_size = static_cast<std::size_t>(potential_atoms_per_block) *
                                            (model_.descriptor_dim + model_.hidden_neurons) *
                                            sizeof(float);
  constexpr std::size_t maximum_potential_shared_size = 48 * 1024;
  if (
    !data.wide_spin_descriptors.size() && potential_shared_size <= maximum_potential_shared_size) {
    find_potential_warp<potential_lanes_per_atom>
      <<<potential_grid_size, potential_block_size, potential_shared_size, stream>>>(
        N,
        centers,
        model_.descriptor_dim,
        model_.hidden_neurons,
        model_.num_types,
        type.data(),
        data.descriptor.data(),
        data.parameters.data(),
        data.parameters.data() + model_.model_parameter_count,
        data.energy_reference.data(),
        potential.data(),
        data.Fp.data());
  } else {
    launch_potential();
  }
  GPU_CHECK_KERNEL

  find_force_radial<<<(owned + 63) / 64, 64, 0, stream>>>(
    paramb_,
    data.ann,
    N,
    owned,
    result_stride,
    box,
    data.NN_radial.data(),
    data.NL_radial.data(),
    type.data(),
    position.data(),
    position.data() + N,
    position.data() + 2 * N,
    data.Fp.data(),
    force.data(),
    force.data() + result_stride,
    force.data() + 2 * result_stride,
    virial.data());
  GPU_CHECK_KERNEL

  constexpr int angular_atoms_per_warp = 4;
  constexpr int angular_edge_lanes = 8;
  constexpr int angular_block_size = 128;
  constexpr int angular_centers_per_block = angular_block_size / 32 * angular_atoms_per_warp;
  const int angular_grid_size = (centers - 1) / angular_centers_per_block + 1;
  const int abc_count = (paramb_.L_max + 1) * (paramb_.L_max + 1) - 1;
  const int angular_state_size = paramb_.dim_angular + (paramb_.n_max_angular + 1) * abc_count;
  const std::size_t angular_shared_size =
    static_cast<std::size_t>(angular_centers_per_block) * angular_state_size * sizeof(float);
  constexpr std::size_t maximum_angular_shared_size = 48 * 1024;
  const bool use_direct_angular_force = angular_shared_size <= maximum_angular_shared_size;
  if (use_direct_angular_force) {
    // The body-channel signature comes from l_max in the model input. Keep a
    // generic instance for every signature other than the common L4+q222 case.
    const bool l4_q222_only = paramb_.L_max == 4 && paramb_.has_q_222 && !paramb_.has_q_1111 &&
                              !paramb_.has_q_112 && !paramb_.has_q_123 && !paramb_.has_q_233 &&
                              !paramb_.has_q_134 && paramb_.num_L == 5;
    if (l4_q222_only) {
      launch_force_angular_warp<angular_atoms_per_warp, angular_edge_lanes, true>(
        N,
        paramb_,
        data.ann,
        box,
        type,
        position,
        data,
        force,
        virial,
        angular_grid_size,
        angular_block_size,
        angular_shared_size,
        stream);
    } else {
      launch_force_angular_warp<angular_atoms_per_warp, angular_edge_lanes, false>(
        N,
        paramb_,
        data.ann,
        box,
        type,
        position,
        data,
        force,
        virial,
        angular_grid_size,
        angular_block_size,
        angular_shared_size,
        stream);
    }
  } else {
    find_partial_force_angular<<<(centers + 63) / 64, 64, 0, stream>>>(
      paramb_,
      data.ann,
      N,
      centers,
      box,
      data.NN_angular.data(),
      data.NL_angular.data(),
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      data.Fp.data(),
      data.sum_fxyz.data(),
      data.f12x.data(),
      data.f12y.data(),
      data.f12z.data());
  }
  GPU_CHECK_KERNEL
  if (!use_direct_angular_force) {
    const size_t stride = N;
    find_properties_many_body(
      {owned, centers, stride, stride, result_stride, stream},
      box,
      data.NN_angular.data(),
      data.NL_angular.data(),
      data.f12x.data(),
      data.f12y.data(),
      data.f12z.data(),
      position,
      force,
      virial);
  }

  launch_spin_forces(
    N, model_, box, type, position, spin, data, force, mforce, virial, nullptr, 0, stream);
  if (zbl_.enabled) {
    find_spin_zbl_force<false><<<grid_size, block_size, 0, stream>>>(
      paramb_,
      result_stride,
      owned,
      candidates.stride(),
      zbl_,
      box,
      candidates.NN.data(),
      candidates.NL.data(),
      type.data(),
      position.data(),
      position.data() + N,
      position.data() + 2 * N,
      nullptr,
      nullptr,
      nullptr,
      force.data(),
      force.data() + result_stride,
      force.data() + 2 * result_stride,
      virial.data(),
      potential.data());
    GPU_CHECK_KERNEL
  }
  finish();
}

void NEP_Spin::compute(
  const int n,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& spin,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  GPU_Vector<double>& mforce)
{
  if (
    n <= 0 || type.size() != static_cast<size_t>(n) || position.size() != type.size() * 3 ||
    spin.size() != position.size() || mforce.size() != spin.size())
    PRINT_INPUT_ERROR("NEP_Spin input sizes do not match the atom count.");

  const AtomArrays atoms{type, position, potential, force, virial};
  PartitionRequirements requirements{rc, 2};
  const bool single = partition_.num_partitions() == 1;
  if (single && box.is_small_box(requirements.neighbor_radius()))
    requirements = PartitionRequirements::direct();
  Partition::Step step(partition_, n, box, atoms, direction_, requirements);
  if (single) {
    compute_local(0, step.local(0), box, spin, mforce);
  } else {
    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      const auto local = step.local(p);
      auto& data = *data_[p];
      const size_t size = local.atoms.position.size();
      if (data.spin.size() != size)
        data.spin.resize(size);
      if (data.mforce.size() != local.atoms.force.size())
        data.mforce.resize(local.atoms.force.size());
      data.mforce.fill_async(0.0, local.stream);
    }
    auto transfer = step.transfer();
    for (int p = transfer.first(); p >= 0; p = transfer.next(p)) {
      auto& d = transfer.data(p);
      auto& field = data_[p]->spin;
      const int stride = d.type.size();
      double* target = d.device ? d.buffer.data() : field.data();
      scatter_spin<<<(stride - 1) / 128 + 1, 128, 0, d.transfer>>>(
        n, stride, d.layout, step.order(), spin.data(), target);
      GPU_CHECK_KERNEL
      if (d.device) {
        d.wait_local();
        d.send(field.data(), target, field.size() * sizeof(double));
      }
    }

    for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
      compute_local(p, step.local(p), box, data_[p]->spin, data_[p]->mforce);
    }

    for (int p = transfer.first(); p >= 0; p = transfer.next(p)) {
      auto& d = transfer.data(p);
      const auto& field = data_[p]->mforce;
      const int count = d.layout.num_owned();
      const int stride = d.potential.size();
      if (d.device) {
        CHECK(gpuSetDevice(d.device));
        for (size_t k = 0; k < 3; ++k)
          d.receive(d.buffer.data() + k * count, field.data() + k * stride, count * sizeof(double));
        d.wait_local();
      }
      gather_mforce<<<(count - 1) / 128 + 1, 128, 0, d.transfer>>>(
        n,
        d.device ? count : stride,
        d.layout.owned,
        step.order(),
        d.device ? d.buffer.data() : field.data(),
        mforce.data());
      GPU_CHECK_KERNEL
    }
    step.collect();
  }
  save_force_snapshot(force, mforce, potential, virial);
}
