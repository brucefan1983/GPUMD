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
This file implements the Stillinger-Weber (SW) potential.
[1] Frank H. Stillinger and Thomas A. Weber,
    Computer simulation of local order in condensed phases of silicon,
    Phys. Rev. B 31, 5262 (1985).

Supports an arbitrary number of atom types using the LAMMPS 14-column entry
format with a GPUMD header line: `sw <num_types> <elem_1> ... <elem_N>`.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "sw.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#define LDG(a, n) __ldg(a + n)
#define BLOCK_SIZE_FORCE 64 // 128 is also good

// Two-body parameter indices (extracted from I-J-J entries)
#define PAIR_EPS_A 0
#define PAIR_B 1
#define PAIR_SIGMA 2
#define PAIR_RC 3
#define PAIR_SIGMA_GAMMA 4
#define PAIR_P 5
#define PAIR_Q 6
#define NUM_PAIR_PARAMS 7

// Three-body parameter indices (extracted from I-J-K entries)
#define TRIPLET_LAMBDA 0
#define TRIPLET_COS0 1
#define NUM_TRIPLET_PARAMS 2

static bool are_params_consistent(const double a, const double b, const double tol = 1.0e-5)
{
  const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
  return std::fabs(a - b) <= tol * scale;
}

SW::SW(FILE* fid, int num_of_types, const int num_atoms)
{
  if (num_of_types < 1) {
    PRINT_INPUT_ERROR("Number of types for SW potential must be >= 1.");
  }

  num_types_ = num_of_types;
  printf("Use SW (%d-element) potential with element(s):", num_types_);

  std::vector<std::string> atom_symbols(num_types_);
  std::unordered_map<std::string, int> symbol_to_type;
  for (int n = 0; n < num_types_; ++n) {
    char atom_symbol[100];
    int count = fscanf(fid, "%99s", atom_symbol);
    PRINT_SCANF_ERROR(count, 1, "Reading error for SW potential.");
    atom_symbols[n] = atom_symbol;
    if (symbol_to_type.find(atom_symbols[n]) != symbol_to_type.end()) {
      PRINT_INPUT_ERROR("Duplicate element symbol in SW potential header.");
    }
    symbol_to_type[atom_symbols[n]] = n;
    printf(" %s", atom_symbol);
  }
  printf("\n");

  // Consume the remainder of the header line
  int ch;
  while ((ch = fgetc(fid)) != '\n' && ch != EOF) {
  }

  const int num_types2 = num_types_ * num_types_;
  const int num_types3 = num_types2 * num_types_;
  std::vector<double> cpu_pair_params(num_types2 * NUM_PAIR_PARAMS, 0.0);
  std::vector<double> cpu_triplet_params(num_types3 * NUM_TRIPLET_PARAMS, 0.0);
  std::vector<int> triplet_loaded(num_types3, 0);

  // Read LAMMPS-style 14-column entries (supporting '#' comments and multi-line entries)
  std::vector<std::string> entry_tokens;
  entry_tokens.reserve(14);
  char line_buf[4096];
  while (fgets(line_buf, sizeof(line_buf), fid) != nullptr) {
    std::string line(line_buf);
    const size_t comment_pos = line.find('#');
    if (comment_pos != std::string::npos) {
      line.erase(comment_pos);
    }

    for (const auto& tok : get_tokens(line)) {
      entry_tokens.push_back(tok);
      if (entry_tokens.size() == 14) {
        auto it1 = symbol_to_type.find(entry_tokens[0]);
        auto it2 = symbol_to_type.find(entry_tokens[1]);
        auto it3 = symbol_to_type.find(entry_tokens[2]);
        if (
          it1 != symbol_to_type.end() && it2 != symbol_to_type.end() &&
          it3 != symbol_to_type.end()) {
          const int t1 = it1->second;
          const int t2 = it2->second;
          const int t3 = it3->second;

          const int ijk = t1 * num_types2 + t2 * num_types_ + t3;
          if (triplet_loaded[ijk]) {
            const std::string msg = "Duplicate SW parameter entry for (" + atom_symbols[t1] + ", " +
                                    atom_symbols[t2] + ", " + atom_symbols[t3] + ").";
            PRINT_INPUT_ERROR(msg.c_str());
          }

          const double epsilon = get_double_from_token(entry_tokens[3], __FILE__, __LINE__);
          const double sigma = get_double_from_token(entry_tokens[4], __FILE__, __LINE__);
          const double a = get_double_from_token(entry_tokens[5], __FILE__, __LINE__);
          const double lambda = get_double_from_token(entry_tokens[6], __FILE__, __LINE__);
          const double gamma = get_double_from_token(entry_tokens[7], __FILE__, __LINE__);
          const double cos0 = get_double_from_token(entry_tokens[8], __FILE__, __LINE__);
          const double A = get_double_from_token(entry_tokens[9], __FILE__, __LINE__);
          const double B = get_double_from_token(entry_tokens[10], __FILE__, __LINE__);
          const double p = get_double_from_token(entry_tokens[11], __FILE__, __LINE__);
          const double q = get_double_from_token(entry_tokens[12], __FILE__, __LINE__);
          const double tol = get_double_from_token(entry_tokens[13], __FILE__, __LINE__);

          if (
            epsilon < 0.0 || sigma < 0.0 || a < 0.0 || lambda < 0.0 || gamma < 0.0 || A < 0.0 ||
            B < 0.0 || p < 0.0 || q < 0.0 || tol < 0.0) {
            PRINT_INPUT_ERROR("Illegal negative parameter in SW potential file.");
          }
          if (cos0 < -1.0 || cos0 > 1.0) {
            PRINT_INPUT_ERROR(
              "Illegal costheta0 parameter in SW potential file (must be in [-1, 1]).");
          }

          cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_LAMBDA] = epsilon * lambda;
          cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_COS0] = cos0;
          triplet_loaded[ijk] = 1;

          // Two-body and radial cutoff parameters come from the I-J-J entry (LAMMPS convention)
          if (t2 == t3) {
            const int ij = t1 * num_types_ + t2;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_EPS_A] = epsilon * A;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_B] = B;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_SIGMA] = sigma;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_RC] = sigma * a;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_SIGMA_GAMMA] = sigma * gamma;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_P] = p;
            cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_Q] = q;
          }
        }
        entry_tokens.clear();
      }
    }
  }

  if (!entry_tokens.empty()) {
    PRINT_INPUT_ERROR("Incomplete parameter entry in SW potential file.");
  }

  for (int t1 = 0; t1 < num_types_; ++t1) {
    for (int t2 = 0; t2 < num_types_; ++t2) {
      for (int t3 = 0; t3 < num_types_; ++t3) {
        const int ijk = t1 * num_types2 + t2 * num_types_ + t3;
        if (!triplet_loaded[ijk]) {
          const std::string msg = "Missing SW parameter entry for (" + atom_symbols[t1] + ", " +
                                  atom_symbols[t2] + ", " + atom_symbols[t3] + ").";
          PRINT_INPUT_ERROR(msg.c_str());
        }
      }
    }
  }

  // Check two-body parameter symmetry between I-J-J and J-I-I
  // (PAIR_SIGMA_GAMMA is only used in three-body terms and excluded from two-body symmetry check)
  for (int t1 = 0; t1 < num_types_; ++t1) {
    for (int t2 = t1 + 1; t2 < num_types_; ++t2) {
      const int ij = t1 * num_types_ + t2;
      const int ji = t2 * num_types_ + t1;
      for (int p = 0; p < NUM_PAIR_PARAMS; ++p) {
        if (p == PAIR_SIGMA_GAMMA) {
          continue;
        }
        if (!are_params_consistent(
              cpu_pair_params[ij * NUM_PAIR_PARAMS + p],
              cpu_pair_params[ji * NUM_PAIR_PARAMS + p])) {
          const std::string msg = "Inconsistent two-body SW parameters between (" +
                                  atom_symbols[t1] + ", " + atom_symbols[t2] + ", " +
                                  atom_symbols[t2] + ") and (" + atom_symbols[t2] + ", " +
                                  atom_symbols[t1] + ", " + atom_symbols[t1] + ").";
          PRINT_INPUT_ERROR(msg.c_str());
        }
      }
    }
  }

  // Check three-body parameter symmetry (epsilon * lambda and cos0) between I-J-K and I-K-J,
  // then symmetrize within tolerance for exact energy, force, and heat-flux consistency
  for (int t1 = 0; t1 < num_types_; ++t1) {
    for (int t2 = 0; t2 < num_types_; ++t2) {
      for (int t3 = t2 + 1; t3 < num_types_; ++t3) {
        const int ijk = t1 * num_types2 + t2 * num_types_ + t3;
        const int ikj = t1 * num_types2 + t3 * num_types_ + t2;
        const double lam_ijk = cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_LAMBDA];
        const double lam_ikj = cpu_triplet_params[ikj * NUM_TRIPLET_PARAMS + TRIPLET_LAMBDA];
        const double cos_ijk = cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_COS0];
        const double cos_ikj = cpu_triplet_params[ikj * NUM_TRIPLET_PARAMS + TRIPLET_COS0];
        if (!are_params_consistent(lam_ijk, lam_ikj) || !are_params_consistent(cos_ijk, cos_ikj)) {
          const std::string msg = "Inconsistent three-body SW parameters between (" +
                                  atom_symbols[t1] + ", " + atom_symbols[t2] + ", " +
                                  atom_symbols[t3] + ") and (" + atom_symbols[t1] + ", " +
                                  atom_symbols[t3] + ", " + atom_symbols[t2] + ").";
          PRINT_INPUT_ERROR(msg.c_str());
        }
        const double lam_avg = 0.5 * (lam_ijk + lam_ikj);
        const double cos_avg = 0.5 * (cos_ijk + cos_ikj);
        cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_LAMBDA] = lam_avg;
        cpu_triplet_params[ikj * NUM_TRIPLET_PARAMS + TRIPLET_LAMBDA] = lam_avg;
        cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_COS0] = cos_avg;
        cpu_triplet_params[ikj * NUM_TRIPLET_PARAMS + TRIPLET_COS0] = cos_avg;
      }
    }
  }

  // Reject gamma == 0 on I-J-J pairs that participate in active three-body terms
  for (int t1 = 0; t1 < num_types_; ++t1) {
    for (int t2 = 0; t2 < num_types_; ++t2) {
      const int ij = t1 * num_types_ + t2;
      const double rc_ij = cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_RC];
      const double sigma_gamma_ij = cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_SIGMA_GAMMA];
      if (rc_ij <= 0.0 || sigma_gamma_ij > 0.0) {
        continue;
      }
      for (int t3 = 0; t3 < num_types_; ++t3) {
        const int ik = t1 * num_types_ + t3;
        const int ijk = t1 * num_types2 + t2 * num_types_ + t3;
        if (
          cpu_pair_params[ik * NUM_PAIR_PARAMS + PAIR_RC] > 0.0 &&
          cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + TRIPLET_LAMBDA] > 0.0) {
          const std::string msg = "SW parameter gamma for (" + atom_symbols[t1] + ", " +
                                  atom_symbols[t2] + ", " + atom_symbols[t2] +
                                  ") must be > 0 when three-body term (" + atom_symbols[t1] + ", " +
                                  atom_symbols[t2] + ", " + atom_symbols[t3] + ") is active.";
          PRINT_INPUT_ERROR(msg.c_str());
        }
      }
    }
  }

  rc = 0.0;
  for (int ij = 0; ij < num_types2; ++ij) {
    const double rc_ij = cpu_pair_params[ij * NUM_PAIR_PARAMS + PAIR_RC];
    if (rc < rc_ij) {
      rc = rc_ij;
    }
  }
  if (rc <= 0.0) {
    PRINT_INPUT_ERROR("Cutoff radius for SW potential must be > 0.");
  }

  neighbor_manager_.initialize_auto(rc, num_atoms);
  NN_.resize(num_atoms);

  pair_params_.resize(num_types2 * NUM_PAIR_PARAMS);
  pair_params_.copy_from_host(cpu_pair_params.data());
  triplet_params_.resize(num_types3 * NUM_TRIPLET_PARAMS);
  triplet_params_.copy_from_host(cpu_triplet_params.data());
}

SW::~SW() = default;

// two-body part of the SW potential: returns p2 = phi_2(d12) and f2 = (1/d12) * d(phi_2)/d(d12)
static __device__ void find_p2_and_f2(
  const double eps_A,
  const double B,
  const double sigma,
  const double rc,
  const double p,
  const double q,
  const double d12,
  const double d12inv,
  double& p2,
  double& f2)
{
  if (eps_A == 0.0) {
    p2 = 0.0;
    f2 = 0.0;
    return;
  }

  const double u = sigma * d12inv;
  double u_p;
  if (p == 4.0) {
    const double u2 = u * u;
    u_p = u2 * u2;
  } else if (p == 0.0) {
    u_p = 1.0;
  } else {
    u_p = pow(u, p);
  }

  double u_q;
  if (q == 0.0) {
    u_q = 1.0;
  } else {
    u_q = pow(u, q);
  }

  const double dr = d12 - rc;
  const double exp_factor = eps_A * exp(sigma / dr);
  p2 = exp_factor * (B * u_p - u_q);
  f2 = (-p2 * sigma / (dr * dr) + exp_factor * (q * u_q - p * B * u_p) * d12inv) * d12inv;
}

// find the partial forces dU_i/dr_ij
static __global__ void gpu_find_force_sw_partial(
  const size_t number_of_particles,
  const Box box,
  const int num_types,
  const double* __restrict__ pair_params,
  const double* __restrict__ triplet_params,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_potential,
  double* g_f12x,
  double* g_f12y,
  double* g_f12z)
{
  const int num_types2 = num_types * num_types;
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x; // particle index
  if (n1 < number_of_particles) {
    const int neighbor_number = g_neighbor_number[n1];
    const int type1 = g_type[n1];
    const double x1 = LDG(g_x, n1);
    const double y1 = LDG(g_y, n1);
    const double z1 = LDG(g_z, n1);
    double potential_energy = 0.0;

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      const size_t index = i1 * number_of_particles + n1;
      const int n2 = g_neighbor_list[index];
      const int type2 = g_type[n2];
      double x12 = g_x[n2] - x1;
      double y12 = g_y[n2] - y1;
      double z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      const double d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);

      const int ij_offset = (type1 * num_types + type2) * NUM_PAIR_PARAMS;
      const double rc12 = LDG(pair_params, ij_offset + PAIR_RC);
      if (d12 >= rc12) {
        g_f12x[index] = 0.0;
        g_f12y[index] = 0.0;
        g_f12z[index] = 0.0;
        continue;
      }

      const double d12inv = 1.0 / d12;
      const double sigma12 = LDG(pair_params, ij_offset + PAIR_SIGMA);
      const double sigma_gamma12 = LDG(pair_params, ij_offset + PAIR_SIGMA_GAMMA);
      const double dr12 = d12 - rc12;
      const double arg12 = sigma_gamma12 / dr12;
      const double tmp = sigma_gamma12 / (dr12 * dr12);

      double p2, f2;
      find_p2_and_f2(
        LDG(pair_params, ij_offset + PAIR_EPS_A),
        LDG(pair_params, ij_offset + PAIR_B),
        sigma12,
        rc12,
        LDG(pair_params, ij_offset + PAIR_P),
        LDG(pair_params, ij_offset + PAIR_Q),
        d12,
        d12inv,
        p2,
        f2);

      // treat the two-body part in the same way as the many-body part
      double f12x = f2 * x12 * 0.5;
      double f12y = f2 * y12 * 0.5;
      double f12z = f2 * z12 * 0.5;
      // accumulate potential energy
      potential_energy += p2 * 0.5;

      // three-body part
      for (int i2 = 0; i2 < neighbor_number; ++i2) {
        const int n3 = g_neighbor_list[n1 + number_of_particles * i2];
        if (n3 == n2) {
          continue;
        }
        const int type3 = g_type[n3];
        const int ijk_offset =
          (type1 * num_types2 + type2 * num_types + type3) * NUM_TRIPLET_PARAMS;
        const double lambda = LDG(triplet_params, ijk_offset + TRIPLET_LAMBDA);
        if (lambda == 0.0) {
          continue;
        }

        double x13 = g_x[n3] - x1;
        double y13 = g_y[n3] - y1;
        double z13 = g_z[n3] - z1;
        apply_mic(box, x13, y13, z13);
        const double d13 = sqrt(x13 * x13 + y13 * y13 + z13 * z13);

        const int ik_offset = (type1 * num_types + type3) * NUM_PAIR_PARAMS;
        const double rc13 = LDG(pair_params, ik_offset + PAIR_RC);
        if (d13 >= rc13) {
          continue;
        }

        const double cos0 = LDG(triplet_params, ijk_offset + TRIPLET_COS0);
        const double sigma_gamma13 = LDG(pair_params, ik_offset + PAIR_SIGMA_GAMMA);
        const double exp123 = exp(arg12 + sigma_gamma13 / (d13 - rc13));
        const double one_over_d12d13 = d12inv / d13;
        const double cos123 = (x12 * x13 + y12 * y13 + z12 * z13) * one_over_d12d13;
        const double cos123_over_d12d12 = cos123 * d12inv * d12inv;
        const double delta_cos = cos123 - cos0;

        const double tmp1 = exp123 * delta_cos * lambda;
        const double tmp2 = tmp * delta_cos * d12inv;

        // accumulate potential energy
        potential_energy += delta_cos * tmp1 * 0.5;

        double cos_d = x13 * one_over_d12d13 - x12 * cos123_over_d12d12;
        f12x += tmp1 * (2.0 * cos_d - tmp2 * x12);

        cos_d = y13 * one_over_d12d13 - y12 * cos123_over_d12d12;
        f12y += tmp1 * (2.0 * cos_d - tmp2 * y12);

        cos_d = z13 * one_over_d12d13 - z12 * cos123_over_d12d12;
        f12z += tmp1 * (2.0 * cos_d - tmp2 * z12);
      }
      g_f12x[index] = f12x;
      g_f12y[index] = f12y;
      g_f12z[index] = f12z;
    }
    g_potential[n1] += potential_energy;
  }
}

// Find force and related quantities for the SW potential (A wrapper)
void SW::compute(
  const int number_of_atoms,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const std::vector<Group>&,
  const float)
{
  if (box.is_small_box(rc + NEIGHBOR_SKIN)) {
    PRINT_INPUT_ERROR("Cannot use small box for SW.");
  }
  const size_t stride = number_of_atoms;
  if (NN_.size() != stride) {
    neighbor_manager_.initialize_auto(rc, number_of_atoms);
    NN_.resize(stride);
  }
  neighbor_manager_.update(number_of_atoms, box, position_per_atom);

  const size_t slots = neighbor_manager_.get_candidate_NL().size();
  if (NL_.size() != slots) {
    NL_.resize(slots);
    f12x_.resize(slots);
    f12y_.resize(slots);
    f12z_.resize(slots);
  }
  neighbor_manager_.find_local_neighbor(number_of_atoms, rc, box, position_per_atom, NN_, NL_);

  // step 1: calculate the partial forces
  const int grid_size = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;
  gpu_find_force_sw_partial<<<grid_size, BLOCK_SIZE_FORCE>>>(
    stride,
    box,
    num_types_,
    pair_params_.data(),
    triplet_params_.data(),
    NN_.data(),
    NL_.data(),
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + stride,
    position_per_atom.data() + 2 * stride,
    potential_per_atom.data(),
    f12x_.data(),
    f12y_.data(),
    f12z_.data());
  GPU_CHECK_KERNEL

  // step 2: calculate force and related quantities
  find_properties_many_body(
    number_of_atoms,
    box,
    NN_.data(),
    NL_.data(),
    f12x_.data(),
    f12y_.data(),
    f12z_.data(),
    position_per_atom,
    force_per_atom,
    virial_per_atom);
}
