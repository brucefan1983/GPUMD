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
Single-element SW uses the Cartesian moments S = sum w, V = sum w u and
T = sum w u u^T of all neighbors, including those of halo centers. For
each unit bond u, a = T u - c V and b = u dot a give the angular derivative
through a - b u. The radial sum h excludes the self term w (1 - c)^2.
Coordinates and minimum images use double precision. Single-element SW
uses float for the local energy, partial forces and virial contractions.

References:
Frank H. Stillinger and Thomas A. Weber,
    Computer simulation of local order in condensed phases of silicon,
    Phys. Rev. B 31, 5262 (1985).
Yaolong Zhang, Ce Hu and Bin Jiang, J. Phys. Chem. Lett. 10, 4962 (2019).
    Cartesian expansion as in early GPUMD NEP (commit 0e112bf6).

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
#define BLOCK_SIZE_FORCE 64

#define PAIR_EPS_A 0
#define PAIR_B 1
#define PAIR_SIGMA 2
#define PAIR_RC 3
#define PAIR_SIGMA_GAMMA 4
#define PAIR_P 5
#define PAIR_Q 6
#define NUM_PAIR_PARAMS 7

#define TRIPLET_LAMBDA 0
#define TRIPLET_COS0 1
#define NUM_TRIPLET_PARAMS 2

static bool are_params_consistent(const double a, const double b, const double tol = 1.0e-5)
{
  const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
  return std::fabs(a - b) <= tol * scale;
}

SW::SW(FILE* fid, int num_of_types) : Potential("SW")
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

  int ch;
  while ((ch = fgetc(fid)) != '\n' && ch != EOF) {
  }

  const int num_types2 = num_types_ * num_types_;
  const int num_types3 = num_types2 * num_types_;
  std::vector<double> cpu_pair_params(num_types2 * NUM_PAIR_PARAMS, 0.0);
  std::vector<double> cpu_triplet_params(num_types3 * NUM_TRIPLET_PARAMS, 0.0);
  std::vector<int> triplet_loaded(num_types3, 0);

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

  if (num_types_ == 1) {
    single_params_.eps_A = cpu_pair_params[PAIR_EPS_A];
    single_params_.B = cpu_pair_params[PAIR_B];
    single_params_.sigma = cpu_pair_params[PAIR_SIGMA];
    single_params_.rc = cpu_pair_params[PAIR_RC];
    single_params_.sigma_gamma = cpu_pair_params[PAIR_SIGMA_GAMMA];
    single_params_.p = cpu_pair_params[PAIR_P];
    single_params_.q = cpu_pair_params[PAIR_Q];
    single_params_.lambda = cpu_triplet_params[TRIPLET_LAMBDA];
    single_params_.cos0 = cpu_triplet_params[TRIPLET_COS0];
    return;
  }

  pair_params_.resize(num_types2 * NUM_PAIR_PARAMS);
  pair_params_.copy_from_host(cpu_pair_params.data());
  triplet_params_.resize(num_types3 * NUM_TRIPLET_PARAMS);
  triplet_params_.copy_from_host(cpu_triplet_params.data());
}

SW::~SW() = default;

template <typename T>
static __device__ void find_p2_and_f2(
  const T eps_A,
  const T B,
  const T sigma,
  const T rc,
  const T p,
  const T q,
  const T d12,
  const T d12inv,
  T& p2,
  T& f2)
{
  if (eps_A == 0.0f) {
    p2 = 0.0f;
    f2 = 0.0f;
    return;
  }

  const T u = sigma * d12inv;
  T u_p;
  if (p == 4.0f) {
    const T u2 = u * u;
    u_p = u2 * u2;
  } else if (p == 0.0f) {
    u_p = 1.0f;
  } else {
    u_p = pow(u, p);
  }

  T u_q;
  if (q == 0.0f) {
    u_q = 1.0f;
  } else {
    u_q = pow(u, q);
  }

  const T dr = d12 - rc;
  const T exp_factor = eps_A * exp(sigma / dr);
  p2 = exp_factor * (B * u_p - u_q);
  f2 = (-p2 * sigma / (dr * dr) + exp_factor * (q * u_q - p * B * u_p) * d12inv) * d12inv;
}

static __global__ void gpu_find_force_sw_partial(
  const size_t number_of_particles,
  const int num_owned,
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
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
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
      if (n1 >= num_owned && n2 >= num_owned)
        continue;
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

      double f12x = f2 * x12 * 0.5;
      double f12y = f2 * y12 * 0.5;
      double f12z = f2 * z12 * 0.5;
      potential_energy += p2 * 0.5;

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
    if (n1 < num_owned) {
      g_potential[n1] += potential_energy;
    }
  }
}

static __global__ void
#ifndef USE_HIP
__launch_bounds__(BLOCK_SIZE_FORCE, 16)
#endif
  gpu_find_force_sw_moments(
    const size_t num_centers,
    const int num_owned,
    const Box box,
    const SW_Parameters par,
    const int* __restrict__ NN,
    const int* __restrict__ NL,
    const double* __restrict__ g_x,
    const double* __restrict__ g_y,
    const double* __restrict__ g_z,
    double* g_potential,
    float* g_f12x,
    float* g_f12y,
    float* g_f12z)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (static_cast<size_t>(i) >= num_centers) {
    return;
  }
  const int count = NN[i];
  const double xi = LDG(g_x, i);
  const double yi = LDG(g_y, i);
  const double zi = LDG(g_z, i);
  const float rc = par.rc;
  const float sigma_gamma = par.sigma_gamma;
  const float lambda = par.lambda;
  const float c = par.cos0;

  float s = 0.0f;
  float vx = 0.0f, vy = 0.0f, vz = 0.0f;
  float txx = 0.0f, tyy = 0.0f, tzz = 0.0f, txy = 0.0f, txz = 0.0f, tyz = 0.0f;
  int active = 0;
  if (count > 1 && lambda != 0.0f) {
    for (int k = 0; k < count; ++k) {
      const int j = NL[k * num_centers + i];
      float x, y, z;
      apply_mic_and_cast_to_float(
        box, LDG(g_x, j) - xi, LDG(g_y, j) - yi, LDG(g_z, j) - zi, x, y, z);
      const float r = sqrtf(x * x + y * y + z * z);
      if (r >= rc) {
        continue;
      }
      ++active;
      const float rinv = 1.0f / r;
      x *= rinv;
      y *= rinv;
      z *= rinv;
      const float w = expf(sigma_gamma / (r - rc));
      const float wx = w * x;
      const float wy = w * y;
      const float wz = w * z;
      s += w;
      vx += wx;
      vy += wy;
      vz += wz;
      txx += wx * x;
      tyy += wy * y;
      tzz += wz * z;
      txy += wx * y;
      txz += wx * z;
      tyz += wy * z;
    }
  }

  float energy = 0.0f;
  for (int k = 0; k < count; ++k) {
    const size_t index = k * num_centers + i;
    const int j = NL[index];
    if (i >= num_owned && j >= num_owned) {
      continue;
    }
    float x, y, z;
    apply_mic_and_cast_to_float(box, LDG(g_x, j) - xi, LDG(g_y, j) - yi, LDG(g_z, j) - zi, x, y, z);
    const float r = sqrtf(x * x + y * y + z * z);
    if (r >= rc) {
      g_f12x[index] = g_f12y[index] = g_f12z[index] = 0.0f;
      continue;
    }
    const float rinv = 1.0f / r;
    float p2, f2;
    find_p2_and_f2(par.eps_A, par.B, par.sigma, rc, par.p, par.q, r, rinv, p2, f2);
    energy += 0.5f * p2;
    float fx = 0.5f * f2 * x;
    float fy = 0.5f * f2 * y;
    float fz = 0.5f * f2 * z;
    if (active > 1) {
      x *= rinv;
      y *= rinv;
      z *= rinv;
      const float dr = r - rc;
      const float w = expf(sigma_gamma / dr);
      const float ax = txx * x + txy * y + txz * z - c * vx;
      const float ay = txy * x + tyy * y + tyz * z - c * vy;
      const float az = txz * x + tyz * y + tzz * z - c * vz;
      const float b = x * ax + y * ay + z * az;
      const float h = b - c * (x * vx + y * vy + z * vz - c * s) - w * (1.0f - c) * (1.0f - c);
      const float e3 = lambda * w * h;
      energy += 0.5f * e3;
      const float angular = 2.0f * lambda * w * rinv;
      const float radial = -e3 * sigma_gamma / (dr * dr) - angular * b;
      fx += angular * ax + radial * x;
      fy += angular * ay + radial * y;
      fz += angular * az + radial * z;
    }
    g_f12x[index] = fx;
    g_f12y[index] = fy;
    g_f12z[index] = fz;
  }
  if (i < num_owned) {
    g_potential[i] += energy;
  }
}

void SW::compute_forces(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&)
{
  const size_t centers = domain.num_centers;
  const size_t stride = domain.position_stride;
  const int grid_size = (domain.num_centers - 1) / BLOCK_SIZE_FORCE + 1;
  if (num_types_ == 1) {
    single_workspace_.prepare(domain, candidates, rc, false);
    gpu_find_force_sw_moments<<<grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
      centers,
      domain.num_owned,
      domain.box,
      single_params_,
      single_workspace_.NN.data(),
      single_workspace_.NL.data(),
      domain.position,
      domain.position + stride,
      domain.position + 2 * stride,
      domain.potential,
      single_workspace_.f12x.data(),
      single_workspace_.f12y.data(),
      single_workspace_.f12z.data());
    GPU_CHECK_KERNEL
    single_workspace_.sum_forces(domain);
    return;
  }

  workspace_.prepare(domain, candidates, rc, false);
  gpu_find_force_sw_partial<<<grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    centers,
    domain.num_owned,
    domain.box,
    num_types_,
    pair_params_.data(),
    triplet_params_.data(),
    workspace_.NN.data(),
    workspace_.NL.data(),
    domain.type,
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    domain.potential,
    workspace_.f12x.data(),
    workspace_.f12y.data(),
    workspace_.f12z.data());
  GPU_CHECK_KERNEL

  workspace_.sum_forces(domain);
}
