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
References:
[1] Frank H. Stillinger and Thomas A. Weber,
    Computer simulation of local order in condensed phases of silicon,
    Phys. Rev. B 31, 5262 (1985).

[2] Shibu Saw, Niels L. Ellegaard, Walter Kob, and Srikanth Sastry,
    Computer simulation study of the phase behavior and structural relaxation
    in a gel-former modeled by three-body interactions,
    J. Chem. Phys. 134, 164506 (2011), Appendix.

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

#define BLOCK_SIZE_FORCE 64

#define PAIR_EPS_A 0
#define PAIR_B 1
#define PAIR_SIGMA 2
#define PAIR_RC 3
#define PAIR_SIGMA_GAMMA 4
#define PAIR_P 5
#define PAIR_Q 6
static constexpr int NUM_PAIR_PARAMS = SW_Parameters::num_pair_params;

#define TRIPLET_LAMBDA 0
#define TRIPLET_COS0 1
static constexpr int NUM_TRIPLET_PARAMS = SW_Parameters::num_triplet_params;

static bool are_params_consistent(const double a, const double b, const double tol = 1.0e-5)
{
  const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
  return std::fabs(a - b) <= tol * scale;
}

SW::SW(FILE* fid, int num_of_types) : Potential("SW")
{
  if (num_of_types < 1 || num_of_types > SW_Parameters::max_types) {
    PRINT_INPUT_ERROR("SW requires 1 to 3 elements.");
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

  for (int ij = 0; ij < num_types2; ++ij) {
    for (int p = 0; p < NUM_PAIR_PARAMS; ++p) {
      params_.pair[ij][p] = cpu_pair_params[ij * NUM_PAIR_PARAMS + p];
      if (!std::isfinite(params_.pair[ij][p]))
        PRINT_INPUT_ERROR("SW pair parameter out of range.");
    }
  }
  for (int ijk = 0; ijk < num_types3; ++ijk) {
    for (int p = 0; p < NUM_TRIPLET_PARAMS; ++p) {
      params_.triplet[ijk][p] = cpu_triplet_params[ijk * NUM_TRIPLET_PARAMS + p];
      if (!std::isfinite(params_.triplet[ijk][p]))
        PRINT_INPUT_ERROR("SW triplet parameter out of range.");
    }
  }
}

SW::~SW() = default;

static __device__ void find_p2_and_f2(
  const float eps_A,
  const float B,
  const float sigma,
  const float rc,
  const float p,
  const float q,
  const float d12,
  const float d12inv,
  float& p2,
  float& f2)
{
  if (eps_A == 0.0f) {
    p2 = 0.0f;
    f2 = 0.0f;
    return;
  }

  const float u = sigma * d12inv;
  float u_p;
  if (p == 4.0f) {
    const float u2 = u * u;
    u_p = u2 * u2;
  } else if (p == 0.0f) {
    u_p = 1.0f;
  } else {
    u_p = powf(u, p);
  }

  float u_q;
  if (q == 0.0f) {
    u_q = 1.0f;
  } else {
    u_q = powf(u, q);
  }

  const float dr = d12 - rc;
  const float exp_factor = eps_A * expf(sigma / dr);
  p2 = exp_factor * (B * u_p - u_q);
  f2 = (-p2 * sigma / (dr * dr) + exp_factor * (q * u_q - p * B * u_p) * d12inv) * d12inv;
}

template <int M>
static __device__ void contract_moment(float (&v)[M], const float (&weights)[M][M])
{
  float result[M] = {};
  for (int j = 0; j < M; ++j)
    for (int k = 0; k < M; ++k)
      result[j] += weights[j][k] * v[k];
  for (int j = 0; j < M; ++j)
    v[j] = result[j];
}

template <int M>
static __device__ float select_moment(const float (&v)[M], int J)
{
  float value = v[0];
#pragma unroll
  for (int t = 1; t < M; ++t)
    if (t == J)
      value = v[t];
  return value;
}

template <int M>
static __global__ void gpu_find_force_sw_moments(
  const int num_centers,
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
  float* g_f12z,
  const int* __restrict__ type)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_centers) {
    return;
  }
  const int count = NN[i];
  const size_t end = static_cast<size_t>(num_centers) * count;
  const double xi = g_x[i];
  const double yi = g_y[i];
  const double zi = g_z[i];
  const int I = M == 1 ? 0 : type[i];
  const float lambda = M == 1 ? par.triplet[0][TRIPLET_LAMBDA] : 1.0f;
  const float c = M == 1 ? par.triplet[0][TRIPLET_COS0] : 1.0f;

  float s[M] = {}, vx[M] = {}, vy[M] = {}, vz[M] = {};
  float xx[M] = {}, yy[M] = {}, zz[M] = {}, xy[M] = {}, xz[M] = {}, yz[M] = {};
  int active[M] = {};
  if (count > 1 && lambda != 0.0f) {
    for (size_t index = i; index < end; index += num_centers) {
      const int j = NL[index];
      const int K = M == 1 ? 0 : type[j];
      const float* p = par.pair[I * M + K];
      float x, y, z;
      apply_mic_and_cast_to_float(box, g_x[j] - xi, g_y[j] - yi, g_z[j] - zi, x, y, z);
      const float r = sqrtf(fmaf(z, z, fmaf(y, y, x * x)));
      if (r >= p[PAIR_RC])
        continue;
      const float rinv = 1.0f / r;
      x *= rinv;
      y *= rinv;
      z *= rinv;
      const float w = expf(p[PAIR_SIGMA_GAMMA] / (r - p[PAIR_RC]));
      const float wx = w * x;
      const float wy = w * y;
      const float wz = w * z;
#pragma unroll
      for (int t = 0; t < M; ++t) {
        if (t == K) {
          active[t] += (M == 1 || w > 0.0f);
          s[t] += w;
          vx[t] += wx;
          vy[t] += wy;
          vz[t] += wz;
          xx[t] += wx * x;
          yy[t] += wy * y;
          zz[t] += wz * z;
          xy[t] += wx * y;
          xz[t] += wx * z;
          yz[t] += wy * z;
        }
      }
    }
  }

  float self[M] = {};
  if (M > 1) {
    float strength[M][M], lc[M][M], lc2[M][M];
    for (int J = 0; J < M; ++J) {
      for (int K = 0; K < M; ++K) {
        const float* angle = par.triplet[(I * M + J) * M + K];
        strength[J][K] = J == K && active[K] < 2 ? 0.0f : angle[TRIPLET_LAMBDA];
        lc[J][K] = strength[J][K] * angle[TRIPLET_COS0];
        lc2[J][K] = lc[J][K] * angle[TRIPLET_COS0];
        if (J == K)
          self[J] = strength[J][K] * (1.0f - angle[TRIPLET_COS0]) * (1.0f - angle[TRIPLET_COS0]);
      }
    }
    contract_moment(s, lc2);
    contract_moment(vx, lc);
    contract_moment(vy, lc);
    contract_moment(vz, lc);
    contract_moment(xx, strength);
    contract_moment(yy, strength);
    contract_moment(zz, strength);
    contract_moment(xy, strength);
    contract_moment(xz, strength);
    contract_moment(yz, strength);
  }

  float energy = 0.0f;
  for (size_t index = i; index < end; index += num_centers) {
    const int j = NL[index];
    if (i >= num_owned && j >= num_owned)
      continue;
    const int J = M == 1 ? 0 : type[j];
    const float* p = par.pair[I * M + J];
    float x, y, z;
    apply_mic_and_cast_to_float(box, g_x[j] - xi, g_y[j] - yi, g_z[j] - zi, x, y, z);
    const float r = sqrtf(fmaf(z, z, fmaf(y, y, x * x)));
    if (r >= p[PAIR_RC]) {
      g_f12x[index] = g_f12y[index] = g_f12z[index] = 0.0f;
      continue;
    }
    const float rinv = 1.0f / r;
    float p2, f2;
    find_p2_and_f2(
      p[PAIR_EPS_A], p[PAIR_B], p[PAIR_SIGMA], p[PAIR_RC], p[PAIR_P], p[PAIR_Q], r, rinv, p2, f2);
    energy += 0.5f * p2;
    float fx = 0.5f * f2 * x;
    float fy = 0.5f * f2 * y;
    float fz = 0.5f * f2 * z;
    if (M > 1 || active[0] > 1) {
      const float d = select_moment(self, J);
      const float sx = select_moment(vx, J);
      const float sy = select_moment(vy, J);
      const float sz = select_moment(vz, J);
      x *= rinv;
      y *= rinv;
      z *= rinv;
      const float dr = r - p[PAIR_RC];
      const float w = expf(p[PAIR_SIGMA_GAMMA] / dr);
      const float ax =
        select_moment(xx, J) * x + select_moment(xy, J) * y + select_moment(xz, J) * z - c * sx;
      const float ay =
        select_moment(xy, J) * x + select_moment(yy, J) * y + select_moment(yz, J) * z - c * sy;
      const float az =
        select_moment(xz, J) * x + select_moment(yz, J) * y + select_moment(zz, J) * z - c * sz;
      const float b = x * ax + y * ay + z * az;
      const float diag = M == 1 ? w * (1.0f - c) * (1.0f - c) : w * d;
      const float h = b - c * (x * sx + y * sy + z * sz - c * select_moment(s, J)) - diag;
      const float e3 = lambda * w * h;
      energy += 0.5f * e3;
      const float angular = 2.0f * lambda * w * rinv;
      const float radial = -e3 * p[PAIR_SIGMA_GAMMA] / (dr * dr) - angular * b;
      fx += angular * ax + radial * x;
      fy += angular * ay + radial * y;
      fz += angular * az + radial * z;
    }
    g_f12x[index] = fx;
    g_f12y[index] = fy;
    g_f12z[index] = fz;
  }
  if (i < num_owned)
    g_potential[i] += energy;
}

template <int M>
static void launch_sw(
  const Force_Domain& domain, const SW_Parameters& par, Typed_Angular_Workspace<float>& workspace)
{
  const int centers = domain.num_centers;
  const size_t stride = domain.position_stride;
  const int grid_size = (centers - 1) / BLOCK_SIZE_FORCE + 1;
  gpu_find_force_sw_moments<M><<<grid_size, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    centers,
    domain.num_owned,
    domain.box,
    par,
    workspace.NN.data(),
    workspace.NL.data(),
    domain.position,
    domain.position + stride,
    domain.position + 2 * stride,
    domain.potential,
    workspace.f12x.data(),
    workspace.f12y.data(),
    workspace.f12z.data(),
    domain.type);
  GPU_CHECK_KERNEL
}

void SW::compute_forces(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context&)
{
  workspace_.prepare(domain, candidates, rc, false);
  if (num_types_ == 1)
    launch_sw<1>(domain, params_, workspace_);
  else if (num_types_ == 2)
    launch_sw<2>(domain, params_, workspace_);
  else
    launch_sw<3>(domain, params_, workspace_);
  workspace_.sum_forces(domain);
}
