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
The double-element version of the Tersoff potential as described in
    [1] J. Tersoff, Modeling solid-state chemistry: Interatomic potentials
        for multicomponent systems, PRB 39, 5566 (1989).

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "tersoff1989.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

#define BLOCK_SIZE_FORCE 64 // 128 is also good

Tersoff1989::Tersoff1989(FILE* fid, int num_of_types, const int num_atoms)
{
  printf("Use Tersoff-1989 (%d-element) potential with element(s):", num_of_types);

  for (int n = 0; n < num_of_types; ++n) {
    char atom_symbol[10];
    int count = fscanf(fid, "%s", atom_symbol);
    PRINT_SCANF_ERROR(count, 1, "Reading error for Tersoff-1989 potential.");
    printf(" %s", atom_symbol);
  }
  printf("\n");

  // first line
  int count;
  double a, b, lambda, mu, beta, n, c, d, h, r1, r2;
  count = fscanf(
    fid,
    "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
    &a,
    &b,
    &lambda,
    &mu,
    &beta,
    &n,
    &c,
    &d,
    &h,
    &r1,
    &r2);
  PRINT_SCANF_ERROR(count, 11, "Reading error for Tersoff-1989 potential.");

  ters0_.a = a;
  ters0_.b = b;
  ters0_.lambda = lambda;
  ters0_.mu = mu;
  ters0_.beta = beta;
  ters0_.n = n;
  ters0_.c = c;
  ters0_.d = d;
  ters0_.h = h;
  ters0_.r1 = r1;
  ters0_.r2 = r2;
  ters0_.c2 = c * c;
  ters0_.d2 = d * d;
  ters0_.one_plus_c2overd2 = 1.0 + ters0_.c2 / ters0_.d2;
  ters0_.pi_factor = PI / (r2 - r1);
  ters0_.minus_half_over_n = -0.5 / n;
  rc = ters0_.r2;

  if (num_of_types == 2) {
    // second line
    count = fscanf(
      fid,
      "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
      &a,
      &b,
      &lambda,
      &mu,
      &beta,
      &n,
      &c,
      &d,
      &h,
      &r1,
      &r2);
    PRINT_SCANF_ERROR(count, 11, "Reading error for Tersoff-1989 potential.");

    ters1_.a = a;
    ters1_.b = b;
    ters1_.lambda = lambda;
    ters1_.mu = mu;
    ters1_.beta = beta;
    ters1_.n = n;
    ters1_.c = c;
    ters1_.d = d;
    ters1_.h = h;
    ters1_.r1 = r1;
    ters1_.r2 = r2;
    ters1_.c2 = c * c;
    ters1_.d2 = d * d;
    ters1_.one_plus_c2overd2 = 1.0 + ters1_.c2 / ters1_.d2;
    ters1_.pi_factor = PI / (r2 - r1);
    ters1_.minus_half_over_n = -0.5 / n;

    // third line
    double chi;
    count = fscanf(fid, "%lf", &chi);
    PRINT_SCANF_ERROR(count, 1, "Reading error for Tersoff-1989 potential.");

    // mixing type 0 and type 1
    ters2_.a = sqrt(ters0_.a * ters1_.a);
    ters2_.b = sqrt(ters0_.b * ters1_.b);
    ters2_.b *= chi;
    ters2_.lambda = 0.5 * (ters0_.lambda + ters1_.lambda);
    ters2_.mu = 0.5 * (ters0_.mu + ters1_.mu);
    ters2_.beta = 0.0; // not used
    ters2_.n = 0.0;    // not used
    ters2_.c2 = 0.0;   // not used
    ters2_.d2 = 0.0;   // not used
    ters2_.h = 0.0;    // not used
    ters2_.r1 = sqrt(ters0_.r1 * ters1_.r1);
    ters2_.r2 = sqrt(ters0_.r2 * ters1_.r2);
    ters2_.one_plus_c2overd2 = 0.0; // not used
    ters2_.pi_factor = PI / (ters2_.r2 - ters2_.r1);
    ters2_.minus_half_over_n = 0.0; // not used

    // force cutoff
    rc = (ters0_.r2 > ters1_.r2) ? ters0_.r2 : ters1_.r2;
  }

  neighbor_manager_.initialize_auto(rc, num_atoms);
  tersoff_data_.NN.resize(num_atoms);
}

Tersoff1989::~Tersoff1989() = default;

static __device__ void find_fr_and_frp(
  int type1,
  int type2,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  const Tersoff1989_Parameters& ters2,
  double d12,
  double& fr,
  double& frp)
{
  if (type1 == 0 && type2 == 0) {
    fr = ters0.a * exp(-ters0.lambda * d12);
    frp = -ters0.lambda * fr;
  } else if (type1 == 1 && type2 == 1) {
    fr = ters1.a * exp(-ters1.lambda * d12);
    frp = -ters1.lambda * fr;
  } else {
    fr = ters2.a * exp(-ters2.lambda * d12);
    frp = -ters2.lambda * fr;
  }
}

static __device__ void find_fa_and_fap(
  int type1,
  int type2,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  const Tersoff1989_Parameters& ters2,
  double d12,
  double& fa,
  double& fap)
{
  if (type1 == 0 && type2 == 0) {
    fa = ters0.b * exp(-ters0.mu * d12);
    fap = -ters0.mu * fa;
  } else if (type1 == 1 && type2 == 1) {
    fa = ters1.b * exp(-ters1.mu * d12);
    fap = -ters1.mu * fa;
  } else {
    fa = ters2.b * exp(-ters2.mu * d12);
    fap = -ters2.mu * fa;
  }
}

static __device__ void find_fa(
  int type1,
  int type2,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  const Tersoff1989_Parameters& ters2,
  double d12,
  double& fa)
{
  if (type1 == 0 && type2 == 0) {
    fa = ters0.b * exp(-ters0.mu * d12);
  } else if (type1 == 1 && type2 == 1) {
    fa = ters1.b * exp(-ters1.mu * d12);
  } else {
    fa = ters2.b * exp(-ters2.mu * d12);
  }
}

static __device__ void find_fc_and_fcp(
  int type1,
  int type2,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  const Tersoff1989_Parameters& ters2,
  double d12,
  double& fc,
  double& fcp)
{
  if (type1 == 0 && type2 == 0) {
    if (d12 < ters0.r1) {
      fc = 1.0;
      fcp = 0.0;
    } else if (d12 < ters0.r2) {
      fc = cos(ters0.pi_factor * (d12 - ters0.r1)) * 0.5 + 0.5;
      fcp = -sin(ters0.pi_factor * (d12 - ters0.r1)) * ters0.pi_factor * 0.5;
    } else {
      fc = 0.0;
      fcp = 0.0;
    }
  } else if (type1 == 1 && type2 == 1) {
    if (d12 < ters1.r1) {
      fc = 1.0;
      fcp = 0.0;
    } else if (d12 < ters1.r2) {
      fc = cos(ters1.pi_factor * (d12 - ters1.r1)) * 0.5 + 0.5;
      fcp = -sin(ters1.pi_factor * (d12 - ters1.r1)) * ters1.pi_factor * 0.5;
    } else {
      fc = 0.0;
      fcp = 0.0;
    }
  } else {
    if (d12 < ters2.r1) {
      fc = 1.0;
      fcp = 0.0;
    } else if (d12 < ters2.r2) {
      fc = cos(ters2.pi_factor * (d12 - ters2.r1)) * 0.5 + 0.5;
      fcp = -sin(ters2.pi_factor * (d12 - ters2.r1)) * ters2.pi_factor * 0.5;
    } else {
      fc = 0.0;
      fcp = 0.0;
    }
  }
}

static __device__ void find_fc(
  int type1,
  int type2,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  const Tersoff1989_Parameters& ters2,
  double d12,
  double& fc)
{
  if (type1 == 0 && type2 == 0) {
    if (d12 < ters0.r1) {
      fc = 1.0;
    } else if (d12 < ters0.r2) {
      fc = cos(ters0.pi_factor * (d12 - ters0.r1)) * 0.5 + 0.5;
    } else {
      fc = 0.0;
    }
  } else if (type1 == 1 && type2 == 1) {
    if (d12 < ters1.r1) {
      fc = 1.0;
    } else if (d12 < ters1.r2) {
      fc = cos(ters1.pi_factor * (d12 - ters1.r1)) * 0.5 + 0.5;
    } else {
      fc = 0.0;
    }
  } else {
    if (d12 < ters2.r1) {
      fc = 1.0;
    } else if (d12 < ters2.r2) {
      fc = cos(ters2.pi_factor * (d12 - ters2.r1)) * 0.5 + 0.5;
    } else {
      fc = 0.0;
    }
  }
}

static __device__ void find_g_and_gp(
  int type1,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  double cos,
  double& g,
  double& gp)
{
  if (type1 == 0) {
    double temp = ters0.d2 + (cos - ters0.h) * (cos - ters0.h);
    g = ters0.one_plus_c2overd2 - ters0.c2 / temp;
    gp = 2.0 * ters0.c2 * (cos - ters0.h) / (temp * temp);
  } else {
    double temp = ters1.d2 + (cos - ters1.h) * (cos - ters1.h);
    g = ters1.one_plus_c2overd2 - ters1.c2 / temp;
    gp = 2.0 * ters1.c2 * (cos - ters1.h) / (temp * temp);
  }
}

static __device__ void find_g(
  int type1,
  const Tersoff1989_Parameters& ters0,
  const Tersoff1989_Parameters& ters1,
  double cos,
  double& g)
{
  if (type1 == 0) {
    double temp = ters0.d2 + (cos - ters0.h) * (cos - ters0.h);
    g = ters0.one_plus_c2overd2 - ters0.c2 / temp;
  } else {
    double temp = ters1.d2 + (cos - ters1.h) * (cos - ters1.h);
    g = ters1.one_plus_c2overd2 - ters1.c2 / temp;
  }
}

// step 1: pre-compute all the bond-order functions and their derivatives
static __global__ void find_force_tersoff_step1(
  const size_t number_of_particles,
  const Box box,
  const Tersoff1989_Parameters ters0,
  const Tersoff1989_Parameters ters1,
  const Tersoff1989_Parameters ters2,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_b,
  double* g_bp)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < number_of_particles) {
    int neighbor_number = g_neighbor_number[n1];
    int type1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int n2 = g_neighbor_list[n1 + number_of_particles * i1];
      double x12 = g_x[n2] - x1;
      double y12 = g_y[n2] - y1;
      double z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      double d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      double zeta = 0.0;
      for (int i2 = 0; i2 < neighbor_number; ++i2) {
        int n3 = g_neighbor_list[n1 + number_of_particles * i2];
        if (n3 == n2) {
          continue;
        } // ensure that n3 != n2
        int type3 = g_type[n3];
        double x13 = g_x[n3] - x1;
        double y13 = g_y[n3] - y1;
        double z13 = g_z[n3] - z1;
        apply_mic(box, x13, y13, z13);
        double d13 = sqrt(x13 * x13 + y13 * y13 + z13 * z13);
        double cos123 = (x12 * x13 + y12 * y13 + z12 * z13) / (d12 * d13);
        double fc13, g123;
        find_fc(type1, type3, ters0, ters1, ters2, d13, fc13);
        find_g(type1, ters0, ters1, cos123, g123);
        zeta += fc13 * g123;
      }
      double bzn, b12;
      if (type1 == 0) {
        bzn = pow(ters0.beta * zeta, ters0.n);
        b12 = pow(1.0 + bzn, ters0.minus_half_over_n);
      } else {
        bzn = pow(ters1.beta * zeta, ters1.n);
        b12 = pow(1.0 + bzn, ters1.minus_half_over_n);
      }
      if (zeta < 1.0e-16) // avoid division by 0
      {
        g_b[i1 * number_of_particles + n1] = 1.0;
        g_bp[i1 * number_of_particles + n1] = 0.0;
      } else {
        g_b[i1 * number_of_particles + n1] = b12;
        g_bp[i1 * number_of_particles + n1] = -b12 * bzn * 0.5 / ((1.0 + bzn) * zeta);
      }
    }
  }
}

// step 2: calculate all the partial forces dU_i/dr_ij
static __global__ void find_force_tersoff_step2(
  const size_t number_of_particles,
  const Box box,
  const Tersoff1989_Parameters ters0,
  const Tersoff1989_Parameters ters1,
  const Tersoff1989_Parameters ters2,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const int* g_type,
  const double* __restrict__ g_b,
  const double* __restrict__ g_bp,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_potential,
  double* g_f12x,
  double* g_f12y,
  double* g_f12z)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < number_of_particles) {
    int neighbor_number = g_neighbor_number[n1];
    int type1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    double potential_energy = 0.0;

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      const size_t index = i1 * number_of_particles + n1;
      int n2 = g_neighbor_list[index];
      int type2 = g_type[n2];

      double x12 = g_x[n2] - x1;
      double y12 = g_y[n2] - y1;
      double z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      double d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      double d12inv = 1.0 / d12;
      double fc12, fcp12, fa12, fap12, fr12, frp12;
      find_fc_and_fcp(type1, type2, ters0, ters1, ters2, d12, fc12, fcp12);
      find_fa_and_fap(type1, type2, ters0, ters1, ters2, d12, fa12, fap12);
      find_fr_and_frp(type1, type2, ters0, ters1, ters2, d12, fr12, frp12);

      // (i,j) part
      double b12 = g_b[index];
      double factor3 = (fcp12 * (fr12 - b12 * fa12) + fc12 * (frp12 - b12 * fap12)) * d12inv;
      double f12x = x12 * factor3 * 0.5;
      double f12y = y12 * factor3 * 0.5;
      double f12z = z12 * factor3 * 0.5;

      // accumulate potential energy
      potential_energy += fc12 * (fr12 - b12 * fa12) * 0.5;

      // (i,j,k) part
      double bp12 = g_bp[index];
      for (int i2 = 0; i2 < neighbor_number; ++i2) {
        const size_t index_2 = n1 + number_of_particles * i2;
        int n3 = g_neighbor_list[index_2];
        if (n3 == n2) {
          continue;
        }
        int type3 = g_type[n3];
        double x13 = g_x[n3] - x1;
        double y13 = g_y[n3] - y1;
        double z13 = g_z[n3] - z1;
        apply_mic(box, x13, y13, z13);
        double d13 = sqrt(x13 * x13 + y13 * y13 + z13 * z13);
        double fc13, fa13;
        find_fc(type1, type3, ters0, ters1, ters2, d13, fc13);
        find_fa(type1, type3, ters0, ters1, ters2, d13, fa13);

        double bp13 = g_bp[index_2];
        double one_over_d12d13 = 1.0 / (d12 * d13);
        double cos123 = (x12 * x13 + y12 * y13 + z12 * z13) * one_over_d12d13;
        double cos123_over_d12d12 = cos123 * d12inv * d12inv;
        double g123, gp123;
        find_g_and_gp(type1, ters0, ters1, cos123, g123, gp123);

        double temp123a = (-bp12 * fc12 * fa12 * fc13 - bp13 * fc13 * fa13 * fc12) * gp123;
        double temp123b = -bp13 * fc13 * fa13 * fcp12 * g123 * d12inv;
        double cos_d = x13 * one_over_d12d13 - x12 * cos123_over_d12d12;
        f12x += (x12 * temp123b + temp123a * cos_d) * 0.5;
        cos_d = y13 * one_over_d12d13 - y12 * cos123_over_d12d12;
        f12y += (y12 * temp123b + temp123a * cos_d) * 0.5;
        cos_d = z13 * one_over_d12d13 - z12 * cos123_over_d12d12;
        f12z += (z12 * temp123b + temp123a * cos_d) * 0.5;
      }
      g_f12x[index] = f12x;
      g_f12y[index] = f12y;
      g_f12z[index] = f12z;
    }
    g_potential[n1] += potential_energy;
  }
}

// Wrapper of force evaluation for the Tersoff potential
void Tersoff1989::compute(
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
    PRINT_INPUT_ERROR("Cannot use small box for Tersoff1989.");
  }
  const size_t stride = number_of_atoms;
  if (tersoff_data_.NN.size() != stride) {
    neighbor_manager_.initialize_auto(rc, number_of_atoms);
    tersoff_data_.NN.resize(stride);
  }
  neighbor_manager_.update(number_of_atoms, box, position_per_atom);

  const size_t slots = neighbor_manager_.get_candidate_NL().size();
  if (tersoff_data_.NL.size() != slots) {
    tersoff_data_.NL.resize(slots);
    tersoff_data_.b.resize(slots);
    tersoff_data_.bp.resize(slots);
    tersoff_data_.f12x.resize(slots);
    tersoff_data_.f12y.resize(slots);
    tersoff_data_.f12z.resize(slots);
  }
  neighbor_manager_.find_local_neighbor(
    number_of_atoms, rc, box, position_per_atom, tersoff_data_.NN, tersoff_data_.NL);

  // pre-compute the bond order functions and their derivatives
  const int grid_size = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;
  find_force_tersoff_step1<<<grid_size, BLOCK_SIZE_FORCE>>>(
    stride,
    box,
    ters0_,
    ters1_,
    ters2_,
    tersoff_data_.NN.data(),
    tersoff_data_.NL.data(),
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + stride,
    position_per_atom.data() + 2 * stride,
    tersoff_data_.b.data(),
    tersoff_data_.bp.data());
  GPU_CHECK_KERNEL

  // pre-compute the partial forces
  find_force_tersoff_step2<<<grid_size, BLOCK_SIZE_FORCE>>>(
    stride,
    box,
    ters0_,
    ters1_,
    ters2_,
    tersoff_data_.NN.data(),
    tersoff_data_.NL.data(),
    type.data(),
    tersoff_data_.b.data(),
    tersoff_data_.bp.data(),
    position_per_atom.data(),
    position_per_atom.data() + stride,
    position_per_atom.data() + 2 * stride,
    potential_per_atom.data(),
    tersoff_data_.f12x.data(),
    tersoff_data_.f12y.data(),
    tersoff_data_.f12z.data());
  GPU_CHECK_KERNEL

  // the final step: calculate force and related quantities
  find_properties_many_body(
    number_of_atoms,
    box,
    tersoff_data_.NN.data(),
    tersoff_data_.NL.data(),
    tersoff_data_.f12x.data(),
    tersoff_data_.f12y.data(),
    tersoff_data_.f12z.data(),
    position_per_atom,
    force_per_atom,
    virial_per_atom);
}
