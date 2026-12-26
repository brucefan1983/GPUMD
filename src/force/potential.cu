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
The abstract base class (ABC) for the potential classes.

Major contributors:
  Zheyong Fan: Initial implementation.
  Hekai Bu: Binary search for reverse neighbors in the single-precision force kernel.
------------------------------------------------------------------------------*/

#include "neighbor.cuh"
#include "potential.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#define BLOCK_SIZE_FORCE 64
#include <cstring>
#include <string>

Potential::Potential(const char* name, bool check_skin) : name_(name), check_skin_(check_skin) {}

Potential::~Potential() = default;

void Potential::reset_state()
{
  if (neighbors_)
    neighbors_->invalidate();
}

Candidate_List Force_Input::neighbors(NeighborManager& manager) const
{
  if (
    request && request->list.NN && request->coverage == manager.cutoff() &&
    request->list.num_rows == number_of_atoms)
    return request->list;
  const bool publish = request && !request->list.NN;
  manager.update(
    number_of_atoms,
    box,
    position,
    stream,
    atoms_per_system,
    pending_error,
    publish ? request->cutoff : 0.0);
  auto list = candidate_list(manager, number_of_atoms);
  if (publish) {
    request->list = list;
    request->coverage = std::max(manager.cutoff(), request->cutoff);
  }
  return list;
}

void Potential::compute(const Force_Input& input)
{
  if (!name_)
    PRINT_INPUT_ERROR("Missing full-system potential implementation.");
  const double cutoff = domain_cutoff();
  if (input.box.is_small_box(check_skin_ ? cutoff + NEIGHBOR_SKIN : cutoff)) {
    PRINT_INPUT_ERROR((std::string("Cannot use small box for ") + name_ + ".").c_str());
  }
  const int n = input.number_of_atoms;
  if (!neighbors_)
    neighbors_ = std::make_unique<NeighborManager>();
  if (neighbors_->get_candidate_stride() != static_cast<size_t>(n)) {
    neighbors_->initialize_auto(cutoff, n);
  }
  neighbors_->check_cutoff(cutoff);
  compute_domain(input.domain(), input.neighbors(*neighbors_), {input.group, input.temperature});
}

void Potential::compute_domain(
  const Force_Domain& domain, const Candidate_List& candidates, const Force_Context& context)
{
  if (!(domain_cutoff() > 0.0))
    PRINT_INPUT_ERROR("This potential requires a full system.");
  if (!domain.num_owned)
    return;
  if (!valid_force_domain(domain, candidates))
    PRINT_INPUT_ERROR("Invalid force domain or candidate list.");
  compute_forces(domain, candidates, context);
}

void Potential::compute_forces(const Force_Domain&, const Candidate_List&, const Force_Context&)
{
  PRINT_INPUT_ERROR("Missing domain force implementation.");
}

static __global__ void gpu_find_force_many_body(
  const size_t number_of_particles,
  const size_t center_stride,
  const Box box,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const double* __restrict__ g_f12x,
  const double* __restrict__ g_f12y,
  const double* __restrict__ g_f12z,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  double s_fx = 0.0;  // force_x
  double s_fy = 0.0;  // force_y
  double s_fz = 0.0;  // force_z
  double s_sxx = 0.0; // virial_stress_xx
  double s_sxy = 0.0; // virial_stress_xy
  double s_sxz = 0.0; // virial_stress_xz
  double s_syx = 0.0; // virial_stress_yx
  double s_syy = 0.0; // virial_stress_yy
  double s_syz = 0.0; // virial_stress_yz
  double s_szx = 0.0; // virial_stress_zx
  double s_szy = 0.0; // virial_stress_zy
  double s_szz = 0.0; // virial_stress_zz

  if (n1 < number_of_particles) {
    int neighbor_number = g_neighbor_number[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      size_t index = i1 * center_stride + n1;
      int n2 = g_neighbor_list[index];
      if (static_cast<size_t>(n2) >= center_stride) {
        error->record(Neighbor_Error::Missing, n1, n2, 0);
        return;
      }
      int neighbor_number_2 = g_neighbor_number[n2];

      double x12 = g_x[n2] - x1;
      double y12 = g_y[n2] - y1;
      double z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);

      double f12x = g_f12x[index];
      double f12y = g_f12y[index];
      double f12z = g_f12z[index];
      int offset = -1;
      for (int k = 0; k < neighbor_number_2; ++k) {
        if (n1 == g_neighbor_list[n2 + center_stride * k]) {
          offset = k;
          break;
        }
      }
      if (offset < 0) {
        error->record(Neighbor_Error::Missing, n1, n2, 0);
        return;
      }
      index = offset * center_stride + n2;
      double f21x = g_f12x[index];
      double f21y = g_f12y[index];
      double f21z = g_f12z[index];

      // per atom force
      s_fx += f12x - f21x;
      s_fy += f12y - f21y;
      s_fz += f12z - f21z;

      // per-atom virial
      s_sxx += x12 * f21x;
      s_sxy += x12 * f21y;
      s_sxz += x12 * f21z;
      s_syx += y12 * f21x;
      s_syy += y12 * f21y;
      s_syz += y12 * f21z;
      s_szx += z12 * f21x;
      s_szy += z12 * f21y;
      s_szz += z12 * f21z;
    }

    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;

    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * number_of_particles] += s_sxx;
    g_virial[n1 + 1 * number_of_particles] += s_syy;
    g_virial[n1 + 2 * number_of_particles] += s_szz;
    g_virial[n1 + 3 * number_of_particles] += s_sxy;
    g_virial[n1 + 4 * number_of_particles] += s_sxz;
    g_virial[n1 + 5 * number_of_particles] += s_syz;
    g_virial[n1 + 6 * number_of_particles] += s_syx;
    g_virial[n1 + 7 * number_of_particles] += s_szx;
    g_virial[n1 + 8 * number_of_particles] += s_szy;
  }
}

static __global__ void gpu_find_force_many_body(
  const size_t number_of_particles,
  const size_t center_stride,
  const Box box,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const float* __restrict__ g_f12x,
  const float* __restrict__ g_f12y,
  const float* __restrict__ g_f12z,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  float s_fx = 0.0f;  // force_x
  float s_fy = 0.0f;  // force_y
  float s_fz = 0.0f;  // force_z
  float s_sxx = 0.0f; // virial_stress_xx
  float s_sxy = 0.0f; // virial_stress_xy
  float s_sxz = 0.0f; // virial_stress_xz
  float s_syx = 0.0f; // virial_stress_yx
  float s_syy = 0.0f; // virial_stress_yy
  float s_syz = 0.0f; // virial_stress_yz
  float s_szx = 0.0f; // virial_stress_zx
  float s_szy = 0.0f; // virial_stress_zy
  float s_szz = 0.0f; // virial_stress_zz

  if (n1 < number_of_particles) {
    int neighbor_number = g_neighbor_number[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      size_t index = i1 * center_stride + n1;
      int n2 = g_neighbor_list[index];
      const int reverse =
        find_reverse_neighbor(n1, n2, center_stride, g_neighbor_number, g_neighbor_list);
      if (reverse < 0) {
        error->record(Neighbor_Error::Missing, n1, n2, 0);
        return;
      }

      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      apply_mic(box, x12double, y12double, z12double);
      float x12 = float(x12double);
      float y12 = float(y12double);
      float z12 = float(z12double);

      float f12x = g_f12x[index];
      float f12y = g_f12y[index];
      float f12z = g_f12z[index];

      index = reverse * center_stride + n2;
      float f21x = g_f12x[index];
      float f21y = g_f12y[index];
      float f21z = g_f12z[index];

      // per atom force
      s_fx += f12x - f21x;
      s_fy += f12y - f21y;
      s_fz += f12z - f21z;

      // per-atom virial
      s_sxx += x12 * f21x;
      s_syy += y12 * f21y;
      s_szz += z12 * f21z;
      s_sxy += x12 * f21y;
      s_sxz += x12 * f21z;
      s_syx += y12 * f21x;
      s_syz += y12 * f21z;
      s_szx += z12 * f21x;
      s_szy += z12 * f21y;
    }

    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;

    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * number_of_particles] += s_sxx;
    g_virial[n1 + 1 * number_of_particles] += s_syy;
    g_virial[n1 + 2 * number_of_particles] += s_szz;
    g_virial[n1 + 3 * number_of_particles] += s_sxy;
    g_virial[n1 + 4 * number_of_particles] += s_sxz;
    g_virial[n1 + 5 * number_of_particles] += s_syz;
    g_virial[n1 + 6 * number_of_particles] += s_syx;
    g_virial[n1 + 7 * number_of_particles] += s_szx;
    g_virial[n1 + 8 * number_of_particles] += s_szy;
  }
}

template <typename T>
void Potential::find_properties_many_body(
  const Force_Domain& domain,
  const int* NN,
  const int* NL,
  const T* f12x,
  const T* f12y,
  const T* f12z)
{
  const size_t stride = domain.num_owned;
  const int blocks = (domain.num_owned - 1) / BLOCK_SIZE_FORCE + 1;
  gpu_find_force_many_body<<<blocks, BLOCK_SIZE_FORCE, 0, domain.stream>>>(
    stride,
    domain.num_centers,
    domain.box,
    NN,
    NL,
    f12x,
    f12y,
    f12z,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + 2 * domain.position_stride,
    domain.force,
    domain.force + stride,
    domain.force + 2 * stride,
    domain.virial,
    neighbor_error_buffer(domain));
  GPU_CHECK_KERNEL
}

template void Potential::find_properties_many_body(
  const Force_Domain&, const int*, const int*, const double*, const double*, const double*);

template void Potential::find_properties_many_body(
  const Force_Domain&, const int*, const int*, const float*, const float*, const float*);
