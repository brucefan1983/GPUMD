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
Force evaluation of the replicas on one GPU, see replica_force.cuh.

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/single_potential.cuh"
#include "replica_force.cuh"
#include "replica_nep.cuh"
#include "replica_nep_charge.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

namespace
{

// Wraps atoms into the box. Coordinates are rewritten only when an atom is wrapped:
// the x -> s -> x round trip is not exact, so rewriting every atom would perturb
// positions in the last bit at each extra evaluation (e.g. after a resume).
__device__ bool wrap_replica_axis(double& s, int periodic)
{
  if (periodic != 1 || !(s < 0.0 || s > 1.0))
    return false;
  s += s < 0.0 ? 1.0 : -1.0;
  return true;
}

__global__ void gpu_prepare_replica_force(
  int count, Box box, double* x, double* force, double* potential, double* virial)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= count)
    return;
  double* y = x + count;
  double* z = y + count;
  double sx = box.cpu_h[9] * x[n] + box.cpu_h[10] * y[n] + box.cpu_h[11] * z[n];
  double sy = box.cpu_h[12] * x[n] + box.cpu_h[13] * y[n] + box.cpu_h[14] * z[n];
  double sz = box.cpu_h[15] * x[n] + box.cpu_h[16] * y[n] + box.cpu_h[17] * z[n];
  const bool wrapped_x = wrap_replica_axis(sx, box.pbc_x);
  const bool wrapped_y = wrap_replica_axis(sy, box.pbc_y);
  const bool wrapped_z = wrap_replica_axis(sz, box.pbc_z);
  if (wrapped_x || wrapped_y || wrapped_z) {
    x[n] = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
    y[n] = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
    z[n] = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
  }
  potential[n] = 0.0;
  for (int d = 0; d < 3; ++d)
    force[n + d * count] = 0.0;
  for (int d = 0; d < 9; ++d)
    virial[n + static_cast<size_t>(d) * count] = 0.0;
}

} // namespace

void prepare_replica_force(const Force_Domain& domain, double* position)
{
  const int n = domain.num_owned;
  gpu_prepare_replica_force<<<(n - 1) / 128 + 1, 128, 0, domain.stream>>>(
    n, domain.box, position, domain.force, domain.potential, domain.virial);
  GPU_CHECK_KERNEL
}

Replica_Force::Replica_Force() = default;

Replica_Force::~Replica_Force() = default;

void Replica_Force::initialize(
  const std::string& potential_file,
  const Box& box,
  const int number_of_atoms,
  const RunInput& run_input,
  const bool verbose)
{
  if (energy_nep_ || charge_nep_)
    PRINT_INPUT_ERROR("Replica dynamics supports exactly one potential.\n");
  if (is_nep_charge_potential(potential_file)) {
    if (!box.pbc_x || !box.pbc_y || !box.pbc_z)
      PRINT_INPUT_ERROR("qNEP replica dynamics requires periodic boundaries.\n");
    charge_nep_ = std::make_unique<NEP_Charge_Replica>(
      potential_file.c_str(), number_of_atoms, run_input, verbose);
    return;
  }
  energy_nep_ = std::make_unique<NEP_Replica>(potential_file.c_str(), number_of_atoms, verbose);
}

void Replica_Force::clear()
{
  charge_nep_.reset();
  energy_nep_.reset();
}

void Replica_Force::prepare_stream(const gpuStream_t stream)
{
  if ((!energy_nep_ && !charge_nep_) || stream == nullptr)
    PRINT_INPUT_ERROR("Replica force evaluation requires a potential and a GPU stream.\n");
  if (energy_nep_)
    energy_nep_->prepare_stream(stream);
  else
    charge_nep_->prepare_stream(stream);
}

void Replica_Force::compute(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const gpuStream_t stream)
{
  if ((!energy_nep_ && !charge_nep_) || stream == nullptr)
    PRINT_INPUT_ERROR("Replica force evaluation requires a potential and a GPU stream.\n");
  Box stream_box = box;
  check_force_array_sizes(
    number_of_atoms, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  const auto domain = make_force_domain(
    number_of_atoms,
    number_of_atoms,
    number_of_atoms,
    stream_box,
    type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    stream);
  prepare_replica_force(domain, position_per_atom.data());
  if (energy_nep_)
    energy_nep_->compute(domain);
  else
    charge_nep_->compute(domain);
}
