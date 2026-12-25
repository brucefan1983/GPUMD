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

/*
Spin step implementation.

Major contributors:
  Chengbing Chen: Initial implementation.
*/

#include "glsd.cuh"
#include "integrator.cuh"
#include "spin_ensemble.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>

namespace
{
__global__ void
midpoint_position(int n, Box box, const double* start, const double* endpoint, double* midpoint)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double r[3], s[3];
  for (int d = 0; d < 3; ++d)
    r[d] = 0.5 * (start[d * n + i] + endpoint[d * n + i]);
  for (int d = 0; d < 3; ++d)
    s[d] =
      box.cpu_h[9 + 3 * d] * r[0] + box.cpu_h[10 + 3 * d] * r[1] + box.cpu_h[11 + 3 * d] * r[2];
  const int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  // Force's public PBC pass only removes one image; discard all midpoint images here.
  for (int d = 0; d < 3; ++d) {
    const double image = pbc[d] ? floor(s[d]) : 0.0;
    for (int k = 0; k < 3; ++k)
      r[k] -= box.cpu_h[3 * k + d] * image;
  }
  for (int d = 0; d < 3; ++d)
    midpoint[d * n + i] = r[d];
}

// Save each Action increment once at the predictor spin. Strip its Zeeman
// energy here so it can be evaluated at each corrected spin.
__global__ void capture_modifiers(
  int n,
  const double* spin,
  const double* force,
  const double* field,
  const double* energy,
  const double* virial,
  double* df,
  double* db,
  double* de,
  double* dv)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  de[i] = energy[i] - de[i];
  for (int d = 0; d < 3; ++d) {
    const int k = d * n + i;
    df[k] = force[k] - df[k];
    db[k] = field[k] - db[k];
    de[i] += db[k] * spin[k];
  }
  for (int d = 0; d < 9; ++d) {
    const size_t k = size_t(d) * n + i;
    dv[k] = virial[k] - dv[k];
  }
}
__global__ void restore_modifiers(
  int n,
  const double* df,
  const double* db,
  const double* de,
  const double* dv,
  const double* spin,
  double* force,
  double* mforce,
  double* potential,
  double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    double zeeman = 0.0;
    for (int d = 0; d < 3; ++d) {
      const int k = i + d * n;
      force[k] += df[k];
      mforce[k] += db[k];
      zeeman -= db[k] * spin[k];
    }
    potential[i] += de[i] + zeeman;
    for (int d = 0; d < 9; ++d) {
      const size_t k = size_t(d) * n + i;
      virial[k] += dv[k];
    }
  }
}

__global__ void project_pressure_virial(int n, const double* virial, double* pressure_virial)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    for (int d = 0; d < 3; ++d) {
      pressure_virial[i + d * size_t(n)] = virial[i + d * size_t(n)];
      // The yx, zx and zy planes follow xy, xz and yz.
      const size_t shear = i + (d + 3) * size_t(n);
      pressure_virial[shear] = 0.5 * (virial[shear] + virial[shear + 3 * size_t(n)]);
    }
  }
}
} // namespace

void Spin_Ensemble::prepare_pressure_virial(Atom& atom)
{
  if (pressure_virial_.empty())
    return;
  for (auto local_atoms : get_local_atoms(atom)) {
    const int p = local_atoms.index;
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    if (pressure_virial_[p].size() != 6 * static_cast<size_t>(n))
      pressure_virial_[p].resize_reuse(6 * n);
    project_pressure_virial<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      n, local_atoms.atom.virial_per_atom.data(), pressure_virial_[p].data());
    GPU_CHECK_KERNEL
  }
}

void Spin_Ensemble::find_spin_thermo(
  const std::vector<Group>& group,
  const Box& box,
  const Atom& atom,
  GPU_Vector<double>& thermo,
  double* host,
  int count)
{
  find_thermo(
    box.get_volume(),
    group,
    atom,
    thermo,
    host,
    count,
    pressure_virial_.empty() ? nullptr : pressure_virial_.data());
}

void Spin_Ensemble::evaluate(Force& force, Box& box, Atom& atom, const std::vector<Group>& group)
{
  force.compute(box, atom, group);
  modifiers_.update();
  for (auto local_atoms : get_local_atoms(atom)) {
    const int p = local_atoms.index;
    auto& atom_data = local_atoms.atom;
    const int n = atom_data.number_of_atoms;
    if (!n)
      continue;
    const double* delta = modifiers_.data(p);
    restore_modifiers<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      n,
      delta,
      delta + 3 * n,
      delta + 6 * n,
      delta + 7 * n,
      atom_data.spin_per_atom.data(),
      atom_data.force_per_atom.data(),
      atom_data.mforce_per_atom.data(),
      atom_data.potential_per_atom.data(),
      atom_data.virial_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Spin_Ensemble::refresh_endpoint(
  double dt,
  Force& force,
  Box& box,
  Atom& atom,
  const std::vector<Group>& group,
  GPU_Vector<double>& thermo)
{
  // Reuse each Action's already sampled increment. Replaying post_force would
  // resample mechanical noise. Magnetic Actions add a constant field on a group
  // or fractional region; the corrector preserves membership under cell scaling.
  modifiers_.initialize(get_local_atoms(atom), 16);
  for (auto local_atoms : get_local_atoms(atom)) {
    const int p = local_atoms.index;
    const auto& atom_data = local_atoms.atom;
    const int n = atom_data.number_of_atoms;
    if (!n)
      continue;
    double* delta = modifiers_.data(p);
    capture_modifiers<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      n,
      atom_data.spin_per_atom.data(),
      atom_data.force_per_atom.data(),
      atom_data.mforce_per_atom.data(),
      atom_data.potential_per_atom.data(),
      atom_data.virial_per_atom.data(),
      delta,
      delta + 3 * n,
      delta + 6 * n,
      delta + 7 * n);
    GPU_CHECK_KERNEL
  }
  const bool midpoint = uses_lattice_midpoint();
  const Box endpoint_box = box;
  if (midpoint) {
    spin_integrator_->update_initial();
    start_position_.update();
    endpoint_position_.initialize(get_local_atoms(atom), 3);
    endpoint_images_.initialize(get_local_atoms(atom), 3);
    for (int i = 0; i < 9; ++i)
      box.cpu_h[i] = 0.5 * (start_box_.cpu_h[i] + endpoint_box.cpu_h[i]);
    box.get_inverse();
    // Interpolate continuously, then wrap completely in the midpoint cell before force evaluation.
    for (auto local_atoms : get_local_atoms(atom)) {
      const int p = local_atoms.index;
      auto& atom_data = local_atoms.atom;
      const int n = atom_data.number_of_atoms;
      if (!n)
        continue;
      endpoint_position_.field(local_atoms)
        .copy_from_device_async(atom_data.position_per_atom.data(), local_atoms.stream);
      endpoint_images_.field(local_atoms)
        .copy_from_device_async(atom_data.position_image.data(), local_atoms.stream);
      midpoint_position<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
        n,
        box,
        start_position_.data(p),
        atom_data.unwrapped_position.data(),
        atom_data.position_per_atom.data());
      GPU_CHECK_KERNEL
      atom_data.position_image.fill_async(0, local_atoms.stream);
    }
    evaluate(force, box, atom, group);
    endpoint_position_.update();
    endpoint_images_.update();
  }
  if (use_spin_sib_)
    spin_integrator_->compute2(dt);
  if (use_spin_glsd_) {
    // With fixed geometry the predictor field already belongs to the midpoint.
    for (int iteration = 0;; ++iteration) {
      auto& glsd = static_cast<Spin_GLSD&>(*spin_integrator_);
      glsd.compute2(dt);
      if (glsd.converged() || iteration + 1 >= spin_glsd_midpoint_max_iter_) {
        glsd.finish_step();
        break;
      }
      evaluate(force, box, atom, group);
      if (midpoint) {
        endpoint_position_.update();
        endpoint_images_.update();
      }
    }
  }
  if (midpoint) {
    box = endpoint_box;
    for (auto local_atoms : get_local_atoms(atom)) {
      const int p = local_atoms.index;
      local_atoms.atom.position_per_atom.copy_from_device_async(
        endpoint_position_.data(p), local_atoms.stream);
      local_atoms.atom.position_image.copy_from_device_async(
        endpoint_images_.data(p), local_atoms.stream);
    }
  }
  evaluate(force, box, atom, group);
  update_unwrapped_position(atom, box);
  if (midpoint && !lattice_)
    return; // Coupled Verlet evaluates thermo after its final velocity update.
  prepare_pressure_virial(atom);
  find_spin_thermo(group, box, atom, thermo);
}
