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

#include "distributed_pppm.cuh"
#include "force/nep/nep_model.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "force/nep_charge/data.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/single_potential.cuh"
#include "model/local_atoms.cuh"
#include <algorithm>
#include <cfloat>
#include <memory>

static __global__ void sum_charge_field(int n, const float* field, double* result)
{
  __shared__ double sum[256];
  const int tid = threadIdx.x;
  double local = 0.0;
  for (int i = tid; i < n; i += blockDim.x)
    local += field[i];
  sum[tid] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset >>= 1) {
    if (tid < offset)
      sum[tid] += sum[tid + offset];
    __syncthreads();
  }
  if (!tid)
    result[0] = sum[0];
}

static __global__ void subtract_charge_mean(int n, float mean, float* field)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    field[i] -= mean;
}

template <class Model>
class Charge_Partitions : public Potential
{
public:
  Charge_Partitions(const char* filename, const RunInput& input) : model_(filename, input)
  {
    rc = model_.cutoff();
    if (model_.has_charge())
      slab_.initialize(input, model_.slab_cutoff());
  }

  void compute_partitions(const Force_Batch& batch) override
  {
    const auto& model = model_;
    const bool dispersion = model.has_dispersion();
    auto& devices = batch.devices;
    auto& box = batch.box;
    const bool has_charge = model.has_charge();
    check_charge_boundaries(box, has_charge);
    if (!box.pbc_z)
      prepare_slab(batch);

    if (partitions_.empty())
      initialize(model, devices);

    const int count = devices.number_of_partitions();
    Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
    const auto atoms_by_partition = make_atom_range(&devices);
    for (auto local_atoms : atoms_by_partition) {
      const int p = local_atoms.index;
      auto& atom = local_atoms.atom;
      const int n = atom.number_of_atoms;
      if (batch.publish && has_charge) {
        if (atom.model_charge.size() != size_t(n))
          atom.model_charge.resize_reuse(n);
        if (model.options().need_bec && atom.model_bec.size() != size_t(9) * n)
          atom.model_bec.resize_reuse(size_t(9) * n);
      }
      if (!n)
        continue;
      auto& work = partitions_[p];
      auto& data = work.data;
      const auto local = batch.domain(p);
      model.find_neighbors(local, batch.candidates(p), data, work.error.data());
      work.error.copy_to_host_async(errors_.data() + p, local.stream);
      model.compute_descriptors(local, work.ann, data);
      atoms[p] = {
        n,
        data.charge.data(),
        data.C6.data(),
        data.D_real.data(),
        data.D_C6.data(),
        local.potential,
        local.force,
        local.virial};
    }

    if (has_charge)
      remove_mean(devices, &NEP_Charge_Data::charge);

    pppm_.compute(
      devices,
      box,
      atoms,
      model.alpha(),
      model.options().need_peratom_virial,
      model.options().spacing,
      has_charge,
      dispersion);

    for (int p = 0; p < count; ++p) {
      if (devices.local_atom(p).number_of_atoms && errors_[p].kind) {
        fprintf(stderr, "Partition %d, local index.\n", p);
        errors_[p].check();
      }
    }

    if (has_charge) {
      for (auto local_atoms : atoms_by_partition) {
        if (!local_atoms.atom.number_of_atoms)
          continue;
        const int p = local_atoms.index;
        auto& work = partitions_[p];
        const auto local = batch.domain(p);
        model.compute_charge_terms(local, work.data);
        if (batch.publish) {
          local_atoms.atom.model_charge.copy_from_device_async(
            work.data.charge.data(), local.stream);
          if (model.options().need_bec)
            model.compute_bec(local, work.ann, work.data, local_atoms.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        correct_slab(batch, atoms);
      remove_mean(devices, &NEP_Charge_Data::D_real);
    }
    if (dispersion) {
      float* field[MultiGPU::max_partitions];
      for (int p = 0; p < count; ++p)
        field[p] = atoms[p].D_C6;
      devices.exchange_inner(field);
    }

    for (auto local_atoms : atoms_by_partition) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      auto& work = partitions_[p];
      const auto local = batch.domain(p);
      model.compute_forces(local, work.ann, work.data);
    }
  }

private:
  Model model_;
  NEP_Slab slab_;
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    GPU_Vector<NEP_Neighbor_Error> error;
    Charge_Weights weights;
  };
  Distributed_PPPM pppm_;
  std::vector<Partition> partitions_;
  GPU_Pinned_Vector<NEP_Neighbor_Error> errors_;
  GPU_Vector<double> sums_[MultiGPU::max_partitions];

  void initialize(const Model& model, MultiGPU& devices)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
    errors_.resize(count);
    std::vector<float> parameters;
    std::vector<double> reference;
    const auto& weights = model.weights();
    const int source = weights.parameters.device_id();
    for (int p = 0; p < count; ++p) {
      const int device = devices.device_id(p);
      gpu_detail::Device_Guard guard(device);
      auto& work = partitions_[p];
      int prior = 0;
      while (prior < p && devices.device_id(prior) != device)
        ++prior;
      if (device == source) {
        work.ann = model.make_ann(weights);
      } else if (prior < p) {
        work.ann = partitions_[prior].ann;
      } else {
        if (parameters.empty()) {
          gpu_detail::Device_Guard source_guard(source);
          parameters.resize(weights.parameters.size());
          reference.resize(weights.energy_reference.size());
          weights.parameters.copy_to_host(parameters.data());
          weights.energy_reference.copy_to_host(reference.data());
        }
        work.weights.parameters.assign(parameters);
        work.weights.energy_reference.assign(reference);
        work.ann = model.make_ann(work.weights);
      }
      work.error.resize(1, {});
      if (model.has_charge())
        sums_[p].resize(1);
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  GPU_Vector<double> slab_sums_[MultiGPU::max_partitions];
  double slab_origin_ = 0.0;

  void prepare_slab(const Force_Batch& batch)
  {
    auto& devices = batch.devices;
    slab_.check_box(batch.box);
    for (auto local_atoms : make_atom_range(&devices)) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      if (!slab_sums_[p].size())
        slab_sums_[p].resize(3);
      NEP_Slab::compute_bounds(batch.domain(p), 1, slab_sums_[p].data());
    }
    const auto* local = devices.read_partials(slab_sums_, 2);
    double bounds[] = {DBL_MAX, -DBL_MAX};
    for (int p = 0; p < devices.number_of_partitions(); ++p) {
      if (!devices.local_atom(p).number_of_atoms)
        continue;
      bounds[0] = std::min(bounds[0], local[2 * p]);
      bounds[1] = std::max(bounds[1], local[2 * p + 1]);
    }
    slab_.check_bounds(batch.box, bounds);
    slab_origin_ = bounds[0];
  }

  void correct_slab(const Force_Batch& batch, const Reciprocal_Atoms* atoms)
  {
    auto& devices = batch.devices;
    const auto range = make_atom_range(&devices);
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_moments(
        batch.domain(p), atoms[p].charge, 1, slab_sums_[p].data(), slab_origin_, false);
    }
    double sums[3];
    devices.reduce_sum(slab_sums_, sums, 3);
    sums[1] /= devices.number_of_atoms();
    sums[2] -= sums[0] * sums[1];
    sums[0] /= devices.number_of_atoms();
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::correct(
        batch.domain(p), atoms[p].charge, atoms[p].D_real, nullptr, slab_origin_, sums);
    }
  }

  void remove_mean(MultiGPU& devices, GPU_Vector<float> NEP_Charge_Data::* member)
  {
    const auto atoms = make_atom_range(&devices);
    float* field[MultiGPU::max_partitions] = {};
    for (auto local_atoms : atoms) {
      const int n = local_atoms.atom.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      field[p] = (partitions_[p].data.*member).data();
      sum_charge_field<<<1, 256, 0, local_atoms.stream>>>(n, field[p], sums_[p].data());
      GPU_CHECK_KERNEL
    }
    double total;
    devices.reduce_sum(sums_, &total, 1);
    const float mean = float(total / devices.number_of_atoms());
    for (auto local_atoms : atoms) {
      const int n = local_atoms.atom.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      subtract_charge_mean<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(n, mean, field[p]);
      GPU_CHECK_KERNEL
    }
    devices.exchange_inner(field);
  }
};

std::unique_ptr<Potential>
create_charge_partitions(const Potential_Model& model, const char* filename, const RunInput& input)
{
  if (model.type == Potential_Model::Charge)
    return std::make_unique<Charge_Partitions<NEP_Charge_Model>>(filename, input);
  return std::make_unique<Charge_Partitions<NEP_Charge_VDW_Model>>(filename, input);
}
