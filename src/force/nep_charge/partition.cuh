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

#pragma once

#include "data.cuh"
#include "force/dftd3/dftd3.cuh"
#include "force/long_range/distributed_pppm.cuh"
#include "force/long_range/ewald.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "multigpu/multigpu.cuh"
#include <algorithm>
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
class Charge_Partitions
{
public:
  void compute(
    const Model& model,
    typename Model::Workspace& workspace,
    const NEP_Batch& batch,
    Ewald* dispersion,
    DFTD3* d3)
  {
    auto& devices = batch.devices;
    auto& box = batch.box;
    const bool has_charge = model.has_charge();
    check_charge_boundaries(box, has_charge);
    if (!box.pbc_z)
      workspace.slab.prepare(devices, box);

    if (partitions_.empty())
      initialize(model, devices, d3);

    const int count = devices.number_of_partitions();
    Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
    for (int p = 0; p < count; ++p) {
      auto& part = devices.partition(p);
      auto& atom = part.atom;
      const int n = atom.number_of_atoms;
      gpu_detail::Device_Guard guard(part.device_id);
      if (batch.publish && has_charge) {
        if (atom.model_charge.size() != size_t(n))
          atom.model_charge.resize_reuse(n);
        if (model.options_.need_bec && atom.model_bec.size() != size_t(9) * n)
          atom.model_bec.resize_reuse(size_t(9) * n);
      }
      if (!n)
        continue;
      auto& work = partitions_[p];
      auto& data = work.data;
      const size_t capacity = data.NN_radial.size();
      const auto local = batch.domain(p);
      const size_t centers = local.num_centers;
      if (centers > capacity)
        data.resize(
          std::max(centers, capacity + capacity / 8),
          model.paramb_,
          model.annmb_.dim,
          has_charge,
          dispersion != nullptr,
          false);
      find_nep_neighbors_large_box(
        model.paramb_, local, batch.candidates(p), data, work.error.data());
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
      remove_mean(devices, batch.output, &NEP_Charge_Data::charge);

    if (model.options_.use_pppm) {
      pppm_.compute(
        devices,
        box,
        atoms,
        model.charge_para_.alpha,
        model.options_.need_peratom_virial,
        model.options_.spacing,
        has_charge,
        dispersion != nullptr);
    } else {
      if (has_charge)
        workspace.ewald.compute(devices, box, atoms);
      if (dispersion)
        dispersion->compute(devices, box, atoms);
    }

    for (int p = 0; p < count; ++p) {
      if (devices.local_atom(p).number_of_atoms && errors_[p].kind) {
        fprintf(stderr, "Partition %d, local index.\n", p);
        errors_[p].check();
      }
    }

    if (has_charge) {
      for (int p = 0; p < count; ++p) {
        auto& part = devices.partition(p);
        if (!part.atom.number_of_atoms)
          continue;
        gpu_detail::Device_Guard guard(part.device_id);
        auto& work = partitions_[p];
        const auto local = batch.domain(p);
        model.compute_charge_terms(local, work.data);
        if (batch.publish) {
          part.atom.model_charge.copy_from_device_async(work.data.charge.data(), local.stream);
          if (model.options_.need_bec)
            model.compute_bec(local, work.ann, work.data, part.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        workspace.slab.add_correction(devices, box, atoms);
      remove_mean(devices, batch.output, &NEP_Charge_Data::D_real);
    }
    if (dispersion) {
      float* field[MultiGPU::max_partitions];
      for (int p = 0; p < count; ++p)
        field[p] = atoms[p].D_C6;
      devices.exchange_inner(field, batch.output);
    }

    for (int p = 0; p < count; ++p) {
      auto& part = devices.partition(p);
      if (!part.atom.number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(part.device_id);
      auto& work = partitions_[p];
      const auto local = batch.domain(p);
      model.compute_forces(local, work.ann, work.data);
      if (d3) {
        auto& correction = work.d3 ? *work.d3 : *d3;
        correction.compute_large_box(local);
      }
    }
  }

private:
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    GPU_Vector<NEP_Neighbor_Error> error;
    GPU_Vector<float> parameters;
    GPU_Vector<double> energy_reference;
    std::unique_ptr<DFTD3> d3;
  };
  Distributed_PPPM pppm_;
  std::vector<Partition> partitions_;
  GPU_Pinned_Vector<NEP_Neighbor_Error> errors_;
  GPU_Vector<double> sums_[MultiGPU::max_partitions];

  void initialize(const Model& model, MultiGPU& devices, DFTD3* d3)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
    errors_.resize(count);
    std::vector<float> parameters;
    std::vector<double> reference;
    const int source = model.parameters_.device_id();
    for (int p = 0; p < count; ++p) {
      const int device = devices.device_id(p);
      gpu_detail::Device_Guard guard(device);
      auto& work = partitions_[p];
      int prior = 0;
      while (prior < p && devices.device_id(prior) != device)
        ++prior;
      if (device == source) {
        work.ann = model.annmb_;
      } else if (prior < p) {
        work.ann = partitions_[prior].ann;
      } else {
        if (parameters.empty()) {
          gpu_detail::Device_Guard source_guard(source);
          parameters.resize(model.parameters_.size());
          reference.resize(model.energy_reference_.size());
          model.parameters_.copy_to_host(parameters.data());
          model.energy_reference_.copy_to_host(reference.data());
        }
        work.parameters.assign(parameters);
        work.energy_reference.assign(reference);
        work.ann = model.annmb_;
        model.update_potential(work.parameters.data(), work.ann);
        work.ann.q_scaler = work.parameters.data() + work.ann.num_para;
        work.ann.energy_reference = work.energy_reference.data();
      }
      work.error.resize(1, {});
      if (model.has_charge())
        sums_[p].resize(1);
      if (d3 && (p != 0 || device != source)) {
        work.d3 = std::make_unique<DFTD3>();
        work.d3->initialize_partition(*d3);
      }
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  void remove_mean(
    MultiGPU& devices, Auxiliary_Force* output, GPU_Vector<float> NEP_Charge_Data::* member)
  {
    const int count = devices.number_of_partitions();
    float* field[MultiGPU::max_partitions] = {};
    for (int p = 0; p < count; ++p) {
      const int n = devices.local_atom(p).number_of_atoms;
      if (!n)
        continue;
      gpu_detail::Device_Guard guard(devices.device_id(p));
      field[p] = (partitions_[p].data.*member).data();
      sum_charge_field<<<1, 256, 0, devices.stream(p)>>>(n, field[p], sums_[p].data());
      GPU_CHECK_KERNEL
    }
    double total;
    devices.reduce_sum(sums_, &total, 1);
    const float mean = float(total / devices.number_of_atoms());
    for (int p = 0; p < count; ++p) {
      const int n = devices.local_atom(p).number_of_atoms;
      if (!n)
        continue;
      gpu_detail::Device_Guard guard(devices.device_id(p));
      subtract_charge_mean<<<(n - 1) / 128 + 1, 128, 0, devices.stream(p)>>>(n, mean, field[p]);
      GPU_CHECK_KERNEL
    }
    devices.exchange_inner(field, output);
  }
};
