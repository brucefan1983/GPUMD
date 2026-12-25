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
    neighbors_.MN_radial = model_.paramb_.MN_radial;
    neighbors_.MN_angular = model_.paramb_.MN_angular;
    initialize_cutoffs(model_, input);
  }

  void compute_partitions(const Force_Batch& batch) override
  {
    const auto& model = model_;
    const bool dispersion = dispersion_;
    auto& devices = batch.devices;
    auto& box = batch.box;
    const bool has_charge = model.has_charge();
    check_charge_boundaries(box, has_charge);
    if (!box.pbc_z)
      slab_.prepare(devices, box);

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
          dispersion,
          false);
      find_nep_neighbors_large_box(neighbors_, local, batch.candidates(p), data, work.error.data());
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
      model.charge_para_.alpha,
      model.options_.need_peratom_virial,
      model.options_.spacing,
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
          if (model.options_.need_bec)
            model.compute_bec(local, work.ann, work.data, local_atoms.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        slab_.add_correction(devices, box, atoms);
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
  NEP_Model::ParaMB neighbors_{};
  bool dispersion_ = false;
  void initialize_cutoffs(const NEP_Charge_Model& model, const RunInput& input)
  {
    std::fill_n(neighbors_.rc_radial, NUM_ELEMENTS, model.paramb_.rc_radial);
    std::fill_n(neighbors_.rc_angular, NUM_ELEMENTS, model.paramb_.rc_angular);
    slab_.initialize(input, rc);
  }

  void initialize_cutoffs(const NEP_Charge_VDW_Model& model, const RunInput& input)
  {
    dispersion_ = true;
    const auto& parameters = model.paramb_;
    std::copy_n(parameters.rc_radial_type, parameters.num_types, neighbors_.rc_radial);
    std::copy_n(parameters.rc_angular_type, parameters.num_types, neighbors_.rc_angular);
    if (model.has_charge())
      slab_.initialize(input, model.full_rc_radial_);
  }

  NEP_Slab slab_;
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    GPU_Vector<NEP_Neighbor_Error> error;
    GPU_Vector<float> parameters;
    GPU_Vector<double> energy_reference;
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
      CHECK(gpuStreamSynchronize(nullptr));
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
