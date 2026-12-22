#pragma once

#include "bec.cuh"
#include "data.cuh"
#include "force/dftd3/dftd3.cuh"
#include "force/distributed_pppm.cuh"
#include "force/ewald.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "multigpu/multigpu.cuh"
#include <algorithm>
#include <memory>

template <class Model>
void compute_single_charge(
  Model& model,
  typename Model::Workspace& work,
  NeighborManager& neighbors,
  Box& box,
  const GPU_Vector<double>& position,
  const Force_Domain& domain,
  bool has_charge)
{
  const int n = domain.num_owned;
  if (has_charge) {
    if (!box.pbc_x || !box.pbc_y)
      PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
    if (!box.pbc_z)
      work.slab.prepare(domain);
  } else if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for vdW NEP models.");
  }
  NEP_Expanded_Box ebox;
  if (get_nep_expanded_box(n, model.cutoff(), box, ebox)) {
    neighbors.invalidate();
    model.compute_small_box(domain, ebox, work);
  } else {
    neighbors.update(n, box, position);
    model.compute_large_box(domain, candidate_list(neighbors, n), work);
  }
}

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
    Model& model,
    typename Model::Workspace& workspace,
    MultiGPU& devices,
    Box& box,
    bool publish,
    bool has_charge,
    Ewald* dispersion,
    DFTD3* d3,
    Auxiliary_Force* output)
  {
    if (has_charge) {
      if (!box.pbc_x || !box.pbc_y)
        PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
      if (!box.pbc_z)
        workspace.slab.prepare(devices, box);
    } else if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
      PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for vdW NEP models.");
    }

    if (partitions_.empty())
      initialize(model, devices, d3);

    const int count = devices.number_of_partitions();
    Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
    for (int p = 0; p < count; ++p) {
      auto& part = devices.partition(p);
      auto& atom = part.atom;
      const int n = atom.number_of_atoms;
      gpu_detail::Device_Guard guard(part.device_id);
      if (publish && has_charge) {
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
      auto& geometry = output ? output->geometry[p] : part;
      const size_t centers = geometry.num_centers;
      if (centers > capacity)
        data.resize(
          std::max(centers, capacity + capacity / 8),
          model.paramb_,
          model.annmb_.dim,
          has_charge,
          dispersion != nullptr,
          false);
      const auto local =
        output ? output->force_domain(p, box, part.stream.get()) : part.force_domain(box);
      find_nep_neighbors_large_box(
        model.paramb_,
        local,
        candidate_list(geometry.neighbor_manager, local.num_centers),
        data,
        nullptr);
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
      remove_mean(devices, output, &NEP_Charge_Data::charge);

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

    if (has_charge) {
      for (int p = 0; p < count; ++p) {
        auto& part = devices.partition(p);
        if (!part.atom.number_of_atoms)
          continue;
        gpu_detail::Device_Guard guard(part.device_id);
        auto& work = partitions_[p];
        const auto local =
          output ? output->force_domain(p, box, part.stream.get()) : part.force_domain(box);
        model.compute_charge_terms(local, work.data);
        if (publish) {
          part.atom.model_charge.copy_from_device_async(work.data.charge.data(), local.stream);
          if (model.options_.need_bec)
            model.compute_bec(local, work.ann, work.data, part.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        workspace.slab.add_correction(devices, box, atoms);
      remove_mean(devices, output, &NEP_Charge_Data::D_real);
    }
    if (dispersion) {
      float* field[MultiGPU::max_partitions];
      for (int p = 0; p < count; ++p)
        field[p] = atoms[p].D_C6;
      devices.exchange_inner(field, output);
    }

    for (int p = 0; p < count; ++p) {
      auto& part = devices.partition(p);
      if (!part.atom.number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(part.device_id);
      auto& work = partitions_[p];
      const auto local =
        output ? output->force_domain(p, box, part.stream.get()) : part.force_domain(box);
      model.compute_forces(local, work.ann, work.data);
      if (work.d3)
        work.d3->compute_large_box(local);
    }
  }

private:
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    GPU_Vector<float> parameters;
    GPU_Vector<double> energy_reference;
    GPU_Vector<double> sum;
    std::unique_ptr<DFTD3> d3;
  };
  Distributed_PPPM pppm_;
  std::vector<Partition> partitions_;

  void initialize(Model& model, MultiGPU& devices, DFTD3* d3)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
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
        work.parameters.resize(parameters.size());
        work.parameters.copy_from_host(parameters.data());
        work.energy_reference.resize(reference.size());
        work.energy_reference.copy_from_host(reference.data());
        work.ann = model.annmb_;
        model.update_potential(work.parameters.data(), work.ann);
        work.ann.q_scaler = work.parameters.data() + work.ann.num_para;
        work.ann.energy_reference = work.energy_reference.data();
      }
      work.sum.resize(1);
      if (d3) {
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
    double local[MultiGPU::max_partitions] = {};
    float* field[MultiGPU::max_partitions] = {};
    for (int p = 0; p < count; ++p) {
      const int n = devices.local_atom(p).number_of_atoms;
      if (!n)
        continue;
      gpu_detail::Device_Guard guard(devices.device_id(p));
      auto& work = partitions_[p];
      field[p] = (work.data.*member).data();
      sum_charge_field<<<1, 256, 0, devices.stream(p)>>>(n, field[p], work.sum.data());
      GPU_CHECK_KERNEL
      work.sum.copy_to_host_async(local + p, devices.stream(p));
    }
    devices.synchronize();
    double total = 0.0;
    for (int p = 0; p < count; ++p)
      total += local[p];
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
