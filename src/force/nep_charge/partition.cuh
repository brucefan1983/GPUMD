#pragma once

#include "data.cuh"
#include "force/dftd3/dftd3.cuh"
#include "force/distributed_pppm.cuh"
#include "force/ewald.cuh"
#include "force/nep/nep_neighbor.cuh"
#include "multigpu/multigpu.cuh"
#include <algorithm>
#include <memory>

struct Charge_Domain {
  int owned;
  int centers;
  int stride;
  Box& box;
  const GPU_Vector<int>& type;
  const GPU_Vector<double>& position;
  GPU_Vector<double>& potential;
  GPU_Vector<double>& force;
  GPU_Vector<double>& virial;
  gpuStream_t stream;
};

static __device__ void
add_bec_pair(int i, int j, int owned, const float* r12, const float* f12, float* bec)
{
  float value[9];
  for (int d = 0; d < 9; ++d)
    value[d] = 0.5f * (r12[d / 3] * f12[d % 3]);
  if (i < owned) {
    for (int d = 0; d < 9; ++d)
      atomicAdd(bec + size_t(d) * owned + i, value[d]);
  }
  if (j < owned) {
    for (int d = 0; d < 9; ++d)
      atomicAdd(bec + size_t(d) * owned + j, -value[d]);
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
    MultiGPU& devices,
    Box& box,
    bool publish,
    bool has_charge,
    Ewald* dispersion,
    DFTD3* d3)
  {
    if (has_charge) {
      if (!box.pbc_x || !box.pbc_y)
        PRINT_INPUT_ERROR("qNEP MD supports only pbc=\"T T T\" or pbc=\"T T F\".");
      if (!box.pbc_z)
        model.slab_.prepare(devices, box);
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
          atom.model_charge.resize(n);
        if (model.need_bec_ && atom.model_bec.size() != size_t(9) * n)
          atom.model_bec.resize(size_t(9) * n);
      }
      if (!n)
        continue;
      auto& work = partitions_[p];
      auto& data = work.data;
      const size_t capacity = data.NN_radial.size();
      const size_t centers = part.num_centers;
      if (centers > capacity)
        data.resize(
          std::max(centers, capacity + capacity / 8),
          model.paramb_,
          model.annmb_.dim,
          has_charge,
          dispersion != nullptr,
          false);
      const auto& neighbors = part.neighbor_manager;
      const auto local = domain(part, box);
      const double* position = local.position.data();
      gpu_find_nep_neighbors_large_box<<<(centers - 1) / 64 + 1, 64, 0, local.stream>>>(
        model.paramb_,
        part.num_centers,
        neighbors.get_candidate_stride(),
        centers,
        box,
        local.type.data(),
        position,
        position + local.stride,
        position + 2 * local.stride,
        neighbors.get_candidate_NN().data(),
        neighbors.get_candidate_NL().data(),
        data.NN_radial.data(),
        data.NL_radial.data(),
        data.NN_angular.data(),
        data.NL_angular.data(),
        nullptr);
      GPU_CHECK_KERNEL
      model.compute_descriptors(local, work.ann, data);
      atoms[p] = {
        n,
        data.charge.data(),
        data.C6.data(),
        data.D_real.data(),
        data.D_C6.data(),
        local.potential.data(),
        local.force.data(),
        local.virial.data()};
    }

    if (has_charge)
      remove_mean(devices, &NEP_Charge_Data::charge);

    if (model.use_pppm_) {
      pppm_.compute(
        devices,
        box,
        atoms,
        model.charge_para_.alpha,
        model.need_peratom_virial_,
        model.pppm_spacing_,
        has_charge,
        dispersion != nullptr);
    } else {
      if (has_charge)
        model.ewald_.compute(devices, box, atoms);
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
        const auto local = domain(part, box);
        model.compute_charge_terms(local, work.data);
        if (publish) {
          part.atom.model_charge.copy_from_device_async(work.data.charge.data(), local.stream);
          if (model.need_bec_)
            model.compute_bec(local, work.ann, work.data, part.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        model.slab_.add_correction(devices, box, atoms);
      remove_mean(devices, &NEP_Charge_Data::D_real);
    }
    if (dispersion) {
      float* field[MultiGPU::max_partitions];
      for (int p = 0; p < count; ++p)
        field[p] = atoms[p].D_C6;
      devices.exchange_inner(field);
    }

    for (int p = 0; p < count; ++p) {
      auto& part = devices.partition(p);
      if (!part.atom.number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(part.device_id);
      auto& work = partitions_[p];
      const auto local = domain(part, box);
      model.compute_forces(local, work.ann, work.data);
      if (work.d3)
        work.d3->compute_large_box(
          local.stride,
          local.centers,
          local.owned,
          box,
          local.type,
          local.position,
          local.potential,
          local.force,
          local.virial,
          local.stream);
    }
  }

private:
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    GPU_Vector<double> sum;
    std::unique_ptr<DFTD3> d3;
  };
  Distributed_PPPM pppm_;
  std::vector<Partition> partitions_;

  static Charge_Domain domain(MultiGPU::Partition& part, Box& box)
  {
    auto& atom = part.atom;
    return {
      atom.number_of_atoms,
      part.num_centers,
      part.num_local,
      box,
      part.local_type,
      part.local_position,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      part.stream.get()};
  }

  void initialize(Model& model, MultiGPU& devices, DFTD3* d3)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
    std::vector<float> parameters(model.nep_data.parameters.size());
    std::vector<double> reference(model.nep_data.energy_reference.size());
    {
      gpu_detail::Device_Guard guard(model.nep_data.parameters.device_id());
      model.nep_data.parameters.copy_to_host(parameters.data());
      model.nep_data.energy_reference.copy_to_host(reference.data());
    }
    for (int p = 0; p < count; ++p) {
      gpu_detail::Device_Guard guard(devices.device_id(p));
      auto& work = partitions_[p];
      auto& data = work.data;
      data.parameters.resize(parameters.size());
      data.parameters.copy_from_host(parameters.data());
      data.energy_reference.resize(reference.size());
      data.energy_reference.copy_from_host(reference.data());
      work.ann = model.annmb_;
      model.update_potential(data.parameters.data(), work.ann);
      work.ann.q_scaler = data.parameters.data() + work.ann.num_para;
      work.ann.energy_reference = data.energy_reference.data();
      work.sum.resize(1);
      if (d3) {
        work.d3 = std::make_unique<DFTD3>();
        work.d3->initialize_partition(*d3);
      }
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  void remove_mean(MultiGPU& devices, GPU_Vector<float> NEP_Charge_Data::* member)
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
    devices.exchange_inner(field);
  }
};
