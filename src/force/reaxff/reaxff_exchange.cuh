#pragma once

#include "multigpu/multigpu.cuh"
#include "reaxff_engine.cuh"

namespace reaxff
{
struct ReaxFFExchange;
}

template <typename Field>
static __global__ void gpu_reaxff_pack_field(
  int n, int width, Field field, const int* order, int start, typename Field::Value* buffer)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int atom = order ? order[i] : start + i;
    for (int d = 0; d < width; ++d)
      buffer[static_cast<size_t>(i) * width + d] = field.read(atom, d);
  }
}

template <typename Field>
static __global__ void gpu_reaxff_unpack_field(
  int n, int width, Field field, const int* order, int start, const typename Field::Value* buffer)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int atom = order ? order[i] : start + i;
    for (int d = 0; d < width; ++d)
      field.write(atom, d, buffer[static_cast<size_t>(i) * width + d], order != nullptr);
  }
}

struct reaxff::ReaxFFExchange {
  template <typename real>
  ReaxFFExchange(MultiGPU* devices, ReaxFFEngine<real>** engines) : devices_(devices)
  {
    if (!devices_)
      return;
    for (int p = 0; p < devices_->number_of_partitions(); ++p) {
      owner_[p] = &engines[p]->owner_buffer_;
      ghost_[p] = &engines[p]->ghost_buffer_;
    }
  }

  template <typename real>
  ReaxFFExchange(MultiGPU& devices, ReaxFFEngine<real>** engines)
    : ReaxFFExchange(&devices, engines)
  {
  }

  template <typename real>
  void forward_values(real* const* s, real* const* t = nullptr)
  {
    AtomValues<real> fields[MultiGPU::max_partitions] = {};
    for (int p = 0; p < devices_->number_of_partitions(); ++p)
      fields[p] = {s[p], t ? t[p] : nullptr, 0};
    exchange_fields(fields, t ? 2 : 1, false, false);
  }

  template <typename real>
  void reverse_values(real* const* values, int width)
  {
    AtomValues<real> fields[MultiGPU::max_partitions] = {};
    for (int p = 0; p < devices_->number_of_partitions(); ++p)
      fields[p] = {values[p], nullptr, devices_->partition(p).num_local};
    exchange_fields(fields, width, true, true);
  }

  template <typename real>
  void exchange_state(
    AtomBondStateT<real>* const* states, bool reverse, real AtomBondStateT<real>::* field)
  {
    StateValues<real> fields[MultiGPU::max_partitions] = {};
    for (int p = 0; p < devices_->number_of_partitions(); ++p)
      fields[p] = {states[p], field};
    if (reverse)
      exchange_fields(fields, 1, true, false);
    exchange_fields(fields, 1, false, !reverse);
  }

  template <typename real>
  void exchange_bonds(BondDataT<real>* const* bonds, int* const* counts, int max_bonds)
  {
    BondValues<real> fields[MultiGPU::max_partitions] = {};
    for (int p = 0; p < devices_->number_of_partitions(); ++p)
      fields[p] = {bonds[p], counts[p], devices_->partition(p).local_id.data(), max_bonds};
    exchange_fields(fields, max_bonds, true, false);
    exchange_fields(fields, max_bonds, false, false);
  }

  template <typename real>
  struct AtomValues {
    using Value = real;
    real* first;
    real* second;
    int stride;

    __device__ real& at(int i, int d) const
    {
      return d && second ? second[i] : first[i + static_cast<size_t>(stride) * d];
    }

    __device__ real read(int i, int d) const { return at(i, d); }

    __device__ void write(int i, int d, real value, bool add) const
    {
      real& x = at(i, d);
      x = add ? x + value : value;
    }
  };

  template <typename real>
  struct StateValues {
    using Value = real;
    using Field = real AtomBondStateT<real>::*;
    AtomBondStateT<real>* state;
    Field field;

    __device__ real read(int i, int) const { return state[i].*field; }

    __device__ void write(int i, int, real value, bool add) const
    {
      real& x = state[i].*field;
      x = add ? x + value : value;
    }
  };

  template <typename real>
  struct BondValues {
    struct Value {
      int id;
      real Cdbo, Cdbopi, Cdbopi2;
    };

    BondDataT<real>* bonds;
    const int* counts;
    const int* ids;
    int max_bonds;

    __device__ Value read(int i, int d) const
    {
      if (d >= counts[i])
        return {-1, 0, 0, 0};
      const auto& b = bonds[static_cast<size_t>(i) * max_bonds + d];
      return {ids[b.nbr], b.Cdbo, b.Cdbopi, b.Cdbopi2};
    }

    __device__ void write(int i, int d, Value value, bool add) const
    {
      if (d >= counts[i]) {
        if (value.id != -1)
          gpuTrap();
        return;
      }
      auto* row = bonds + static_cast<size_t>(i) * max_bonds;
      if (ids[row[d].nbr] != value.id) {
        d = 0;
        while (d < counts[i] && ids[row[d].nbr] != value.id)
          ++d;
        if (d == counts[i]) {
          gpuTrap();
          return;
        }
      }
      auto& b = row[d];
      b.Cdbo = add ? b.Cdbo + value.Cdbo : value.Cdbo;
      b.Cdbopi = add ? b.Cdbopi + value.Cdbopi : value.Cdbopi;
      b.Cdbopi2 = add ? b.Cdbopi2 + value.Cdbopi2 : value.Cdbopi2;
    }
  };

private:
  MultiGPU* devices_;
  GPU_Vector<unsigned char>* owner_[MultiGPU::max_partitions];
  GPU_Vector<unsigned char>* ghost_[MultiGPU::max_partitions];

  template <typename Field>
  void exchange_fields(const Field* fields, int width, bool reverse, bool outer)
  {
    using Value = typename Field::Value;
    MultiGPU& devices = *devices_;
    const int count = devices.number_of_partitions();
    const int layers = outer ? 4 : 2;
    const size_t bytes = sizeof(Value) * width;
    for (int p = 0; p < count; ++p) {
      const auto& part = devices.partition(p);
      const int owned = part.atom.number_of_atoms;
      if (!owned)
        continue;
      gpu_detail::Device_Guard guard(part.device_id);
      const auto& data = devices.exchange(p);
      const int outgoing = data.starts[layers];
      const int incoming = (outer ? part.num_local : part.num_centers) - owned;
      auto& owner = *owner_[p];
      auto& ghost = *ghost_[p];
      if (owner.size() < bytes * outgoing)
        owner.resize_reuse(bytes * outgoing);
      if (ghost.size() < bytes * incoming)
        ghost.resize_reuse(bytes * incoming);
      const int n = reverse ? incoming : outgoing;
      if (n) {
        auto* send = reverse ? ghost.data() : owner.data();
        gpu_reaxff_pack_field<<<(n - 1) / 128 + 1, 128, 0, devices.stream(p)>>>(
          n,
          width,
          fields[p],
          reverse ? nullptr : data.order.data(),
          owned,
          reinterpret_cast<Value*>(send));
        GPU_CHECK_KERNEL
      }
    }
    devices.synchronize();
    for (int p = 0; p < count; ++p) {
      const int owned = devices.local_atom(p).number_of_atoms;
      if (!owned)
        continue;
      const int adjacent[] = {(p + 1) % count, (p + count - 1) % count};
      int offset = 0;
      for (int k = 0; k < layers; ++k) {
        const int q = adjacent[k % 2];
        const auto& data = devices.exchange(q);
        const int n = data.size(k);
        if (!n)
          continue;
        auto* owner = owner_[q]->data() + bytes * data.starts[k];
        auto* ghost = ghost_[p]->data() + bytes * offset;
        const int to = reverse ? q : p;
        auto* receive = reverse ? owner : ghost;
        devices.transfer(reverse ? p : q, to, reverse ? ghost : owner, receive, bytes * n);
        gpu_detail::Device_Guard guard(devices.device_id(to));
        gpu_reaxff_unpack_field<<<(n - 1) / 128 + 1, 128, 0, devices.stream(to)>>>(
          n,
          width,
          fields[to],
          reverse ? data.order.data() + data.starts[k] : nullptr,
          owned + offset,
          reinterpret_cast<const Value*>(receive));
        GPU_CHECK_KERNEL
        offset += n;
      }
    }
    devices.synchronize();
  }
};
