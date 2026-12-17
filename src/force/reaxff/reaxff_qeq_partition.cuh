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

#include "force/partition/exchange.cuh"
#include "reaxff_ffield.cuh"

namespace reaxff
{
template <typename real>
class PartitionQEq
{
  struct Local {
    int owned = 0, offset = 0;
    gpuStream_t stream = 0;
    DeviceParamsT<real> params{};
    GPU_Vector<SingleBodyParamsT<real>> sbp;
    GPU_Vector<TwoBodyParamsT<real>> tbp;
    GPU_Vector<LRTableEntryT<real>> table;
    GPU_Vector<int> nn, nbr;
    GPU_Vector<real> val, diag, inv, s, t, r_s, r_t, z_s, z_t, d_s, d_t, q_s, q_t, history, charge;
    GPU_Vector<float> exported;
    GPU_Vector<double> scalars;
    void reserve(const ForceFieldTyped<real>& f, int n);
    void select() const { CHECK(gpuSetDevice(nn.device_id())); }
    int grid() const;
    int spmv_grid() const;
    real* t_history() { return history.data() + size_t(owned) * QEQ_HIST_LEN; }
  };
  static constexpr int limit = Partition::max_partitions;
  Local local_[limit];
  ForceFieldTyped<real> f_;
  PartitionExchange<real> comm_;
  GPU_Vector<int> order_;
  GPU_Vector<real> saved_;
  int atoms_ = 0, parts_ = 0, history_ = 0;
  size_t generation_ = 0;
  void migrate(Partition::Step& step, bool save, const int* order);
  void prepare(Partition::Step& step);
  void read(double* result, int start, int count);

public:
  explicit PartitionQEq(const ForceFieldHost& ff);
  QEqResult solve(Partition::Step& step, const Box& box);
  const GPU_Vector<int>& counts(int p) const { return local_[p].nn; }
  const GPU_Vector<int>& neighbors(int p) const { return local_[p].nbr; }
  const GPU_Vector<real>& charge(int p) const { return local_[p].charge; }
  const GPU_Vector<float>& operator()(int p) const { return local_[p].exported; }
};
} // namespace reaxff
