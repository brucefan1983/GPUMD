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

#include "distributed_fft.cuh"
#include "distributed_pppm.cuh"
#include "force/long_range/pppm_kernels.cuh"
#include "model/local_atoms.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/common.cuh"
#include <algorithm>

struct Mesh_Point {
  int center[3];
  float offset[3];
};

struct Mesh_Bounds {
  int left;
  int right;
  double squared_charge;
};

struct Mesh_Average {
  float value[7];
};

static __global__ void locate_points(
  int n,
  Box box,
  Distributed_FFT::Layout layout,
  const double* position,
  const float* charge,
  Mesh_Point* points,
  Mesh_Bounds* bounds,
  Neighbor_Error* error)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  Mesh_Point point;
  for (int d = 0; d < 3; ++d) {
    const double* h = box.cpu_h + 9 + 3 * d;
    double f = h[0] * position[i] + h[1] * position[n + i] + h[2] * position[2 * n + i];
    if (!isfinite(f)) {
      error->record(Neighbor_Error::Position, i, 0, 0);
      return;
    }
    f -= floor(f);
    const int size =
      d == layout.axis ? layout.nz : (d == (layout.axis + 1) % 3 ? layout.nx : layout.ny);
    const float s = f * size;
    point.center[d] = static_cast<int>(s + 0.5f);
    point.offset[d] = s - point.center[d];
  }

  int z = point.center[layout.axis] - layout.planes.begin;
  if (z < 0)
    z += layout.nz;
  if (2 * z > layout.nz + layout.planes.count)
    z -= layout.nz;
  point.center[layout.axis] = z;
  points[i] = point;
  if (z < 2)
    atomicMax(&bounds->left, 2 - z);
  if (z + 3 > layout.planes.count)
    atomicMax(&bounds->right, z + 3 - layout.planes.count);
  if (charge)
    atomicAdd(&bounds->squared_charge, double(charge[i]) * charge[i]);
}

static __global__ void add_planes(int n, const gpufftComplex* incoming, gpufftComplex* grid)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    grid[i].x += incoming[i].x;
}

template <int fields>
static __global__ void mesh_values(
  int n,
  Distributed_FFT::Layout layout,
  Mesh_Bounds bounds,
  const Mesh_Point* points,
  gpufftComplex* grid,
  gpufftComplex* halo,
  Reciprocal_Atoms atoms,
  bool vdw,
  float alpha,
  Mesh_Average average)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const Mesh_Point point = points[i];
  const float source = vdw ? atoms.C6[i] : atoms.charge[i];
  const int axis = layout.axis;
  const int x = (axis + 1) % 3;
  const int y = (axis + 2) % 3;
  const int planes = layout.planes.count;
  const int halo_size = (bounds.left + bounds.right) * layout.plane_size();
  float weight[3][5];
  pppm_weights(point.offset[0], point.offset[1], point.offset[2], weight[0], weight[1], weight[2]);
  int offset[3][5];
  for (int j = 0; j < 5; ++j) {
    offset[x][j] = get_index_within_mesh(layout.nx, point.center[x] + j - 2);
    offset[y][j] = get_index_within_mesh(layout.ny, point.center[y] + j - 2) * layout.nx;
    int z = point.center[axis] + j - 2;
    if (z < 0)
      z += planes + bounds.left;
    else if (z >= planes)
      z += bounds.left;
    offset[axis][j] = z * layout.plane_size();
  }
  float values[10] = {};
  for (int j = 0; j < 5; ++j) {
    for (int k = 0; k < 5; ++k) {
      for (int l = 0; l < 5; ++l) {
        const float W = weight[0][j] * weight[1][k] * weight[2][l];
        const int node = offset[0][j] + offset[1][k] + offset[2][l];
        const bool local = node < layout.grid_size();
        auto* data = local ? grid + node : halo + (node - layout.grid_size());
        if (fields == 0) {
          atomicAdd(&data->x, source * W);
        } else {
          const int stride = local ? layout.grid_size() : halo_size;
          for (int m = 0; m < fields; ++m)
            values[m] += W * data[m * stride].x;
        }
      }
    }
  }
  if (fields == 0)
    return;

  const float prefactor = vdw ? 1.0f : K_C_SP;
  const float factor = prefactor * source;
  float* D = vdw ? atoms.D_C6 : atoms.D_real;
  D[i] = 2.0f * prefactor * values[0];
  for (int d = 0; d < 3; ++d)
    atoms.force[i + d * atoms.stride] += 2.0f * factor * values[d + 1];
  const int order[9] = {0, 1, 2, 3, 5, 4, 3, 5, 4};
  for (int d = 0; d < 9; ++d) {
    const int j = order[d];
    atoms.virial[i + d * atoms.stride] += fields == 10 ? factor * values[4 + j] : average.value[j];
  }
  atoms.potential[i] += fields == 10 ? factor * values[0] : average.value[6];
  if (vdw) {
    const float alpha2 = alpha * alpha;
    const float alpha6 = alpha2 * alpha2 * alpha2;
    atoms.potential[i] += double(alpha6) * source * source / 12.0;
    D[i] += alpha6 * source / 6.0f;
  }
}

template <bool per_atom>
static __global__ void evaluate_modes(
  PPPM::Para para, Distributed_FFT::Layout layout, bool vdw, gpufftComplex* mesh, double* totals)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = layout.spectrum_size();
  const int t = threadIdx.x;
  __shared__ double sum[7][128];
  if (!per_atom) {
    for (int d = 0; d < 7; ++d)
      sum[d][t] = 0.0;
  }
  if (i < n) {
    const int line = layout.lines.begin + i / layout.nz;
    int k[3];
    k[(layout.axis + 1) % 3] = line % layout.nx;
    k[(layout.axis + 2) % 3] = line / layout.nx;
    k[layout.axis] = i % layout.nz;
    DispersionMode dispersion;
    const auto mode = pppm_mode(para, k[0], k[1], k[2], vdw ? &dispersion : nullptr, !vdw);
    const float x = mode.kx;
    const float y = mode.ky;
    const float z = mode.kz;
    const float ksq = x * x + y * y + z * z;
    const float G = vdw ? dispersion.G : mode.G;
    const float H =
      vdw ? dispersion.H : (ksq == 0.0f ? 0.0f : G * (2.0f * para.alpha_factor + 2.0f / ksq));
    const gpufftComplex S = mesh[i];
    mesh[i] = {S.x * G, S.y * G};
    mesh[i + n] = {S.y * x * G, -S.x * x * G};
    mesh[i + 2 * n] = {S.y * y * G, -S.x * y * G};
    mesh[i + 3 * n] = {S.y * z * G, -S.x * z * G};
    const float B[6] = {
      G - H * x * x, G - H * y * y, G - H * z * z, -H * x * y, -H * y * z, -H * z * x};
    if (per_atom) {
      for (int d = 0; d < 6; ++d)
        mesh[i + (4 + d) * n] = {B[d] * S.x, B[d] * S.y};
    } else {
      const float ss = S.x * S.x + S.y * S.y;
      for (int d = 0; d < 6; ++d)
        sum[d][t] = B[d] * ss;
      sum[6][t] = G * ss;
    }
  }
  if (!per_atom) {
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
      if (t < step) {
        for (int d = 0; d < 7; ++d)
          sum[d][t] += sum[d][t + step];
      }
      __syncthreads();
    }
    if (t < 7)
      atomicAdd(totals + t, sum[t][0]);
  }
}

struct Distributed_PPPM::Mesh {
  struct Workspace {
    GPU_Vector<Mesh_Point> points;
    GPU_Vector<Mesh_Bounds> bounds;
    GPU_Vector<gpufftComplex> halo;
    GPU_Vector<double> totals;
    GPU_Event totals_ready;
  };

  PPPM::Para para = {};
  std::unique_ptr<Distributed_FFT> fft;
  Workspace work[MultiGPU::max_partitions];
  GPU_Pinned_Vector<Mesh_Bounds> extent;
  GPU_Pinned_Vector<double> host_totals;
  int fields = 0;

  void locate(MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms, const char* label);
  void exchange(MultiGPU& devices, bool reverse);
  void channel(MultiGPU& devices, const Reciprocal_Atoms* atoms, bool vdw);
};

void Distributed_PPPM::Mesh::locate(
  MultiGPU& devices, const Box& box, const Reciprocal_Atoms* atoms, const char* label)
{
  const int count = devices.number_of_partitions();
  if (!extent.size()) {
    extent.resize(count);
    host_totals.resize(7 * count);
  }
  for (int p = 0; p < count; ++p) {
    auto& w = work[p];
    auto& atom = devices.local_atom(p);
    const int n = atom.number_of_atoms;
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const auto stream = devices.stream(p);
    if (!w.bounds.size()) {
      w.bounds.resize(1);
      w.totals.resize(7);
      w.totals_ready.create(devices.device_id(p));
    }
    CHECK(gpuMemsetAsync(w.bounds.data(), 0, sizeof(Mesh_Bounds), stream));
    if (n) {
      if (w.points.size() < static_cast<size_t>(n))
        w.points.resize(n);
      locate_points<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        box,
        fft->layout(p),
        atom.position_per_atom.data(),
        label ? atoms[p].charge : nullptr,
        w.points.data(),
        w.bounds.data(),
        neighbor_error_buffer());
      GPU_CHECK_KERNEL
    }
    w.bounds.copy_to_host_async(extent.data() + p, stream);
  }
  double squared_charge = 0.0;
  for (int p = 0; p < count; ++p) {
    auto& w = work[p];
    devices.partition(p).stream.synchronize();
    squared_charge += extent[p].squared_charge;
    const size_t size =
      static_cast<size_t>(extent[p].left + extent[p].right) * fft->layout(p).plane_size() * fields;
    if (w.halo.size() < size) {
      gpu_detail::Device_Guard guard(devices.device_id(p));
      w.halo.resize(size);
    }
  }
  if (label)
    para.print_force_error(devices.number_of_atoms(), box, squared_charge, label);
}

void Distributed_PPPM::Mesh::exchange(MultiGPU& devices, bool reverse)
{
  devices.order_partition_streams();
  const int count = devices.number_of_partitions();
  for (int p = 0; p < count; ++p) {
    const auto& layout = fft->layout(p);
    const auto& bounds = extent[p];
    const int layers = bounds.left + bounds.right;
    const int plane = layout.plane_size();
    for (int slot = 0; slot < layers;) {
      const bool left = slot < bounds.left;
      const int remaining = (left ? bounds.left : layers) - slot;
      const int index = layout.planes.begin + (left ? 0 : layout.planes.count) + slot - bounds.left;
      const int global = (index + layout.nz) % layout.nz;
      const int q = ((global + 1) * count - 1) / layout.nz;
      const auto& owner = fft->layout(q);
      const int first = global - owner.planes.begin;
      const int planes = std::min(remaining, owner.planes.count - first);
      auto* halo = work[p].halo.data() + slot * plane;
      auto* grid = fft->grid(q) + first * plane;
      const int n = planes * plane;
      const size_t bytes = sizeof(gpufftComplex) * n;
      gpu_detail::Device_Guard guard(devices.device_id(reverse ? p : q));
      if (reverse) {
        for (int m = 0; m < fields; ++m)
          devices.receive(q, p, grid + m * owner.grid_size(), halo + m * layers * plane, bytes);
      } else {
        auto* incoming = fft->spectrum(q);
        devices.receive(p, q, halo, incoming, bytes);
        add_planes<<<(n - 1) / 128 + 1, 128, 0, devices.stream(q)>>>(n, incoming, grid);
        GPU_CHECK_KERNEL
      }
      slot += planes;
    }
  }
}

void Distributed_PPPM::Mesh::channel(MultiGPU& devices, const Reciprocal_Atoms* atoms, bool vdw)
{
  const int count = devices.number_of_partitions();
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const auto stream = local.stream;
    const auto& layout = fft->layout(p);
    auto& w = work[p];
    const int n = devices.local_atom(p).number_of_atoms;
    CHECK(gpuMemsetAsync(fft->grid(p), 0, sizeof(gpufftComplex) * layout.grid_size(), stream));
    const size_t halo = static_cast<size_t>(extent[p].left + extent[p].right) * layout.plane_size();
    if (halo)
      CHECK(gpuMemsetAsync(w.halo.data(), 0, sizeof(gpufftComplex) * halo, stream));
    if (n) {
      mesh_values<0><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft->grid(p),
        w.halo.data(),
        atoms[p],
        vdw,
        para.alpha,
        Mesh_Average{});
      GPU_CHECK_KERNEL
    }
  }
  exchange(devices, false);
  fft->forward();
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    const auto stream = local.stream;
    const auto& layout = fft->layout(p);
    const int blocks = (layout.spectrum_size() - 1) / 128 + 1;
    if (fields == 10) {
      evaluate_modes<true>
        <<<blocks, 128, 0, stream>>>(para, layout, vdw, fft->spectrum(p), nullptr);
    } else {
      work[p].totals.fill_async(0.0, stream);
      evaluate_modes<false>
        <<<blocks, 128, 0, stream>>>(para, layout, vdw, fft->spectrum(p), work[p].totals.data());
    }
    GPU_CHECK_KERNEL
    if (fields == 4) {
      work[p].totals.copy_to_host_async(host_totals.data() + 7 * p, stream);
      work[p].totals_ready.record_on_current_device(stream);
    }
  }
  fft->inverse();
  exchange(devices, true);
  Mesh_Average average = {};
  if (fields == 4) {
    double sum[7] = {};
    for (int p = 0; p < count; ++p) {
      work[p].totals_ready.synchronize();
      for (int d = 0; d < 7; ++d)
        sum[d] += host_totals[7 * p + d];
    }
    const float scale = (vdw ? 1.0f : K_C_SP) / devices.number_of_atoms();
    for (int d = 0; d < 7; ++d)
      average.value[d] = scale * sum[d];
  }
  for (int p = 0; p < count; ++p) {
    const int n = devices.local_atom(p).number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(devices.device_id(p));
    const auto stream = devices.stream(p);
    const auto& layout = fft->layout(p);
    auto& w = work[p];
    if (fields == 10) {
      mesh_values<10><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft->grid(p),
        w.halo.data(),
        atoms[p],
        vdw,
        para.alpha,
        average);
    } else {
      mesh_values<4><<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        n,
        layout,
        extent[p],
        w.points.data(),
        fft->grid(p),
        w.halo.data(),
        atoms[p],
        vdw,
        para.alpha,
        average);
    }
    GPU_CHECK_KERNEL
  }
  devices.order_partition_streams();
}

Distributed_PPPM::Distributed_PPPM() = default;
Distributed_PPPM::~Distributed_PPPM() = default;

void Distributed_PPPM::compute(
  MultiGPU& devices,
  const Box& box,
  const Reciprocal_Atoms* atoms,
  float alpha,
  bool need_peratom_virial,
  double mesh_spacing,
  bool has_charge,
  bool has_vdw)
{
  if (!mesh_)
    mesh_.reset(new Mesh);
  auto& mesh = *mesh_;
  const bool first = !mesh.fft;
  const int fields = need_peratom_virial ? 10 : 4;
  mesh.para.alpha = alpha;
  mesh.para.alpha_factor = 0.25f / (alpha * alpha);
  if (mesh.para.update_mesh(box, mesh_spacing) || fields != mesh.fields) {
    if (mesh.fft) {
      for (int p = 0; p < devices.number_of_partitions(); ++p)
        devices.partition(p).stream.synchronize();
      mesh.fft.reset();
    }
    mesh.fft.reset(new Distributed_FFT(devices, mesh.para.K, fields));
    mesh.fields = fields;
  }
  if (first)
    mesh.para.print_mesh(
      box, mesh_spacing, has_vdw ? (has_charge ? "PPPM charge-vdW" : "PPPM vdW") : "PPPM");
  mesh.locate(
    devices, box, atoms, first && has_charge ? (has_vdw ? "PPPM charge" : "PPPM") : nullptr);
  if (has_charge)
    mesh.channel(devices, atoms, false);
  if (has_vdw)
    mesh.channel(devices, atoms, true);
}
