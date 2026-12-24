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
The force constant potential (FCP)

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "fcp.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <vector>

std::vector<std::string> fcp_parameter_files(const char* filename)
{
  std::ifstream input(filename);
  int order, heat_order;
  std::string header, path;
  if (!std::getline(input, header) || !(input >> order >> heat_order >> path))
    PRINT_INPUT_ERROR("Reading error for force constant potential.");
  std::vector<std::string> files{path + "/r0.in"};
  for (int n = 2; n <= std::min(6, std::max(2, order)); ++n) {
    files.push_back(path + "/fcs_order" + std::to_string(n) + ".in");
    files.push_back(path + "/clusters_order" + std::to_string(n) + ".in");
  }
  return files;
}

static FILE* open_fcp_file(const std::string& path)
{
  FILE* fid = my_fopen(path.c_str(), "r");
  printf("    Reading data from %s\n", path.c_str());
  return fid;
}

static int read_force_constants(const std::string& path, int order, std::vector<float>& phi)
{
  const auto name = "fcs_order" + std::to_string(order) + ".in";
  const auto error = "Reading error for " + name + ".";
  FILE* file = open_fcp_file(path + "/" + name);
  int count;
  PRINT_SCANF_ERROR(fscanf(file, "%d", &count), 1, error.c_str());
  if (count <= 0)
    PRINT_INPUT_ERROR("number of force constant matrix should > 0.");

  int elements = 1;
  std::string format;
  for (int i = 0; i < order; ++i) {
    elements *= 3;
    format += "%*d";
  }
  format += "%f";
  if (count > std::numeric_limits<int>::max() / elements)
    PRINT_INPUT_ERROR(
      ("Too many force constant matrix elements for order " + std::to_string(order) + ".").c_str());
  phi.resize(size_t(count) * elements);
  for (auto& value : phi)
    PRINT_SCANF_ERROR(fscanf(file, format.c_str(), &value), 1, error.c_str());
  fclose(file);
  return count;
}

static void read_clusters(
  const std::string& path,
  int order,
  int num_fcs,
  const Box& box,
  int N,
  const float* r0,
  double& rc,
  bool distributed,
  Host_Clusters& clusters)
{
  const auto name = "clusters_order" + std::to_string(order) + ".in";
  const auto error = "Reading error for " + name + ".";
  FILE* file = open_fcp_file(path + "/" + name);
  int count;
  PRINT_SCANF_ERROR(fscanf(file, "%d", &count), 1, error.c_str());
  if (count <= 0)
    PRINT_INPUT_ERROR("number of clusters should > 0.");

  for (int d = 0; d < order; ++d)
    clusters.atom[d].resize(count);
  clusters.index.resize(count);
  if (order < 4) {
    clusters.xij.resize(count);
    clusters.yij.resize(count);
    clusters.zij.resize(count);
  } else {
    clusters.weight.resize(count);
  }

  for (int c = 0; c < count; ++c) {
    int repetitions = 1;
    int factor = 1;
    for (int d = 0; d < order; ++d) {
      int& id = clusters.atom[d][c];
      PRINT_SCANF_ERROR(fscanf(file, "%d", &id), 1, error.c_str());
      if (id < 0 || id >= N)
        PRINT_INPUT_ERROR(("Atom index out of bounds in " + name + ".").c_str());
      if (order >= 4 && d > 0) {
        const int previous = clusters.atom[d - 1][c];
        if (id < previous)
          PRINT_INPUT_ERROR(("Atom indices must be sorted in " + name + ".").c_str());
        repetitions = id == previous ? repetitions + 1 : 1;
        factor *= repetitions;
      }
    }
    int& index = clusters.index[c];
    PRINT_SCANF_ERROR(fscanf(file, "%d", &index), 1, error.c_str());
    if (index < 0 || index >= num_fcs)
      PRINT_INPUT_ERROR("idx_fcs < 0 or >= num_fcs");
    if (order >= 4) {
      clusters.weight[c] = 1.0f / factor;
      if (!distributed)
        continue;
    }

    const int centers = order < 4 ? 1 : order - 1;
    const int sites = distributed ? order : 2;
    for (int a = 0; a < centers; ++a) {
      const int i = clusters.atom[a][c];
      for (int b = a + 1; b < sites; ++b) {
        const int j = clusters.atom[b][c];
        double dx = r0[j] - r0[i];
        double dy = r0[j + N] - r0[i + N];
        double dz = r0[j + N * 2] - r0[i + N * 2];
        apply_mic(box, dx, dy, dz);
        if (order == 2 || distributed) {
          const double span = std::sqrt(dx * dx + dy * dy + dz * dz);
          rc = std::max(rc, order == 2 ? span : 0.5 * span);
        }
        if (order < 4 && b == 1) {
          clusters.xij[c] = dx / order;
          clusters.yij[c] = dy / order;
          clusters.zij[c] = dz / order;
        }
      }
    }
  }
  fclose(file);
}

static void upload_clusters(int order, const Host_Clusters& src, FCP_Clusters& dst)
{
  for (int d = 0; d < order; ++d)
    dst.atom[d].assign(src.atom[d]);
  dst.index.assign(src.index);
  if (order < 4) {
    dst.xij.assign(src.xij);
    dst.yij.assign(src.yij);
    dst.zij.assign(src.zij);
  } else {
    dst.weight.assign(src.weight);
  }
}

static void resize_workspace(FCP_Data& data, int n)
{
  if (data.u.size() != static_cast<size_t>(3 * n)) {
    data.u.resize_reuse(3 * n);
    data.pfv.resize_reuse(13 * n);
  }
}

FCP::FCP(FILE* fid, const int num_types, const int N, const Box& box, bool distributed)
{
  printf("Use the %d-element force constant potential with element(s):", num_types);
  for (int n = 0; n < num_types; ++n) {
    char atom_symbol[100];
    int count = fscanf(fid, "%99s", atom_symbol);
    PRINT_SCANF_ERROR(count, 1, "Reading error for FCP potential.");
    printf(" %s", atom_symbol);
  }
  printf("\n");

  // get the highest order of the force constants
  int order;
  int count = fscanf(fid, "%d%d", &order, &heat_order_);
  PRINT_SCANF_ERROR(count, 2, "Reading error for force constant potential.");

  printf("    up to order-%d.\n", order);
  printf("    and compute heat current up to order-%d.\n", heat_order_);
  if (heat_order_ != 2 && heat_order_ != 3) {
    PRINT_INPUT_ERROR("heat current order should be 2 or 3.");
  }

  // get the path of the files related to the force constants
  char path[4096];
  count = fscanf(fid, "%4095s", path);
  PRINT_SCANF_ERROR(count, 1, "Reading error for force constant potential.");
  file_path_ = path;
  printf("    Use the force constant data in %s.\n", file_path_.c_str());

  if (N <= 0 || N > std::numeric_limits<int>::max() / 13) {
    PRINT_INPUT_ERROR("Too many atoms for the FCP array indices.");
  }
  std::vector<float> r0(static_cast<size_t>(N) * 3);
  read_r0(N, r0);
  if (!distributed) {
    partitions_.resize(1);
    resize_workspace(partitions_[0], N);
    partial_forces_.resize(1);
    partial_forces_[0].resize(3);
    partitions_[0].r0.assign(r0);
  }

  for (int n = 2; n <= std::min(6, std::max(2, order)); ++n) {
    auto& clusters = model_[n];
    const int num_fcs = read_force_constants(file_path_, n, clusters.phi);
    if (!distributed) {
      partitions_[0].clusters[n].phi.assign(clusters.phi);
      std::vector<float>().swap(clusters.phi);
    }
    read_clusters(file_path_, n, num_fcs, box, N, r0.data(), rc, distributed, clusters);
    if (!distributed) {
      upload_clusters(n, clusters, partitions_[0].clusters[n]);
      clusters = {};
      if (n == 3)
        std::vector<float>().swap(r0);
    }
  }
  if (distributed)
    r0_.swap(r0);
}

FCP::~FCP() = default;

double FCP::partition_cutoff() const { return rc > 0.0 ? rc : NEIGHBOR_SKIN; }

void FCP::read_r0(const int N, std::vector<float>& r0)
{
  FILE* fid = my_fopen((file_path_ + "/r0.in").c_str(), "r");

  for (int n = 0; n < N; n++) {
    int count = fscanf(fid, "%f%f%f", &r0[n], &r0[n + N], &r0[n + N * 2]);
    PRINT_SCANF_ERROR(count, 3, "Reading error for r0.in.");
  }
  fclose(fid);
  printf("    Data in r0.in have been read in.\n");
}

// potential, force, and virial from the second-order force constants
static __global__ void gpu_find_force_fcp2(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_index,
  const float* g_phi,
  const float* __restrict__ g_u,
  const float* g_xij2,
  const float* g_yij2,
  const float* g_zij2,
  float* g_pfv)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int index = g_index[nc];
  const float xij2 = g_xij2[nc];
  const float yij2 = g_yij2[nc];
  const float zij2 = g_zij2[nc];

  // for virial tensor
  const int x[3] = {4, 7, 8};
  const int y[3] = {10, 5, 9};
  const int z[3] = {11, 12, 6};

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      const int ab = a * 3 + b;
      const int ia = i + a * N;
      const int jb = j + b * N;
      const float phi = g_phi[index * 9 + ab];
      const float uia = g_u[ia];
      const float ujb = g_u[jb];

      // potential
      atomicAdd(&g_pfv[i], 0.5f * phi * uia * ujb);
      // force
      atomicAdd(&g_pfv[ia + N], -phi * ujb);
      // virial tensor
      atomicAdd(&g_pfv[i + N * x[a]], xij2 * phi * ujb);
      atomicAdd(&g_pfv[i + N * y[a]], yij2 * phi * ujb);
      atomicAdd(&g_pfv[i + N * z[a]], zij2 * phi * ujb);
    }
}

// potential and force from the third-order force constants
static __global__ void gpu_find_force_fcp3(
  const int heat_order,
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_index,
  const float* g_phi,
  const float* __restrict__ g_u,
  const float* g_xij3,
  const float* g_yij3,
  const float* g_zij3,
  float* g_pfv)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int index = g_index[nc];
  const float xij3 = g_xij3[nc];
  const float yij3 = g_yij3[nc];
  const float zij3 = g_zij3[nc];

  const float one_over_factorial3 = 1.0f / 6.0f;

  // for virial tensor
  const int x[3] = {4, 7, 8};
  const int y[3] = {10, 5, 9};
  const int z[3] = {11, 12, 6};

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c) {
        const int abc = a * 9 + b * 3 + c;
        const int ia = i + a * N;
        const int jb = j + b * N;
        const int kc = k + c * N;
        const float phi = g_phi[index * 27 + abc];
        const float uia = g_u[ia];
        const float ujb = g_u[jb];
        const float ukc = g_u[kc];

        const float phi_ujb_ukc = phi * ujb * ukc;
        // potential
        atomicAdd(&g_pfv[i], one_over_factorial3 * phi_ujb_ukc * uia);
        // force
        atomicAdd(&g_pfv[ia + N], -0.5f * phi_ujb_ukc);
        // virial tensor
        if (heat_order == 3) {
          atomicAdd(&g_pfv[i + N * x[a]], xij3 * phi_ujb_ukc);
          atomicAdd(&g_pfv[i + N * y[a]], yij3 * phi_ujb_ukc);
          atomicAdd(&g_pfv[i + N * z[a]], zij3 * phi_ujb_ukc);
        }
      }
}

// potential and force from the fourth-order force constants
static __global__ void gpu_find_force_fcp4(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_l,
  const int* g_index,
  const float* g_weight,
  const float* g_phi,
  const float* __restrict__ g_u,
  float* g_pf)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int l = g_l[nc];
  const int index = g_index[nc];
  const float weight = g_weight[nc];

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 3; ++d) {
          const int abcd = a * 27 + b * 9 + c * 3 + d;
          const int ia = i + a * N;
          const int jb = j + b * N;
          const int kc = k + c * N;
          const int ld = l + d * N;
          const float phi = weight * g_phi[index * 81 + abcd];
          const float uia = g_u[ia];
          const float ujb = g_u[jb];
          const float ukc = g_u[kc];
          const float uld = g_u[ld];
          atomicAdd(&g_pf[i], phi * uia * ujb * ukc * uld);
          atomicAdd(&g_pf[ia + N], -phi * ujb * ukc * uld);
          atomicAdd(&g_pf[jb + N], -phi * uia * ukc * uld);
          atomicAdd(&g_pf[kc + N], -phi * uia * ujb * uld);
          atomicAdd(&g_pf[ld + N], -phi * uia * ujb * ukc);
        }
}

// potential and force from the fifth-order force constants
static __global__ void gpu_find_force_fcp5(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_l,
  const int* g_m,
  const int* g_index,
  const float* g_weight,
  const float* g_phi,
  const float* __restrict__ g_u,
  float* g_pf)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int l = g_l[nc];
  const int m = g_m[nc];
  const int index = g_index[nc];
  const float weight = g_weight[nc];

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 3; ++d)
          for (int e = 0; e < 3; ++e) {
            const int abcde = a * 81 + b * 27 + c * 9 + d * 3 + e;
            const int ia = i + a * N;
            const int jb = j + b * N;
            const int kc = k + c * N;
            const int ld = l + d * N;
            const int me = m + e * N;
            const float phi = weight * g_phi[index * 243 + abcde];
            const float uia = g_u[ia];
            const float ujb = g_u[jb];
            const float ukc = g_u[kc];
            const float uld = g_u[ld];
            const float ume = g_u[me];
            atomicAdd(&g_pf[i], phi * uia * ujb * ukc * uld * ume);
            atomicAdd(&g_pf[ia + N], -phi * ujb * ukc * uld * ume);
            atomicAdd(&g_pf[jb + N], -phi * uia * ukc * uld * ume);
            atomicAdd(&g_pf[kc + N], -phi * uia * ujb * uld * ume);
            atomicAdd(&g_pf[ld + N], -phi * uia * ujb * ukc * ume);
            atomicAdd(&g_pf[me + N], -phi * uia * ujb * ukc * uld);
          }
}

// potential and force from the sixth-order force constants
static __global__ void gpu_find_force_fcp6(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_l,
  const int* g_m,
  const int* g_n,
  const int* g_index,
  const float* g_weight,
  const float* g_phi,
  const float* __restrict__ g_u,
  float* g_pf)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int l = g_l[nc];
  const int m = g_m[nc];
  const int n = g_n[nc];
  const int index = g_index[nc];
  const float weight = g_weight[nc];

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 3; ++d)
          for (int e = 0; e < 3; ++e)
            for (int f = 0; f < 3; ++f) {
              const int abcdef = a * 243 + b * 81 + c * 27 + d * 9 + e * 3 + f;
              const int ia = i + a * N;
              const int jb = j + b * N;
              const int kc = k + c * N;
              const int ld = l + d * N;
              const int me = m + e * N;
              const int nf = n + f * N;
              const float phi = weight * g_phi[index * 729 + abcdef];
              const float uia = g_u[ia];
              const float ujb = g_u[jb];
              const float ukc = g_u[kc];
              const float uld = g_u[ld];
              const float ume = g_u[me];
              const float unf = g_u[nf];
              atomicAdd(&g_pf[i], phi * uia * ujb * ukc * uld * ume * unf);
              atomicAdd(&g_pf[ia + N], -phi * ujb * ukc * uld * ume * unf);
              atomicAdd(&g_pf[jb + N], -phi * uia * ukc * uld * ume * unf);
              atomicAdd(&g_pf[kc + N], -phi * uia * ujb * uld * ume * unf);
              atomicAdd(&g_pf[ld + N], -phi * uia * ujb * ukc * ume * unf);
              atomicAdd(&g_pf[me + N], -phi * uia * ujb * ukc * uld * unf);
              atomicAdd(&g_pf[nf + N], -phi * uia * ujb * ukc * uld * ume);
            }
}

// get the displacement (u=r-r0)
static __global__ void
gpu_get_u(const int N, const double* x, const double* y, const double* z, const float* r0, float* u)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    u[n] = x[n] - r0[n];
    u[n + N] = y[n] - r0[n + N];
    u[n + N * 2] = z[n] - r0[n + N + N];
  }
}

// save potential (p), force (f), and virial (v)
static __global__ void gpu_save_pfv(
  const int N,
  const int owned,
  const float* pfv,
  double* p,
  double* fx,
  double* fy,
  double* fz,
  double* v)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < owned) {
    p[n] = pfv[n];              // potential energy
    fx[n] = pfv[n + N];         // fx
    fy[n] = pfv[n + N * 2];     // fy
    fz[n] = pfv[n + N * 3];     // fz
    for (int m = 0; m < 9; ++m) // virial tensor
    {
      v[n + owned * m] = pfv[n + N * (m + 4)];
    }
  }
}

// get the total force
static __global__ void gpu_sum_force(int N, const double* force, double* g_f)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const double* component = force + bid * N;
  __shared__ double s_f[1024];
  double f = 0.0;
  for (int n = tid; n < N; n += blockDim.x)
    f += component[n];
  s_f[tid] = f;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_f[tid] += s_f[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_f[bid] = s_f[0];
  }
}

// correct the total force
static __global__ void
gpu_correct_force(int N, double one_over_N, double* force, const double* device_sum, double3 sum)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    if (device_sum) {
      sum.x = device_sum[0];
      sum.y = device_sum[1];
      sum.z = device_sum[2];
    }
    force[i] -= sum.x * one_over_N;
    force[i + N] -= sum.y * one_over_N;
    force[i + 2 * N] -= sum.z * one_over_N;
  }
}

void FCP::compute_raw(FCP_Data& data, const Force_Domain& domain, double* total_force)
{
  const int number_of_atoms = domain.num_local;
  const int owned = domain.num_owned;
  const int block_size = 1024;

  gpu_get_u<<<(number_of_atoms - 1) / block_size + 1, block_size, 0, domain.stream>>>(
    number_of_atoms,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    data.r0.data(),
    data.u.data());
  GPU_CHECK_KERNEL

  data.pfv.fill_async(0.0f, domain.stream);

  if (data.clusters[2].index.size()) {
    const auto& clusters = data.clusters[2];
    const int count = clusters.index.size();
    gpu_find_force_fcp2<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.index.data(),
      clusters.phi.data(),
      data.u.data(),
      clusters.xij.data(),
      clusters.yij.data(),
      clusters.zij.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[3].index.size()) {
    const auto& clusters = data.clusters[3];
    const int count = clusters.index.size();
    gpu_find_force_fcp3<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      heat_order_,
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.index.data(),
      clusters.phi.data(),
      data.u.data(),
      clusters.xij.data(),
      clusters.yij.data(),
      clusters.zij.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[4].index.size()) {
    const auto& clusters = data.clusters[4];
    const int count = clusters.index.size();
    gpu_find_force_fcp4<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.atom[3].data(),
      clusters.index.data(),
      clusters.weight.data(),
      clusters.phi.data(),
      data.u.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[5].index.size()) {
    const auto& clusters = data.clusters[5];
    const int count = clusters.index.size();
    gpu_find_force_fcp5<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.atom[3].data(),
      clusters.atom[4].data(),
      clusters.index.data(),
      clusters.weight.data(),
      clusters.phi.data(),
      data.u.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[6].index.size()) {
    const auto& clusters = data.clusters[6];
    const int count = clusters.index.size();
    gpu_find_force_fcp6<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.atom[3].data(),
      clusters.atom[4].data(),
      clusters.atom[5].data(),
      clusters.index.data(),
      clusters.weight.data(),
      clusters.phi.data(),
      data.u.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  gpu_save_pfv<<<(owned - 1) / block_size + 1, block_size, 0, domain.stream>>>(
    number_of_atoms,
    owned,
    data.pfv.data(),
    domain.potential,
    domain.force,
    domain.force + owned,
    domain.force + 2 * owned,
    domain.virial);

  GPU_CHECK_KERNEL

  gpu_sum_force<<<3, 1024, 0, domain.stream>>>(owned, domain.force, total_force);
  GPU_CHECK_KERNEL
}

static void
correct_force(const Force_Domain& domain, int total, const double* device_sum, double3 sum)
{
  const int owned = domain.num_owned;
  gpu_correct_force<<<(owned - 1) / 128 + 1, 128, 0, domain.stream>>>(
    owned, 1.0 / total, domain.force, device_sum, sum);
  GPU_CHECK_KERNEL
}

void FCP::compute(const Force_Input& input)
{
  const auto domain = input.domain();
  auto& data = partitions_[0];
  compute_raw(data, domain, partial_forces_[0].data());
  correct_force(domain, input.number_of_atoms, partial_forces_[0].data(), {});
}

static void select_clusters(
  int order, int owned, const std::vector<int>& local, const Host_Clusters& src, FCP_Clusters& dst)
{
  if (!dst.phi.size())
    dst.phi.assign(src.phi);
  Host_Clusters selection;
  for (size_t i = 0; i < src.index.size(); ++i) {
    bool needed = false;
    for (int j = 0; j < (order < 4 ? 1 : order); ++j) {
      int id = local[src.atom[j][i]];
      if (id >= 0 && id < owned) {
        needed = true;
        break;
      }
    }
    if (!needed)
      continue;
    for (int j = 0; j < order; ++j) {
      int id = local[src.atom[j][i]];
      if (id < 0)
        PRINT_INPUT_ERROR("FCP cluster extends beyond the available ghost atoms.");
      selection.atom[j].push_back(id);
    }
    selection.index.push_back(src.index[i]);
    if (order < 4) {
      selection.xij.push_back(src.xij[i]);
      selection.yij.push_back(src.yij[i]);
      selection.zij.push_back(src.zij[i]);
    } else {
      selection.weight.push_back(src.weight[i]);
    }
  }
  upload_clusters(order, selection, dst);
}

void FCP::prepare_partition(FCP_Data& data)
{
  const int n = data.ids.size();
  const int total = r0_.size() / 3;
  local_index_.resize(total, -1);
  local_r0_.resize(3 * n);
  for (int i = 0; i < n; ++i) {
    const int id = data.ids[i];
    local_index_[id] = i;
    for (int d = 0; d < 3; ++d)
      local_r0_[i + n * d] = r0_[id + total * d];
  }
  resize_workspace(data, n);
  data.r0.assign(local_r0_);
  for (int order = 2; order <= 6; ++order)
    if (!model_[order].index.empty())
      select_clusters(order, data.owned, local_index_, model_[order], data.clusters[order]);
  for (int id : data.ids)
    local_index_[id] = -1;
  CHECK(gpuStreamSynchronize(nullptr));
}

void FCP::compute_partitions(MultiGPU& devices, Box& box, bool rebuilt)
{
  const int count = devices.number_of_partitions();
  partitions_.resize(count);
  partial_forces_.resize(count);
  for (int p = 0; p < count; ++p) {
    auto& part = devices.partition(p);
    if (!part.atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    auto& data = partitions_[p];
    if (rebuilt && devices.update_topology(p, data.owned, data.ids))
      prepare_partition(data);
    if (!partial_forces_[p].size())
      partial_forces_[p].resize(3);
    compute_raw(data, part.force_domain(box), partial_forces_[p].data());
  }
  double totals[3];
  devices.reduce_sum(partial_forces_.data(), totals, 3);
  const double3 sum = {totals[0], totals[1], totals[2]};
  for (int p = 0; p < count; ++p) {
    auto& part = devices.partition(p);
    if (!part.atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    correct_force(part.force_domain(box), devices.number_of_atoms(), nullptr, sum);
  }
}
