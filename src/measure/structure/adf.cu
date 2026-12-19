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

/*-----------------------------------------------------------------------------------------------100
Calculate:
    Angular distribution function (ADF)

Major contributors:
  Yongchao Wu: Initial implementation.
  Zheyong Fan: Corrected bond-angle counting for different radial ranges.
--------------------------------------------------------------------------------------------------*/

#include "adf.cuh"
#include "force/neighbor.cuh"
#include "measure/parse_utilities.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <numeric>

namespace
{

static __global__ void gpu_find_adf_global(
  const int N,
  const int num_centers,
  const int* centers,
  const Box box,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  unsigned long long* adf,
  const int adf_bins,
  double rc_min,
  double rc_max)
{
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const double My_PI = 3.14159265358979323846;
  const double rc_min_sq = rc_min * rc_min;
  const double rc_max_sq = rc_max * rc_max;
  const double delta_theta = 180.0 / adf_bins;
  const double delta_theta_inv = 1.0 / delta_theta;

  if (row < num_centers) {
    const int i = centers ? centers[row] : row;
    const double x1 = x[i];
    const double y1 = y[i];
    const double z1 = z[i];
    const int i_neigh = NN[i];

    for (int jj = 0; jj < i_neigh; jj++) {
      const int j = NL[i + jj * N];
      double xij = x[j] - x1;
      double yij = y[j] - y1;
      double zij = z[j] - z1;
      apply_mic(box, xij, yij, zij);
      const double dij_sq = xij * xij + yij * yij + zij * zij;

      if (dij_sq > 0.0 && dij_sq >= rc_min_sq && dij_sq < rc_max_sq) {
        for (int kk = jj + 1; kk < i_neigh; kk++) {
          const int k = NL[i + kk * N];
          double xik = x[k] - x1;
          double yik = y[k] - y1;
          double zik = z[k] - z1;
          apply_mic(box, xik, yik, zik);
          const double dik_sq = xik * xik + yik * yik + zik * zik;
          if (dik_sq > 0.0 && dik_sq >= rc_min_sq && dik_sq < rc_max_sq) {
            const double cos_theta = (xij * xik + yij * yik + zij * zik) / sqrt(dij_sq * dik_sq);
            const double theta = acos(fmax(-1.0, fmin(1.0, cos_theta))) * 180.0 / My_PI;
            const int bin = static_cast<int>(floor(theta * delta_theta_inv));
            if (bin > adf_bins - 1) {
              atomicAdd(&adf[adf_bins - 1], 1ULL);
            } else {
              atomicAdd(&adf[bin], 1ULL);
            }
          }
        }
      }
    }
  }
}

static __global__ void gpu_find_adf_local(
  const int N,
  const int num_centers,
  const int* centers,
  const Box box,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  unsigned long long* adf,
  const int Ntriples,
  const int adf_bins,
  const int* type,
  const int* itype,
  const int* jtype,
  const int* ktype,
  const double* rc_min_j,
  const double* rc_max_j,
  const double* rc_min_k,
  const double* rc_max_k)
{
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const double My_PI = 3.14159265358979323846;
  const double delta_theta = 180.0 / adf_bins;
  const double delta_theta_inv = 1.0 / delta_theta;

  if (row < num_centers) {
    const int i = centers ? centers[row] : row;
    const double x1 = x[i];
    const double y1 = y[i];
    const double z1 = z[i];
    const int i_neigh = NN[i];
    const int i_type = type[i];
    for (int m = 0; m < Ntriples; m++) {
      if (i_type == itype[m]) {
        const bool same_jk_type = (jtype[m] == ktype[m]);
        const bool same_jk_selection =
          same_jk_type && rc_min_j[m] == rc_min_k[m] && rc_max_j[m] == rc_max_k[m];
        for (int jj = 0; jj < i_neigh; jj++) {
          const int j = NL[i + jj * N];
          const int j_type = type[j];
          if (j_type == jtype[m]) {
            double xij = x[j] - x1;
            double yij = y[j] - y1;
            double zij = z[j] - z1;
            apply_mic(box, xij, yij, zij);
            const double dij_sq = xij * xij + yij * yij + zij * zij;

            if (
              dij_sq > 0.0 && dij_sq >= rc_min_j[m] * rc_min_j[m] &&
              dij_sq < rc_max_j[m] * rc_max_j[m]) {
              const int kk_start = same_jk_selection ? (jj + 1) : 0;
              for (int kk = kk_start; kk < i_neigh; kk++) {
                const int k = NL[i + kk * N];
                const int k_type = type[k];
                if (k != j && k_type == ktype[m]) {
                  double xik = x[k] - x1;
                  double yik = y[k] - y1;
                  double zik = z[k] - z1;
                  apply_mic(box, xik, yik, zik);
                  const double dik_sq = xik * xik + yik * yik + zik * zik;
                  if (
                    dik_sq > 0.0 && dik_sq >= rc_min_k[m] * rc_min_k[m] &&
                    dik_sq < rc_max_k[m] * rc_max_k[m]) {
                    if (
                      same_jk_type && kk < jj && dij_sq >= rc_min_k[m] * rc_min_k[m] &&
                      dij_sq < rc_max_k[m] * rc_max_k[m] && dik_sq >= rc_min_j[m] * rc_min_j[m] &&
                      dik_sq < rc_max_j[m] * rc_max_j[m]) {
                      continue;
                    }
                    const double cos_theta =
                      (xij * xik + yij * yik + zij * zik) / sqrt(dij_sq * dik_sq);
                    const double theta = acos(fmax(-1.0, fmin(1.0, cos_theta))) * 180.0 / My_PI;
                    const int bin = static_cast<int>(floor(theta * delta_theta_inv));
                    if (bin > adf_bins - 1) {
                      atomicAdd(&adf[m * adf_bins + adf_bins - 1], 1ULL);
                    } else {
                      atomicAdd(&adf[m * adf_bins + bin], 1ULL);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

} // namespace

ADF::ADF(const std::vector<std::string>& tokens, Box& box, const int number_of_types)
{
  parse(tokens, box, number_of_types);
  action_name = "compute_adf";
}

void ADF::pre_run(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  if (!compute_) {
    return;
  }
  num_atoms_ = atom.number_of_atoms;
  adf_.assign(global_ ? adf_bins_ : adf_bins_ * num_triples_, 0);
  if (!multigpu_) {
    initialize_buffers(num_atoms_);
    cells_.resize(num_atoms_);
  }
  angle_.resize(adf_bins_);
  double delta_theta = 180.0 / adf_bins_;
  std::vector<double> r(adf_bins_ + 1);
  for (int i = 0; i < adf_bins_ + 1; i++) {
    r[i] = i * delta_theta;
  }
  for (int i = 1; i < adf_bins_ + 1; i++) {
    angle_[i - 1] = (r[i] + r[i - 1]) / 2;
  }

  fid_ = fopen("adf.out", "a");
};

void ADF::initialize_buffers(int n)
{
  if (global_) {
    adf_gpu_.resize(adf_bins_, 0);
  } else {
    adf_gpu_.resize(adf_bins_ * num_triples_, 0);
    itype_gpu_.resize(num_triples_);
    itype_gpu_.copy_from_host(itype_cpu_.data());
    jtype_gpu_.resize(num_triples_);
    jtype_gpu_.copy_from_host(jtype_cpu_.data());
    ktype_gpu_.resize(num_triples_);
    ktype_gpu_.copy_from_host(ktype_cpu_.data());
    rc_min_j_gpu_.resize(num_triples_);
    rc_min_j_gpu_.copy_from_host(rc_min_j_cpu_.data());
    rc_max_j_gpu_.resize(num_triples_);
    rc_max_j_gpu_.copy_from_host(rc_max_j_cpu_.data());
    rc_min_k_gpu_.resize(num_triples_);
    rc_min_k_gpu_.copy_from_host(rc_min_k_cpu_.data());
    rc_max_k_gpu_.resize(num_triples_);
    rc_max_k_gpu_.copy_from_host(rc_max_k_cpu_.data());
  }

  NN_.resize(n);
  NL_.resize(static_cast<size_t>(n) * 200);
}

void ADF::accumulate(
  Box& box,
  Structure_Cells& cells,
  const GPU_Vector<double>& position,
  const GPU_Vector<int>& type,
  int num_centers,
  const int* centers)
{
  const int n = type.size();
  const int BLOCK_SIZE = 64;
  int grid_size = (num_centers - 1) / BLOCK_SIZE + 1;
  find_neighbor(
    n, rc_max_, box, position, cells.scan, cells.counts, cells.offsets, cells.contents, NN_, NL_);

  if (global_) {
    gpu_find_adf_global<<<grid_size, BLOCK_SIZE>>>(
      n,
      num_centers,
      centers,
      box,
      NN_.data(),
      NL_.data(),
      position.data(),
      position.data() + n,
      position.data() + 2 * n,
      adf_gpu_.data(),
      adf_bins_,
      rc_min_,
      rc_max_);
    GPU_CHECK_KERNEL
  } else {
    gpu_find_adf_local<<<grid_size, BLOCK_SIZE>>>(
      n,
      num_centers,
      centers,
      box,
      NN_.data(),
      NL_.data(),
      position.data(),
      position.data() + n,
      position.data() + 2 * n,
      adf_gpu_.data(),
      num_triples_,
      adf_bins_,
      type.data(),
      itype_gpu_.data(),
      jtype_gpu_.data(),
      ktype_gpu_.data(),
      rc_min_j_gpu_.data(),
      rc_max_j_gpu_.data(),
      rc_min_k_gpu_.data(),
      rc_max_k_gpu_.data());
    GPU_CHECK_KERNEL
  }
}

void ADF::end_of_step(
  const int,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force&)
{

  if (!compute_) {
    return;
  }

  if ((step + 1) % num_interval_ != 0) {
    return;
  }

  if (box.is_small_box(rc_max_)) {
    PRINT_INPUT_ERROR("The box has a thickness <= 2 ADF radial cutoffs in a periodic direction.\n"
                      "Please increase the box size or reduce the ADF cutoff.");
  }

  if (multigpu_) {
    Structure_Sample sample(*multigpu_, box, rc_max_);
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      if (!multigpu_->local_atom(p).number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(multigpu_->device_id(p));
      Structure_Partition part(sample, atom, p);
      initialize_buffers(part.id.size());
      accumulate(box, part.cells, part.position, part.type, part.owned.size(), part.centers.data());
      add_structure_counts(adf_gpu_, adf_);
    }
  } else {
    accumulate(box, cells_, atom.position_per_atom, atom.type, num_atoms_, nullptr);
    adf_gpu_.copy_to_host(adf_.data());
    CHECK(gpuDeviceSynchronize());
  }

  const double delta = 180.0 / adf_bins_;
  fprintf(fid_, "#angles ");
  if (global_) {
    fprintf(fid_, "total step = %d\n", step);
  } else {
    for (int m = 0; m < num_triples_; m++) {
      fprintf(fid_, "triples_%d-%d-%d ", itype_cpu_[m], jtype_cpu_[m], ktype_cpu_[m]);
    }
    fprintf(fid_, "step = %d\n", step);
  }

  for (int i = 0; i < adf_bins_; i++) {
    fprintf(fid_, "%g ", angle_[i]);
    if (global_) {
      const unsigned long long total = std::accumulate(adf_.begin(), adf_.end(), 0ULL);
      if (total > 0) {
        fprintf(fid_, "%g\n", adf_[i] / (total * delta * 1.0));
      } else {
        fprintf(fid_, "%g\n", adf_[i] / (delta * 1.0));
      }
    } else {
      auto start = adf_.begin();
      for (int m = 0; m < num_triples_; m++) {
        const unsigned long long total = std::accumulate(start, start + adf_bins_, 0ULL);
        if (total > 0) {
          fprintf(fid_, "%g ", adf_[adf_bins_ * m + i] / (total * delta * 1.0));
        } else {
          fprintf(fid_, "%g ", adf_[adf_bins_ * m + i] / (delta * 1.0));
        }
        start += adf_bins_;
      }
      fprintf(fid_, "\n");
    }
  }

  fflush(fid_);
};

void ADF::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (!compute_)
    return;

  fclose(fid_);
  compute_ = false;
};

// compute_adf <interval> <num_bins> <rc_min> <rc_max>
// compute_adf <interval> <num_bins> <itype1> <jtype1> <ktype1> <rc_min_j1> <rc_max_j1> <rc_min_k1>
// <rc_max_k1> ...
void ADF::parse(const std::vector<std::string>& tokens, Box& box, const int number_of_types)
{
  printf("Compute angular distribution functions (ADF).\n");
  compute_ = true;
  const int num_param = tokens.size();

  if (num_param < 5) {
    PRINT_INPUT_ERROR("compute_adf should have at least 4 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &num_interval_)) {
    PRINT_INPUT_ERROR("interval step per sample should be an integer.\n");
  }
  if (num_interval_ <= 0) {
    PRINT_INPUT_ERROR("interval step per sample should be positive.\n");
  }
  if (!is_valid_int(tokens[2], &adf_bins_)) {
    PRINT_INPUT_ERROR("number of bins should be an integer.\n");
  }
  if (adf_bins_ <= 0) {
    PRINT_INPUT_ERROR("number of bins should be positive.\n");
  }

  if (num_param == 5) {
    if (!is_valid_real(tokens[3], &rc_min_)) {
      PRINT_INPUT_ERROR("minimum radial cutoff should be a number.\n");
    }
    if (!is_valid_real(tokens[4], &rc_max_)) {
      PRINT_INPUT_ERROR("maximum radial cutoff should be a number.\n");
    }
    if (rc_min_ >= rc_max_) {
      PRINT_INPUT_ERROR("minimum radial cutoff should be less than maximum radial cutoff.\n");
    }
    if (rc_min_ < 0) {
      PRINT_INPUT_ERROR("minimum radial cutoff should be positive.\n");
    }
    global_ = true;
    if (box.is_small_box(rc_max_)) {
      PRINT_INPUT_ERROR("The box has a thickness <= 2 ADF radial cutoffs in a periodic direction.\n"
                        "Please increase the box size or reduce the ADF cutoff.");
    }
    printf("    Global ADF will be computed.\n");
    printf("    ADF sample interval is %d step.\n", num_interval_);
    printf("    radial cutoff will be divided into %d bins.\n", adf_bins_);
    printf("    minimal radial cutoff %g.\n", rc_min_);
    printf("    maximum radial cutoff %g.\n", rc_max_);
  } else {
    if ((num_param - 3) % 7 != 0) {
      PRINT_INPUT_ERROR("compute_adf should have 4 parameters or 2 + 7 * Ntriples parameters.\n");
    }
    num_triples_ = (num_param - 3) / 7;
    itype_cpu_.resize(num_triples_);
    jtype_cpu_.resize(num_triples_);
    ktype_cpu_.resize(num_triples_);
    rc_min_j_cpu_.resize(num_triples_);
    rc_max_j_cpu_.resize(num_triples_);
    rc_min_k_cpu_.resize(num_triples_);
    rc_max_k_cpu_.resize(num_triples_);
    for (int i = 0; i < num_triples_; i++) {
      if (!is_valid_int(tokens[3 + i * 7], &itype_cpu_[i])) {
        std::string message = "itype in triples " + std::to_string(i) + " should be an integer.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (itype_cpu_[i] < 0) {
        std::string message =
          "itype in triples " + std::to_string(i) + " should be non-negative.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (itype_cpu_[i] > number_of_types - 1) {
        std::string message = "itype in triples " + std::to_string(i) +
                              " should be less than number of atomic types " +
                              std::to_string(number_of_types) + ".\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (!is_valid_int(tokens[4 + i * 7], &jtype_cpu_[i])) {
        std::string message = "jtype in triples " + std::to_string(i) + " should be an integer.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (jtype_cpu_[i] < 0) {
        std::string message =
          "jtype in triples " + std::to_string(i) + " should be non-negative.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (jtype_cpu_[i] > number_of_types - 1) {
        std::string message = "jtype in triples " + std::to_string(i) +
                              " should be less than number of atomic types " +
                              std::to_string(number_of_types) + ".\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (!is_valid_int(tokens[5 + i * 7], &ktype_cpu_[i])) {
        std::string message = "ktype in triples " + std::to_string(i) + " should be an integer.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (ktype_cpu_[i] < 0) {
        std::string message =
          "ktype in triples " + std::to_string(i) + " should be non-negative.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (ktype_cpu_[i] > number_of_types - 1) {
        std::string message = "ktype in triples " + std::to_string(i) +
                              " should be less than number of atomic types " +
                              std::to_string(number_of_types) + ".\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (!is_valid_real(tokens[6 + i * 7], &rc_min_j_cpu_[i])) {
        std::string message =
          "minimum radial cutoff in triples " + std::to_string(i) + " should be a number.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (!is_valid_real(tokens[7 + i * 7], &rc_max_j_cpu_[i])) {
        std::string message =
          "maximum radial cutoff in triples " + std::to_string(i) + " should be a number.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (rc_min_j_cpu_[i] >= rc_max_j_cpu_[i]) {
        std::string message =
          "minimum radial cutoff should be less than maximum radial cutoff for triples " +
          std::to_string(i) + ".\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (rc_min_j_cpu_[i] < 0) {
        std::string message =
          "minimum radial cutoff in triples " + std::to_string(i) + " should be positive.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (!is_valid_real(tokens[8 + i * 7], &rc_min_k_cpu_[i])) {
        std::string message =
          "minimum radial cutoff in triples " + std::to_string(i) + " should be a number.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (!is_valid_real(tokens[9 + i * 7], &rc_max_k_cpu_[i])) {
        std::string message =
          "maximum radial cutoff in triples " + std::to_string(i) + " should be a number.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (rc_min_k_cpu_[i] >= rc_max_k_cpu_[i]) {
        std::string message =
          "minimum radial cutoff should be less than maximum radial cutoff for triples " +
          std::to_string(i) + ".\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
      if (rc_min_k_cpu_[i] < 0) {
        std::string message =
          "minimum radial cutoff in triples " + std::to_string(i) + " should be positive.\n";
        PRINT_INPUT_ERROR(message.c_str());
      }
    }

    global_ = false;
    rc_max_ = 0.0;
    for (int i = 0; i < num_triples_; i++) {
      if (rc_max_ < rc_max_j_cpu_[i]) {
        rc_max_ = rc_max_j_cpu_[i];
      }
      if (rc_max_ < rc_max_k_cpu_[i]) {
        rc_max_ = rc_max_k_cpu_[i];
      }
    }
    if (box.is_small_box(rc_max_)) {
      PRINT_INPUT_ERROR("The box has a thickness <= 2 ADF radial cutoffs in a periodic direction.\n"
                        "Please increase the box size or reduce the ADF cutoff.");
    }
    printf("    Local triple ADF will be computed.\n");
    printf("    ADF sample interval is %d step.\n", num_interval_);
    printf("    radial cutoff will be divided into %d bins.\n", adf_bins_);
    for (int i = 0; i < num_triples_; i++) {
      printf(
        "    Triple %d-%d-%d: %g %g %g %g.\n",
        itype_cpu_[i],
        jtype_cpu_[i],
        ktype_cpu_[i],
        rc_min_j_cpu_[i],
        rc_max_j_cpu_[i],
        rc_min_k_cpu_[i],
        rc_max_k_cpu_[i]);
    }
  }
}
