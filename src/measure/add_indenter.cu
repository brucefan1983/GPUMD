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
Apply the repulsive force of a moving virtual indenter.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "add_indenter.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <cmath>

// Apply the minimum-image convention to unwrapped displacements.
static __device__ double indenter_mic(const double d, const double length, const int pbc)
{
  return pbc ? d - length * nearbyint(d / length) : d;
}

static constexpr int block_size = 128;

static __global__ void gpu_add_indenter(
  const int group_size,
  const int group_offset,
  const int* g_contents,
  const Box box,
  const int axis,
  const int side,
  const double stiffness,
  const double radius,
  const double cx,
  const double cy,
  const double cz,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  const bool sample,
  double* g_partial)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x;
  double f[3] = {0.0, 0.0, 0.0};
  double energy = 0.0;
  if (tid < group_size) {
    const int n = g_contents == nullptr ? tid : g_contents[group_offset + tid];
    double d[3] = {g_x[n] - cx, g_y[n] - cy, g_z[n] - cz};
    double penetration = 0.0;
    if (side != 0) {
      penetration = -side * d[axis];
      if (penetration > 0.0) {
        f[axis] = side * stiffness * penetration * penetration;
      }
    } else {
      d[0] = axis == 0 ? 0.0 : indenter_mic(d[0], box.cpu_h[0], box.pbc_x);
      d[1] = axis == 1 ? 0.0 : indenter_mic(d[1], box.cpu_h[4], box.pbc_y);
      d[2] = axis == 2 ? 0.0 : indenter_mic(d[2], box.cpu_h[8], box.pbc_z);
      const double distance = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      penetration = radius - distance;
      // The direction at the exact center/axis is undefined. Use zero there.
      if (penetration > 0.0 && distance > 0.0) {
        const double magnitude = stiffness * penetration * penetration;
        for (int k = 0; k < 3; ++k) {
          f[k] = magnitude * (d[k] / distance);
        }
      }
    }
    if (penetration > 0.0) {
      g_fx[n] += f[0];
      g_fy[n] += f[1];
      g_fz[n] += f[2];
      if (sample) {
        energy = stiffness * penetration * penetration * penetration / 3.0;
      }
    }
  }

  // Reduce only on sampling steps. The first three components are the reaction force.
  if (sample) {
    __shared__ double sum[4][block_size];
    sum[0][lane] = -f[0];
    sum[1][lane] = -f[1];
    sum[2][lane] = -f[2];
    sum[3][lane] = energy;
    __syncthreads();
    for (int offset = block_size / 2; offset > 0; offset /= 2) {
      if (lane < offset) {
        for (int k = 0; k < 4; ++k) {
          sum[k][lane] += sum[k][lane + offset];
        }
      }
      __syncthreads();
    }
    if (lane == 0) {
      for (int k = 0; k < 4; ++k) {
        g_partial[k * gridDim.x + blockIdx.x] = sum[k][0];
      }
    }
  }
}

static __global__ void gpu_sum_indenter(
  const int number_of_blocks, const double* g_partial, const bool first_sample, double* g_total)
{
  const int component = blockIdx.x;
  const int lane = threadIdx.x;
  __shared__ double sum[block_size];
  double local = 0.0;
  for (int n = lane; n < number_of_blocks; n += block_size) {
    local += g_partial[component * number_of_blocks + n];
  }
  sum[lane] = local;
  __syncthreads();
  for (int offset = block_size / 2; offset > 0; offset /= 2) {
    if (lane < offset) {
      sum[lane] += sum[lane + offset];
    }
    __syncthreads();
  }
  if (lane == 0) {
    if (first_sample) {
      g_total[component] = sum[0];
    } else {
      g_total[component] += sum[0];
    }
  }
}

static double parse_indenter_real(const std::string& token)
{
  double value;
  if (!is_valid_real(token, &value) || !std::isfinite(value)) {
    PRINT_INPUT_ERROR("add_indenter requires finite real parameters.");
  }
  return value;
}

Add_Indenter::Add_Indenter(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  action_name = "add_indenter";
  const int num_param = tokens.size();
  if (num_param < 3) {
    PRINT_INPUT_ERROR("add_indenter requires a force constant and a geometry.");
  }
  const std::string& geometry = tokens[2];
  if (geometry != "sphere" && geometry != "cylinder" && geometry != "plane") {
    PRINT_INPUT_ERROR("add_indenter geometry should be sphere, cylinder, or plane.");
  }
  const int required = geometry == "plane" ? 9 : 10;
  if (num_param < required) {
    PRINT_INPUT_ERROR(
      "add_indenter is missing required geometry, intervals, or filename parameters.");
  }
  stiffness_ = parse_indenter_real(tokens[1]);
  if (stiffness_ <= 0.0) {
    PRINT_INPUT_ERROR("add_indenter stiffness should be positive.");
  }

  int next = 3;
  if (geometry != "sphere") {
    const std::string& axis = tokens[next++];
    if (axis == "x") {
      axis_ = 0;
    } else if (axis == "y") {
      axis_ = 1;
    } else if (axis == "z") {
      axis_ = 2;
    } else {
      PRINT_INPUT_ERROR("add_indenter axis should be x, y, or z.");
    }
  }
  if (geometry == "plane") {
    origin_[axis_] = parse_indenter_real(tokens[next++]);
    const std::string& side = tokens[next++];
    if (side == "lo") {
      side_ = 1;
    } else if (side == "hi") {
      side_ = -1;
    } else {
      PRINT_INPUT_ERROR("add_indenter plane side should be lo or hi.");
    }
  } else {
    for (int k = 0; k < 3; ++k) {
      if (k != axis_) {
        origin_[k] = parse_indenter_real(tokens[next++]);
      }
    }
    radius_ = parse_indenter_real(tokens[next++]);
    if (radius_ <= 0.0) {
      PRINT_INPUT_ERROR("add_indenter radius should be positive.");
    }
  }
  if (!is_valid_int(tokens[next++], &sample_interval_) || sample_interval_ <= 0) {
    PRINT_INPUT_ERROR("add_indenter sample interval should be a positive integer.");
  }
  if (!is_valid_int(tokens[next++], &output_interval_) || output_interval_ <= 0) {
    PRINT_INPUT_ERROR("add_indenter output interval should be a positive integer.");
  }
  filename_ = tokens[next++];
  if (
    filename_.empty() || filename_ == "." || filename_ == ".." ||
    filename_.find_first_of("/\\") != std::string::npos) {
    PRINT_INPUT_ERROR("add_indenter filename must be a filename without a directory path.");
  }

  bool has_group = false;
  bool has_velocity = false;
  const int num_components = geometry == "sphere" ? 3 : (geometry == "cylinder" ? 2 : 1);
  while (next < num_param) {
    const std::string& option = tokens[next++];
    if (option == "group") {
      if (has_group) {
        PRINT_INPUT_ERROR("add_indenter group option is specified more than once.");
      }
      if (num_param - next < 2) {
        PRINT_INPUT_ERROR("add_indenter group requires two parameters.");
      }
      if (
        !is_valid_int(tokens[next++], &grouping_method_) || grouping_method_ < 0 ||
        grouping_method_ >= static_cast<int>(group.size())) {
        PRINT_INPUT_ERROR("add_indenter grouping method is out of range.");
      }
      if (
        !is_valid_int(tokens[next++], &group_id_) || group_id_ < 0 ||
        group_id_ >= group[grouping_method_].number) {
        PRINT_INPUT_ERROR("add_indenter group id is out of range.");
      }
      if (group[grouping_method_].cpu_size[group_id_] == 0) {
        PRINT_INPUT_ERROR("add_indenter group is empty.");
      }
      has_group = true;
    } else if (option == "velocity") {
      if (has_velocity) {
        PRINT_INPUT_ERROR("add_indenter velocity option is specified more than once.");
      }
      if (num_param - next < num_components) {
        PRINT_INPUT_ERROR("add_indenter velocity has too few components.");
      }
      for (int k = 0; k < 3; ++k) {
        if (side_ != 0 ? k == axis_ : k != axis_) {
          velocity_[k] = parse_indenter_real(tokens[next++]);
        }
      }
      has_velocity = true;
    } else {
      PRINT_INPUT_ERROR("add_indenter unknown option.");
    }
  }

  if (has_group) {
    printf(
      "Add %s indenter to group %d of grouping method %d.\n",
      geometry.c_str(),
      group_id_,
      grouping_method_);
  } else {
    printf("Add %s indenter to all atoms.\n", geometry.c_str());
  }
  printf("    stiffness = %g eV/A^3.\n", stiffness_);
  printf("    origin = (%g, %g, %g) A.\n", origin_[0], origin_[1], origin_[2]);
  printf("    velocity = (%g, %g, %g) A/fs.\n", velocity_[0], velocity_[1], velocity_[2]);
  if (side_ == 0) {
    printf("    radius = %g A.\n", radius_);
  }
  printf("    with sampling interval %d.\n", sample_interval_);
  printf("    average over %d samples and output to %s.\n", output_interval_, filename_.c_str());
}

Add_Indenter::~Add_Indenter()
{
  if (output_) {
    fclose(output_);
  }
}

void Add_Indenter::pre_run(
  const int, const double, Integrate& integrate, std::vector<Group>&, Atom& atom, Box& box, Force&)
{
  const auto type = integrate.get_type();
  if (
    type != EnsembleType::NVE && type != EnsembleType::NVT_BER && type != EnsembleType::NVT_NHC &&
    type != EnsembleType::NVT_LAN && type != EnsembleType::NVT_BDP &&
    type != EnsembleType::NVT_BAO && type != EnsembleType::HEAT_LAN &&
    type != EnsembleType::HEAT_NHC && type != EnsembleType::HEAT_BDP) {
    PRINT_INPUT_ERROR("add_indenter only supports classical NVE, NVT, and local heat ensembles.");
  }
  if (atom.has_spin) {
    PRINT_INPUT_ERROR("add_indenter does not support NEP-spin potentials, even with fixed spins.");
  }
  if (!box.is_orthogonal) {
    PRINT_INPUT_ERROR("add_indenter requires an orthogonal box aligned with the Cartesian axes.");
  }
  const int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  for (int k = 0; k < 3; ++k) {
    const double length = box.cpu_h[k * 4];
    if (!std::isfinite(length) || length <= 0.0) {
      PRINT_INPUT_ERROR("add_indenter requires positive box lengths.");
    }
    if (side_ != 0 && k == axis_ && pbc[k]) {
      PRINT_INPUT_ERROR("add_indenter plane normal must be nonperiodic.");
    }
    if (side_ == 0 && k != axis_ && pbc[k] && radius_ >= 0.5 * length) {
      PRINT_INPUT_ERROR("add_indenter radius must be smaller than half each relevant periodic "
                        "box length.");
    }
  }
  work_.resize(multigpu_ ? multigpu_->number_of_partitions() : 1);
  output_ = my_fopen(filename_.c_str(), "a");
  fprintf(
    output_,
    "# add_indenter: sample_interval %d output_interval %d; run-local end step and mean values\n",
    sample_interval_,
    output_interval_);
  fprintf(output_, "# step time(fs) cx(A) cy(A) cz(A) Fx(eV/A) Fy(eV/A) Fz(eV/A) U(eV)\n");
}

void Add_Indenter::setup_force(
  const double, Integrate&, std::vector<Group>& group, Atom& atom, Box& box, Force&)
{
  elapsed_time_ = 0.0;
  time_sum_ = 0.0;
  num_samples_ = 0;
  apply_force(0, group, atom, box);
}

void Add_Indenter::post_force(
  const int step,
  const double time_step,
  Integrate&,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force&)
{
  elapsed_time_ += time_step * TIME_UNIT_CONVERSION;
  apply_force(step + 1, group, atom, box);
}

void Add_Indenter::apply_local(
  const std::vector<Group>& group,
  Atom& atom,
  const Box& box,
  const double center[3],
  bool sample,
  Workspace& work,
  gpuStream_t stream)
{
  const int group_size =
    grouping_method_ < 0 ? atom.number_of_atoms : group[grouping_method_].cpu_size[group_id_];
  const int group_offset =
    grouping_method_ < 0 ? 0 : group[grouping_method_].cpu_size_sum[group_id_];
  const int* contents = grouping_method_ < 0 ? nullptr : group[grouping_method_].contents.data();
  const int blocks = (group_size + block_size - 1) / block_size;
  const int N = atom.number_of_atoms;
  if (!work.total.size()) {
    work.total.resize(4);
  }
  if (blocks) {
    if (work.partial.size() < 4 * static_cast<size_t>(blocks)) {
      work.partial.resize(4 * blocks);
    }
    gpu_add_indenter<<<blocks, block_size, 0, stream>>>(
      group_size,
      group_offset,
      contents,
      box,
      axis_,
      side_,
      stiffness_,
      radius_,
      center[0],
      center[1],
      center[2],
      atom.position_per_atom.data(),
      atom.position_per_atom.data() + N,
      atom.position_per_atom.data() + 2 * N,
      atom.force_per_atom.data(),
      atom.force_per_atom.data() + N,
      atom.force_per_atom.data() + 2 * N,
      sample,
      work.partial.data());
    GPU_CHECK_KERNEL
  }
  if (!sample) {
    return;
  }
  gpu_sum_indenter<<<4, block_size, 0, stream>>>(
    blocks, work.partial.data(), num_samples_ == 0, work.total.data());
  GPU_CHECK_KERNEL
}

void Add_Indenter::apply_force(
  const int step, const std::vector<Group>& group, Atom& atom, const Box& box)
{
  double center[3];
  for (int k = 0; k < 3; ++k) {
    center[k] = origin_[k] + velocity_[k] * elapsed_time_;
    if (!std::isfinite(center[k])) {
      PRINT_INPUT_ERROR("add_indenter position is not finite.");
    }
  }
  const bool sample = step > 0 && step % sample_interval_ == 0;
  if (multigpu_) {
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      auto& part = multigpu_->partition(p);
      gpu_detail::Device_Guard guard(part.device_id);
      apply_local(part.group, part.atom, box, center, sample, work_[p], part.stream.get());
    }
  } else {
    apply_local(group, atom, box, center, sample, work_[0], nullptr);
  }
  if (!sample) {
    return;
  }
  time_sum_ += elapsed_time_;
  if (++num_samples_ == output_interval_) {
    double total[4] = {};
    if (multigpu_) {
      for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
        auto& part = multigpu_->partition(p);
        gpu_detail::Device_Guard guard(part.device_id);
        part.stream.synchronize();
        double local[4];
        work_[p].total.copy_to_host(local);
        for (int k = 0; k < 4; ++k) {
          total[k] += local[k];
        }
      }
    } else {
      work_[0].total.copy_to_host(total);
    }
    const double mean_time = time_sum_ / num_samples_;
    for (int k = 0; k < 3; ++k) {
      center[k] = origin_[k] + velocity_[k] * mean_time;
    }
    fprintf(
      output_,
      "%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
      step,
      mean_time,
      center[0],
      center[1],
      center[2],
      total[0] / num_samples_,
      total[1] / num_samples_,
      total[2] / num_samples_,
      total[3] / num_samples_);
    fflush(output_);
    time_sum_ = 0.0;
    num_samples_ = 0;
  }
}
