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
Major contributors:
  Chengbing Chen: Initial implementation.
------------------------------------------------------------------------------*/

#include "main_nep/dataset.cuh"
#include "model/box.cuh"
#include "nep_spin.cuh"
#include "spin_parameters.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

#include "spin_compile.cuh"
#include "spin_training_kernels.cuh"
#include "utilities/nep_spin/spin_kernels.cuh"

void NEP_Spin_Model::initialize_spin(Spin_Parameters& para, int N, int device_count)
{
  const int spin_channels = para.spin_n_max + 1;
  struct_dim_ = para.dim_struct;
  spin_projection_offset_ =
    para.number_of_variables_descriptor - para.number_of_variables_spin_projection;
  num_types_ = para.num_types;
  const auto& walls = para.spin_walls();
  const bool has_wall = has_spin_wall(walls);

  for (int device_id = 0; device_id < device_count; ++device_id) {
    CHECK(gpuSetDevice(device_id));
    auto& data = spin_data_[device_id];
    data.spin_type_active.resize(num_types_);
    data.spin_type_active.copy_from_host(para.spin_type_active.data());
    if (has_wall) {
      data.spin_walls.resize(walls.size());
      data.spin_walls.copy_from_host(walls.data());
    }
    std::vector<float> spin_cutoff_pair(static_cast<std::size_t>(num_types_) * num_types_);
    for (int type_i = 0; type_i < num_types_; ++type_i) {
      for (int type_j = 0; type_j < num_types_; ++type_j) {
        spin_cutoff_pair[type_i * num_types_ + type_j] =
          0.5f * (para.spin_cutoff_by_type[type_i] + para.spin_cutoff_by_type[type_j]);
      }
    }
    data.spin_cutoff_pair.resize(spin_cutoff_pair.size());
    data.spin_cutoff_pair.copy_from_host(spin_cutoff_pair.data(), spin_cutoff_pair.size());
    const bool fused =
      spin_force_jit_ && nep_spin::fused_training_adjoint(
                           spin_channels, para.spin_l_max, para.spin_order, para.spin_soc);
    data.spin_layout.initialize(
      spin_channels,
      para.spin_l_max,
      para.spin_order,
      para.spin_soc,
      fused ? int(nep_spin::SpinProjection::width) : 1,
      nullptr,
      spin_descriptor_jit_ &&
        nep_spin::warp_training_forward(para.spin_l_max, para.spin_order, para.spin_soc),
      fused);
    if (nep_spin::needs_wide_forward(para.spin_soc, para.spin_l_max, para.spin_order)) {
      data.wide_spin_descriptors.resize(size_t(N) * para.dim_spin);
      data.wide_radial.resize(
        size_t(num_types_) * num_types_ * spin_channels * (para.spin_basis_size + 1));
    }
    const int harmonics = (para.spin_l_max + 1) * (para.spin_l_max + 1);
    data.spin_moments.resize(
      size_t(N) * spin_channels * (data.spin_layout.view.components + (fused ? harmonics : 0)));

    data.force.resize(3 * N);
    data.mforce.resize(3 * N);
    data.virial.resize(9 * N);
  }
}

template <class Real>
static void stage_spin_radial(int count, const float* projection, Real* radial)
{
  nep_spin::copy_spin_radial<<<(count + 127) / 128, 128>>>(count, projection, radial);
  GPU_CHECK_KERNEL
}

template <bool Force>
struct NEP_Spin_Model::Spin_Launch {
  const Spin_Parameters& para;
  Dataset& dataset;
  const Spin_Data& magnetic_data;
  Spin_Workspace& data;
  NEP_Data& work;
  const float* projection;
  int plane_size, struct_dim, num_types;

  template <class Layout, class Real>
  void launch(Layout layout, const Real* radial, Real* output, int offset) const
  {
    const int spin_channels = para.spin_n_max + 1;
    if (Force) {
      nep_spin::forces<<<(dataset.N * spin_channels + 63) / 64, 64>>>(
        layout,
        dataset.N,
        struct_dim,
        num_types,
        para.spin_basis_size,
        Box{},
        dataset.type.data(),
        data.spin_type_active.data(),
        magnetic_data.r_spin.data(),
        magnetic_data.spin.data(),
        magnetic_data.NN_spin.data(),
        magnetic_data.NL_spin.data(),
        magnetic_data.r12_spin.data(),
        plane_size,
        data.spin_cutoff_pair.data(),
        radial,
        projection,
        data.spin_moments.data(),
        work.Fp.data(),
        data.force.data(),
        data.mforce.data(),
        data.virial.data(),
        true);
    } else {
      nep_spin::descriptors<<<(dataset.N * spin_channels + 63) / 64, 64>>>(
        layout,
        dataset.N,
        offset,
        num_types,
        para.spin_basis_size,
        Box{},
        dataset.type.data(),
        data.spin_type_active.data(),
        magnetic_data.r_spin.data(),
        magnetic_data.spin.data(),
        magnetic_data.NN_spin.data(),
        magnetic_data.NL_spin.data(),
        magnetic_data.r12_spin.data(),
        plane_size,
        data.spin_cutoff_pair.data(),
        radial,
        projection,
        data.spin_moments.data(),
        output);
    }
  }

  template <class Layout>
  void operator()(Layout layout) const
  {
    launch(layout, data.radial_coefficients.data(), work.descriptors.data(), struct_dim);
  }

  void run() const
  {
    if (Force ? data.wide_radial.size() : data.wide_spin_descriptors.size()) {
      launch(
        nep_spin::WideLayout(data.spin_layout.view),
        data.wide_radial.data(),
        data.wide_spin_descriptors.data(),
        0);
    } else {
      nep_spin::launch_runtime_layout(data.spin_layout.view, *this);
    }
  }
};

void NEP_Spin_Model::find_additional_descriptors(
  Spin_Parameters& para, Dataset& dataset, int device_id)
{
  const int spin_channels = para.spin_n_max + 1;
  auto& data = spin_data_[device_id];
  auto& magnetic_data = magnetic(dataset);
  const int plane_size = dataset.N * magnetic_data.max_NN_spin;
  const float* projection = annmb_[device_id].c + spin_projection_offset_;
  const int count = num_types_ * num_types_ * spin_channels * (para.spin_basis_size + 1);
  const size_t edge_count = spin_descriptor_jit_ && para.spin_l_max == 2 && para.spin_order == 2
                              ? size_t(2) * spin_channels * plane_size
                              : 0;
  if (data.wide_radial.size()) {
    stage_spin_radial(count, projection, data.wide_radial.data());
  } else {
    if (data.radial_coefficients.size() < size_t(count) + edge_count)
      data.radial_coefficients.resize(size_t(count) + edge_count);
    stage_spin_radial(count, projection, data.radial_coefficients.data());
  }
  if (!spin_descriptor_jit_) {
    const Spin_Launch<false> launch{
      para,
      dataset,
      magnetic_data,
      data,
      nep_data_[device_id],
      projection,
      plane_size,
      struct_dim_,
      num_types_};
    launch.run();
    GPU_CHECK_KERNEL
    return;
  }

  if (spin_cache_jit_ && plane_size > 0) {
    spin_cache_jit_(
      plane_size,
      dataset.N,
      data.spin_cutoff_pair.data(),
      dataset.type.data(),
      magnetic_data.NN_spin.data(),
      magnetic_data.NL_spin.data(),
      magnetic_data.r12_spin.data(),
      data.radial_coefficients.data());
  }
  spin_descriptor_jit_(
    dataset.N,
    struct_dim_,
    data.spin_cutoff_pair.data(),
    dataset.type.data(),
    data.spin_type_active.data(),
    magnetic_data.r_spin.data(),
    magnetic_data.spin.data(),
    magnetic_data.NN_spin.data(),
    magnetic_data.NL_spin.data(),
    magnetic_data.r12_spin.data(),
    plane_size,
    data.radial_coefficients.size() ? data.radial_coefficients.data() : nullptr,
    projection,
    data.spin_moments.data(),
    nep_data_[device_id].descriptors.data(),
    data.wide_spin_descriptors.size() ? data.wide_spin_descriptors.data() : nullptr,
    data.wide_radial.size() ? data.wide_radial.data() : nullptr,
    data.spin_layout.forward.paths.size() ? data.spin_layout.forward.view()
                                          : nep_spin::ProjectionView{});
}

void NEP_Spin_Model::initialize_additional_outputs(Dataset& dataset, int device_id)
{
  auto& data = spin_data_[device_id];
  auto& magnetic_data = magnetic(dataset);
  data.force.fill(0.0);
  data.mforce.fill(0.0);
  data.virial.fill(0.0);
  magnetic_data.mforce.fill(0.0f);
}

void NEP_Spin_Model::find_additional_force(Spin_Parameters& para, Dataset& dataset, int device_id)
{
  auto& data = spin_data_[device_id];
  auto& magnetic_data = magnetic(dataset);
  const int block_size = 128;
  const int grid_size = (dataset.N + block_size - 1) / block_size;
  const int plane_size = dataset.N * magnetic_data.max_NN_spin;
  const float* projection = annmb_[device_id].c + spin_projection_offset_;
  if (!spin_force_jit_) {
    const Spin_Launch<true> launch{
      para,
      dataset,
      magnetic_data,
      data,
      nep_data_[device_id],
      projection,
      plane_size,
      struct_dim_,
      num_types_};
    launch.run();
    add_spin_training_outputs<<<grid_size, block_size>>>(
      dataset.N,
      data.force.data(),
      data.mforce.data(),
      data.virial.data(),
      dataset.force.data(),
      magnetic_data.mforce.data(),
      dataset.virial.data());
    GPU_CHECK_KERNEL
    return;
  }

  spin_force_jit_(
    dataset.N,
    struct_dim_,
    data.spin_cutoff_pair.data(),
    dataset.type.data(),
    data.spin_type_active.data(),
    magnetic_data.r_spin.data(),
    magnetic_data.spin.data(),
    magnetic_data.NN_spin.data(),
    magnetic_data.NL_spin.data(),
    magnetic_data.r12_spin.data(),
    plane_size,
    nep_data_[device_id].Fp.data(),
    data.radial_coefficients.size() ? data.radial_coefficients.data() : nullptr,
    projection,
    data.spin_moments.data(),
    data.force.data(),
    data.mforce.data(),
    data.virial.data(),
    data.wide_radial.size() ? data.wide_radial.data() : nullptr,
    data.spin_layout.transpose.paths.size() ? data.spin_layout.transpose.view()
                                            : nep_spin::ProjectionView{});

  add_spin_training_outputs<<<grid_size, block_size>>>(
    dataset.N,
    data.force.data(),
    data.mforce.data(),
    data.virial.data(),
    dataset.force.data(),
    magnetic_data.mforce.data(),
    dataset.virial.data());
  GPU_CHECK_KERNEL
}

void NEP_Spin_Model::initialize_spin_compiled(const Spin_Parameters& para)
{
  spin_cache_jit_ = {};
  spin_descriptor_jit_ = {};
  spin_force_jit_ = {};
  compiled_spin_.reset();
  if (!para.nep_compile)
    return;
  const nep_spin::Layout layout(
    para.spin_n_max + 1, para.spin_l_max, para.spin_order, para.spin_soc);
  auto config = make_nep_compile_config(para);
  config.model_name = "Spin";
  config.source_file = "main_nep/nep_spin/spin_specialized.cu";
  config.extra_config = nep_spin::compile_layout(layout, para.spin_soc);
  config.extra_config +=
    "#define SPIN_BASIS_SIZE_JIT " + std::to_string(para.spin_basis_size) + "\n";
  if (nep_spin::needs_wide_forward(para.spin_soc, layout.lmax, layout.order))
    config.extra_config += "#define NEP_SPIN_WIDE_FORWARD\n";
  const bool cache_radial = layout.lmax == 2 && layout.order == 2;
  if (cache_radial)
    config.extra_config += "#define SPIN_CACHE_RADIAL_JIT\n";
  const int forward_threads =
    nep_spin::training_forward_threads(layout.channels, layout.lmax, layout.order, para.spin_soc);
  const int force_threads =
    nep_spin::training_force_threads(layout.channels, layout.lmax, layout.order, para.spin_soc);
  compiled_spin_.reset(new NEP_Compile(config));
  if (
    !compiled_spin_->is_valid() ||
    (cache_radial && !spin_cache_jit_.load(*compiled_spin_, "spin_cache_radial_edges_jit", 128)) ||
    !spin_descriptor_jit_.load(*compiled_spin_, "spin_descriptor_jit", 64, forward_threads) ||
    !spin_force_jit_.load(*compiled_spin_, "spin_force_jit", 64, force_threads)) {
    spin_cache_jit_ = {};
    spin_descriptor_jit_ = {};
    spin_force_jit_ = {};
    compiled_spin_.reset();
  } else {
    printf(
      "Spin aggregate JIT ready: C=%d L=%d order=%d SOC=%d.\n",
      para.spin_n_max + 1,
      para.spin_l_max,
      para.spin_order,
      para.spin_soc);
  }
}
