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

#include "main_nep/common/nep_init.cuh"
#include "main_nep/common/nep_io.cuh"
#include "main_nep/common/nep_model.cuh"
#include "main_nep/common/nep_output.cuh"
#include "nep_spin.cuh"
#include "spin_io.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_spin/spin_warp.cuh"
#include "utilities/nep_utilities.cuh"
#include <algorithm>
#include <type_traits>
void NEP_Spin_Model::initialize(Spin_Parameters& para, int N, int deviceCount)
{
  initialize_model(para);
  for (int device_id = 0; device_id < deviceCount; ++device_id) {
    CHECK(gpuSetDevice(device_id));
    initialize_device(para, N, device_id);
  }
  initialize_compiled_kernel(para);
  initialize_spin(para, N, deviceCount);
}

void NEP_Spin_Model::initialize_model(const Spin_Parameters& para)
{
  paramb_.num_types = para.num_types;
  for (int t = 0; t < paramb_.num_types; ++t) {
    paramb_.rc_radial[t] = para.rc_radial[t];
    paramb_.rc_angular[t] = para.rc_angular[t];
  }
  paramb_.n_max_radial = para.n_max_radial;
  paramb_.n_max_angular = para.n_max_angular;
  paramb_.L_max = para.L_max;
  paramb_.has_q_222 = para.has_q_222;
  paramb_.has_q_1111 = para.has_q_1111;
  paramb_.has_q_112 = para.has_q_112;
  paramb_.has_q_123 = para.has_q_123;
  paramb_.has_q_233 = para.has_q_233;
  paramb_.has_q_134 = para.has_q_134;
  paramb_.num_L = para.dim_angular / (para.n_max_angular + 1);
  paramb_.dim_angular = para.dim_angular;

  paramb_.basis_size_radial = para.basis_size_radial;
  paramb_.basis_size_angular = para.basis_size_angular;
  paramb_.num_c_radial =
    para.num_types * para.num_types * (para.n_max_radial + 1) * (para.basis_size_radial + 1);

  initialize_nep_zbl(para, zbl_);
}

void NEP_Spin_Model::initialize_device(const Spin_Parameters& para, int N, int device_id)
{
  NEP_ANN& ann = annmb_[device_id];
  NEP_Data& data = nep_data_[device_id];
  ann.dim = para.dim;
  ann.num_neurons1 = para.num_neurons1;
  ann.one_ann_no_bias = para.number_of_variables_ann_1;

  data.descriptors.resize(N * ann.dim);
  data.Fp.resize(N * ann.dim);
  data.sum_fxyz.resize(
    N * (paramb_.n_max_angular + 1) * ((paramb_.L_max + 1) * (paramb_.L_max + 1) - 1));
  data.parameters.resize(para.number_of_variables);
}

void NEP_Spin_Model::initialize_compiled_kernel(const Spin_Parameters& para)
{
  if (para.nep_compile && para.prediction == 0) {
    CHECK(gpuSetDevice(0));
    auto config = make_nep_compile_config(para);
    config.model_name = "NEP-spin";
    config.source_file = "main_nep/nep_spin/spin_structural_specialized.cu";
    compiled_kernel_.reset(new NEP_Compiled_Evaluation(config));
    if (!compiled_kernel_->is_valid())
      compiled_kernel_.reset();
  }
  if (para.nep_compile) {
    CHECK(gpuSetDevice(0));
    initialize_spin_compiled(para);
  }
}
static void __global__ find_max_min(
  const int N,
  const float* g_q,
  float* g_q_scaler,
  float* g_q_scaler_max,
  float* g_q_scaler_min,
  float* g_q_square_sum,
  unsigned long long* g_q_count)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  __shared__ float s_max[1024];
  __shared__ float s_min[1024];
  __shared__ float s_square_sum[1024];
  s_max[tid] = -1000000.0f; // a small number
  s_min[tid] = +1000000.0f; // a large number
  s_square_sum[tid] = 0.0f;
  const int stride = 1024;
  const int number_of_rounds = (N - 1) / stride + 1;
  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = round * stride + tid;
    if (n < N) {
      const int m = n + N * bid;
      float q = g_q[m];
      s_square_sum[tid] += q * q;
      if (q > s_max[tid]) {
        s_max[tid] = q;
      }
      if (q < s_min[tid]) {
        s_min[tid] = q;
      }
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (s_max[tid] < s_max[tid + offset]) {
        s_max[tid] = s_max[tid + offset];
      }
      if (s_min[tid] > s_min[tid + offset]) {
        s_min[tid] = s_min[tid + offset];
      }
      s_square_sum[tid] += s_square_sum[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    g_q_scaler_max[bid] = max(g_q_scaler_max[bid], s_max[0]);
    g_q_scaler_min[bid] = min(g_q_scaler_min[bid], s_min[0]);
    g_q_square_sum[bid] += s_square_sum[0];
    g_q_count[bid] += static_cast<unsigned long long>(N);
    g_q_scaler[bid] = 1.0f / (g_q_scaler_max[bid] - g_q_scaler_min[bid]);
  }
}

template <int max_dim, bool WideSpin = false>
static __global__ void apply_ann_one_layer_warp(
  const int N,
  const NEP_ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_descriptors,
  const float* __restrict__ g_q_scaler,
  double* g_pe,
  float* g_Fp,
  int structural_dim,
  const double* wide_spin_descriptors)
{
  constexpr int warp_size = 32;
  constexpr int values_per_lane = (max_dim + warp_size - 1) / warp_size;
  const int lane = threadIdx.x & (warp_size - 1);
  const int atom = (blockIdx.x * blockDim.x + threadIdx.x) / warp_size;
  const nep_spin::WarpMask mask = nep_spin::tile_mask(warp_size);
  if (atom >= N)
    return;

  const int dim = annmb.dim;
  const int num_neurons = annmb.num_neurons1;
  const int type = g_type[atom];
  const float* w0 = annmb.wb[type];
  const float* b0 = w0 + num_neurons * dim;
  const float* w1 = b0 + num_neurons;
  using Input = typename std::conditional<WideSpin, double, float>::type;
  Input q[values_per_lane] = {};
  double Fp[values_per_lane] = {};
  for (int k = 0; k < values_per_lane; ++k) {
    const int d = lane + k * warp_size;
    if (d < dim) {
      if (WideSpin && d >= structural_dim)
        q[k] = wide_spin_descriptors[atom + (d - structural_dim) * N] * g_q_scaler[d];
      else
        q[k] = g_descriptors[atom + d * N] * g_q_scaler[d];
    }
  }

  double energy = 0.0f;
  for (int n = 0; n < num_neurons; ++n) {
    double w0_times_q = 0.0f;
    for (int k = 0; k < values_per_lane; ++k) {
      const int d = lane + k * warp_size;
      if (d < dim)
        w0_times_q += static_cast<double>(w0[n * dim + d]) * q[k];
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
      w0_times_q += __shfl_down_sync(mask, w0_times_q, offset, warp_size);
    }
    double derivative_scale = 0.0f;
    if (lane == 0) {
      const double x1 = tanh(w0_times_q - b0[n]);
      derivative_scale = w1[n] * (1.0f - x1 * x1);
      energy += w1[n] * x1;
    }
    derivative_scale = __shfl_sync(mask, derivative_scale, 0, warp_size);
    for (int k = 0; k < values_per_lane; ++k) {
      const int d = lane + k * warp_size;
      if (d < dim)
        Fp[k] += derivative_scale * w0[n * dim + d];
    }
  }

  if (lane == 0)
    g_pe[atom] = energy - annmb.b[0];
  for (int k = 0; k < values_per_lane; ++k) {
    const int d = lane + k * warp_size;
    if (d < dim)
      g_Fp[atom + d * N] = Fp[k] * g_q_scaler[d];
  }
}

template <int Capacity, bool Wide>
void NEP_Spin_Model::launch_spin_ann(Spin_Parameters& para, Dataset& data, int device_id)
{
  auto& work = nep_data_[device_id];
  apply_ann_one_layer_warp<Capacity, Wide><<<(data.N + 3) / 4, 128>>>(
    data.N,
    annmb_[device_id],
    data.type.data(),
    work.descriptors.data(),
    para.q_scaler_gpu[device_id].data(),
    data.energy.data(),
    work.Fp.data(),
    struct_dim_,
    Wide ? spin_data_[device_id].wide_spin_descriptors.data() : nullptr);
}

static __global__ void copy_spin_descriptors(int count, const double* spin, float* output)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
    output[index] = spin[index];
}

Spin_Data& NEP_Spin_Model::magnetic(Dataset& dataset)
{
  if (!response_set_.empty() && &dataset == &response_set_[dataset.device_id])
    return *response_data_[dataset.device_id];
  return magnetic_data_.get(dataset);
}
void NEP_Spin_Model::find_force(
  Spin_Parameters& para,
  const float* parameters,
  std::vector<Dataset>& dataset,
  bool calculate_q_scaler,
  int device_in_this_iter)
{
  for (int device_id = 0; device_id < device_in_this_iter; ++device_id) {
    CHECK(gpuSetDevice(device_id));
    nep_data_[device_id].parameters.copy_from_host(
      parameters + device_id * para.number_of_variables);
    bind_nep_parameters(
      paramb_.num_types, nep_data_[device_id].parameters.data(), annmb_[device_id]);
  }

  for (int device_id = 0; device_id < device_in_this_iter; ++device_id) {
    CHECK(gpuSetDevice(device_id));
    if (compiled_kernel_) {
      compiled_kernel_->library.select_device(device_id);
    }
    if (compiled_spin_) {
      compiled_spin_->select_device(device_id);
    }
    neighbor_[device_id].prepare(para, dataset[device_id], device_id);

    compute_nep_descriptors(
      paramb_,
      annmb_[device_id].c,
      dataset[device_id],
      neighbor_[device_id],
      nep_data_[device_id],
      compiled_kernel_.get());

    find_additional_descriptors(para, dataset[device_id], device_id);
    const auto& wide = spin_data_[device_id].wide_spin_descriptors;
    if (
      wide.size() &&
      (calculate_q_scaler || (para.prediction == 1 && para.output_descriptor >= 1))) {
      const int count = dataset[device_id].N * para.dim_spin;
      copy_spin_descriptors<<<(count + 127) / 128, 128>>>(
        count,
        wide.data(),
        nep_data_[device_id].descriptors.data() + size_t(struct_dim_) * dataset[device_id].N);
      GPU_CHECK_KERNEL
    }
    if (para.prediction == 1 && para.output_descriptor >= 1) {
      output_nep_descriptors(
        dataset[device_id],
        annmb_[device_id].dim,
        para.output_descriptor,
        para.q_scaler_cpu,
        nep_data_[device_id].descriptors);
    }

    if (calculate_q_scaler) {
      find_max_min<<<annmb_[device_id].dim, 1024>>>(
        dataset[device_id].N,
        nep_data_[device_id].descriptors.data(),
        para.q_scaler_gpu[device_id].data(),
        para.q_scaler_max[device_id].data(),
        para.q_scaler_min[device_id].data(),
        para.q_scaler_square_sum[device_id].data(),
        para.q_scaler_count[device_id].data());
      GPU_CHECK_KERNEL
    }

    zero_nep_outputs(dataset[device_id]);

    initialize_additional_outputs(dataset[device_id], device_id);
    auto& data = dataset[device_id];
    auto& work = nep_data_[device_id];
    if (compiled_kernel_ && !wide.size()) {
      compiled_kernel_->launch_ann(
        data.N,
        data.type.data(),
        work.descriptors.data(),
        para.q_scaler_gpu[device_id].data(),
        work.parameters.data(),
        data.energy.data(),
        work.Fp.data());
    } else {
      constexpr int compact = NEP_Spin_Model_File::COMPACT_ANN_DIM;
      constexpr int full = NEP_Spin_Model_File::MAX_DIM_SPIN;
      if (wide.size()) {
        if (annmb_[device_id].dim <= compact)
          launch_spin_ann<compact, true>(para, data, device_id);
        else
          launch_spin_ann<full, true>(para, data, device_id);
      } else {
        if (annmb_[device_id].dim <= compact)
          launch_spin_ann<compact, false>(para, data, device_id);
        else
          launch_spin_ann<full, false>(para, data, device_id);
      }
      GPU_CHECK_KERNEL
    }
    compute_nep_forces(
      paramb_,
      annmb_[device_id].c,
      dataset[device_id],
      neighbor_[device_id],
      nep_data_[device_id],
      compiled_kernel_.get());

    if (zbl_.enabled) {
      add_nep_zbl(zbl_, dataset[device_id], neighbor_[device_id]);
    }
    find_additional_force(para, dataset[device_id], device_id);
    const auto& walls = spin_data_[device_id].spin_walls;
    if (walls.size()) {
      auto& spin = magnetic(data);
      add_spin_wall<<<(data.N + 127) / 128, 128>>>(
        data.N,
        data.type.data(),
        spin.spin.data(),
        walls.data(),
        data.energy.data(),
        spin.mforce.data());
      GPU_CHECK_KERNEL
    }
  }
}

NEP_Spin_Model::NEP_Spin_Model(const ParameterInput& input)
  : model_parameters_(new Spin_Parameters(input))
{
}

int NEP_Spin_Model::prepare_data()
{
  auto& para = *model_parameters_;
  Spin_Reader reader(para, energy_difference_, magnetic_data_);
  training_.reset(new NEP_Training(para, reader));
  int capacity = training_->N;
  if (para.lambda_spin_response > 0 && !para.prediction) {
    std::vector<Structure> frames;
    std::vector<Spin_Data::FrameInput> labels;
    reader.read_response(frames, labels);
    if (frames.empty())
      PRINT_INPUT_ERROR("response.xyz must not be empty.");
    response_set_.resize(training_->device_count);
    response_data_.resize(training_->device_count);
    for (int device = 0; device < training_->device_count; ++device) {
      CHECK(gpuSetDevice(device));
      response_set_[device].construct(para, frames, 0, frames.size(), device, -1);
      response_data_[device].reset(new Spin_Data);
      response_data_[device]->construct(para, response_set_[device], labels);
      capacity = std::max(capacity, response_set_[device].N);
    }
  }
  initialize(para, capacity, training_->device_count);
  if (!para.prediction) {
    const int size = (para.num_types + 1) * para.population_size;
    fitness_energy_.resize(size);
    fitness_force_.resize(size);
    fitness_virial_.resize(size);
    fitness_ediff_.resize(para.population_size);
    fitness_mforce_.assign(size, 0.0f);
    fitness_tau_.assign(size, 0.0f);
    fitness_response_.assign(size, 0.0f);
    std::string columns =
      " rmse_energy_train rmse_force_train rmse_virial_train rmse_mforce_train rmse_tau_train"
      " rmse_energy_test rmse_force_test rmse_virial_test rmse_mforce_test rmse_tau_test";
    if (para.split_mforce_loss) {
      columns += " rmse_m_parallel_train rmse_m_perp_train rmse_m_parallel_test rmse_m_perp_test";
    }
    training_->open_loss_file(para, columns.c_str(), para.has_ediff_combinations);
  }
  return training_->num_batches;
}

void NEP_Spin_Model::prepare_training()
{
  auto& para = *model_parameters_;
  if (para.prediction || para.spin_restart || para.import_q_scaler)
    return;
  // A fixed reference descriptor model makes scaling independent of population and seed.
  std::mt19937 reference_rng(12345678);
  std::vector<float> mu(para.number_of_variables), sigma(para.number_of_variables);
  initialize_search(reference_rng, mu, sigma);
  std::vector<float> parameters;
  for (int device = 0; device < training_->device_count; ++device)
    parameters.insert(parameters.end(), mu.begin(), mu.end());
  for (int batch = 0; batch < training_->num_batches; ++batch)
    find_force(para, parameters.data(), training_->train_set[batch], true, training_->device_count);
  finalize_q_scaler();
}

void NEP_Spin_Model::initialize_parameters(
  std::mt19937& rng, std::vector<float>& mu, std::vector<float>& sigma)
{
  auto& para = *model_parameters_;
  if (!read_nep_restart("nep.restart", para, mu, sigma, &para.energy_reference))
    initialize_search(rng, mu, sigma);
}
void NEP_Spin_Model::parameter_groups(std::vector<int>& groups)
{
  auto& para = *model_parameters_;
  find_nep_type_of_variable(para, groups, 1, 1);
}

void NEP_Spin_Model::read_model(float* parameters)
{
  read_spin_model(*model_parameters_, parameters);
}
void NEP_Spin_Model::write_restart(
  const char* filename, const std::vector<float>& mu, const std::vector<float>& sigma)
{
  write_nep_restart(filename, *model_parameters_, mu, sigma);
}
float NEP_Spin_Model::response_loss(int device)
{
  if (response_set_.empty())
    return 0.0f;
  ResponseLoss response;
  response.append(device, response_set_[device], *response_data_[device]);
  return response.value();
}
void NEP_Spin_Model::evaluate(int batch, const float* population)
{
  auto& para = *model_parameters_;
  const int devices = training_->device_count;
  for (int first = 0; first < para.population_size; first += devices) {
    const int count = std::min(devices, para.population_size - first);
    const float* parameters = population + first * para.number_of_variables;
    find_force(para, parameters, training_->train_set[batch], false, count);
    for (int device = 0; device < count; ++device) {
      const int candidate = first + device;
      Dataset& data = training_->train_set[batch][device];
      double energy_shift;
      const auto energy_rmse = data.get_rmse_energy(para, energy_shift, true, true, device);
      const auto force_rmse = data.get_rmse_force(para, true, device);
      const auto virial_rmse = magnetic(data).get_rmse_virial(para, data, true, device);
      fitness_ediff_[candidate] =
        para.lambda_d * energy_difference_.get_rmse_train(data, batch, device);
      auto m = para.split_mforce_loss
                 ? magnetic(data).get_rmse_mforce_parallel(para, data, true, device)
                 : magnetic(data).get_rmse_mforce(para, data, true, device);
      std::vector<float> perpendicular;
      if (para.split_mforce_loss)
        perpendicular = magnetic(data).get_rmse_mforce_perp(para, data, true, device);
      auto t = magnetic(data).get_rmse_tau(para, data, true, device);
      for (int type = 0; type <= para.num_types; ++type) {
        const int index = candidate + type * para.population_size;
        fitness_energy_[index] = para.lambda_e * energy_rmse[type];
        fitness_force_[index] = para.lambda_f * force_rmse[type];
        fitness_virial_[index] = para.lambda_v * virial_rmse[type];
        fitness_mforce_[index] = para.split_mforce_loss ? para.lambda_m_parallel * m[type] +
                                                            para.lambda_m_perp * perpendicular[type]
                                                        : para.lambda_m * m[type];
        fitness_tau_[index] = para.lambda_tau * t[type];
      }
    }
    if (!response_set_.empty()) {
      find_force(para, parameters, response_set_, false, count);
      for (int device = 0; device < count; ++device) {
        const float loss = para.lambda_spin_response * response_loss(device);
        for (int type = 0; type <= para.num_types; ++type)
          fitness_response_[first + device + type * para.population_size] = loss;
      }
    }
  }
}
void NEP_Spin_Model::accumulate_fitness(float* total)
{
  auto& para = *model_parameters_;
  for (int type = 0; type <= para.num_types; ++type) {
    for (int candidate = 0; candidate < para.population_size; ++candidate) {
      const int index = candidate + type * para.population_size;
      // Keep the existing accumulation order for SNES candidate ranking.
      total[index] = total[index] + fitness_energy_[index] + fitness_force_[index] +
                     fitness_virial_[index] + fitness_mforce_[index] + fitness_tau_[index] +
                     fitness_response_[index] + fitness_ediff_[candidate];
    }
  }
}
void NEP_Spin_Model::print_training_header()
{
  printf(
    "%-8s%-11s%-11s%-11s%-11s%-11s%-11s%-11s%-11s%-11s%-11s%-11s%-11s%-11s",
    "Step",
    "Total",
    "L1Reg",
    "L2Reg",
    "E-Train",
    "F-Train",
    "V-Train",
    "M-Train",
    "T-Train",
    "E-Test",
    "F-Test",
    "V-Test",
    "M-Test",
    "T-Test");
  if (model_parameters_->split_mforce_loss)
    printf(" M-parallel-Train M-perp-Train M-parallel-Test M-perp-Test");
  printf("\n");
}

static void
write_spin_virial(FILE* file, const Dataset& data, int nc, const Spin_Data::Labels& label)
{
  const int start = data.Na_sum_cpu[nc];
  const int count = data.Na_cpu[nc];
  const double missing = -1e6;
  double predicted[9] = {};
  double reference[9] = {};
  for (int d = 0; d < 9; ++d) {
    for (int a = start; a < start + count; ++a)
      predicted[d] += data.virial_cpu[d * data.N + a];
    predicted[d] /= count;
  }
  for (int d = 0; d < 6; ++d)
    reference[d] = data.virial_ref_cpu[d * data.Nc + nc];
  std::copy(label.antisymmetric_virial.begin(), label.antisymmetric_virial.end(), reference + 6);

  for (bool is_reference : {false, true}) {
    const double* v = is_reference ? reference : predicted;
    // Reconstruct the Cartesian rows from the symmetric and antisymmetric parts.
    const double tensor[3][3] = {
      {v[0], v[3] + v[6], v[5] - v[8]},
      {v[3] - v[6], v[1], v[4] + v[7]},
      {v[5] + v[8], v[4] - v[7], v[2]}};
    const bool missing_reference = is_reference && !data.structures[nc].has_virial;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        const char separator = is_reference && row == 2 && col == 2 ? '\n' : ' ';
        fprintf(file, "%.9g%c", missing_reference ? missing : tensor[row][col], separator);
      }
    }
  }
}

void NEP_Spin_Model::write_magnetic_predictions(
  const char* prefix, const std::vector<std::pair<Dataset*, int>>& structures)
{
  const std::string filename = std::string("mforce_") + prefix + ".out";
  FILE* file = my_fopen(filename.c_str(), "w");
  for (const auto& entry : structures) {
    Dataset& data = *entry.first;
    auto& spin = magnetic(data);
    const int nc = entry.second;
    if (!model_parameters_->prediction && !spin.labels[nc].has_mforce)
      continue;
    for (int a = 0; a < data.Na_cpu[nc]; ++a) {
      const int atom = data.Na_sum_cpu[nc] + a;
      fprintf(
        file,
        "%g %g %g %g %g %g\n",
        spin.mforce_cpu[atom],
        spin.mforce_cpu[data.N + atom],
        spin.mforce_cpu[2 * data.N + atom],
        spin.mforce_ref_cpu[atom],
        spin.mforce_ref_cpu[data.N + atom],
        spin.mforce_ref_cpu[2 * data.N + atom]);
    }
  }
  fclose(file);
}

void NEP_Spin_Model::write_predictions(
  const char* prefix, const std::vector<std::pair<Dataset*, int>>& structures)
{
  const std::string suffix = std::string("_") + prefix + ".out";
  FILE* energy = my_fopen(("energy" + suffix).c_str(), "w");
  FILE* force = my_fopen(("force" + suffix).c_str(), "w");
  FILE* virial = my_fopen(("virial" + suffix).c_str(), "w");
  FILE* stress = my_fopen(("stress" + suffix).c_str(), "w");
  for (const auto& entry : structures) {
    auto& data = *entry.first;
    const int nc = entry.second;
    const int start = data.Na_sum_cpu[nc];
    const int count = data.Na_cpu[nc];
    double total_energy = 0.0;
    for (int atom = start; atom < start + count; ++atom)
      total_energy += data.energy_cpu[atom];
    fprintf(energy, "%.17g %.17g\n", total_energy / count, data.energy_ref_cpu[nc]);
    write_nep_atomic_predictions(
      3, force, data.force_cpu.data(), data.force_ref_cpu.data(), data, nc);
    write_spin_virial(virial, data, nc, magnetic(data).labels[nc]);
    write_nep_structure_predictions(
      true, 6, stress, data.virial_cpu.data(), data.virial_ref_cpu.data(), data, nc);
  }
  for (FILE* file : {energy, force, virial, stress})
    fclose(file);
  write_magnetic_predictions(prefix, structures);
}

NEP_Energy_Error NEP_Spin_Model::get_energy_error(Dataset& data, bool is_train, int batch)
{
  auto& para = *model_parameters_;
  NEP_Energy_Error error;
  error.energy = data.get_rmse_energy(para, error.energy_shift, false, is_train, 0).back();
  error.force = data.get_rmse_force(para, false, 0).back();
  error.virial = magnetic(data).get_rmse_virial(para, data, false, 0).back();
  if (para.has_ediff_combinations) {
    error.ediff = is_train ? energy_difference_.get_rmse_train(data, batch, 0)
                           : energy_difference_.get_rmse_test(data, 0);
  }
  return error;
}

void NEP_Spin_Model::report_error(const TrainingReport& report)
{
  auto& para = *model_parameters_;
  find_force(para, report.parameters, training_->train_set[report.batch], false, 1);
  Dataset& data = training_->train_set[report.batch][0];
  auto train = get_energy_error(data, true, report.batch);
  const float mt = magnetic(data).get_rmse_mforce(para, data, false, 0).back();
  const float tt = magnetic(data).get_rmse_tau(para, data, false, 0).back();
  float mp_train = 0, mt_train = 0, mp_test = 0, mt_test = 0;
  if (para.split_mforce_loss) {
    mp_train = magnetic(data).get_rmse_mforce_parallel(para, data, false, 0).back();
    mt_train = magnetic(data).get_rmse_mforce_perp(para, data, false, 0).back();
  }
  report.parameters[para.number_of_variables_ann - 1] += train.energy_shift;
  NEP_Energy_Error test;
  float mv = 0, tv = 0;
  if (training_->has_test_set) {
    find_force(para, report.parameters, training_->test_set, false, 1);
    Dataset& data = training_->test_set[0];
    test = get_energy_error(data, false, 0);
    mv = magnetic(data).get_rmse_mforce(para, data, false, 0).back();
    tv = magnetic(data).get_rmse_tau(para, data, false, 0).back();
    if (para.split_mforce_loss) {
      mp_test = magnetic(data).get_rmse_mforce_parallel(para, data, false, 0).back();
      mt_test = magnetic(data).get_rmse_mforce_perp(para, data, false, 0).back();
    }
  }
  int max_radial = training_->max_NN_radial;
  for (auto& batch : training_->train_set)
    max_radial = std::max(max_radial, magnetic(batch[0]).max_NN_spin);
  if (training_->has_test_set)
    max_radial = std::max(max_radial, magnetic(training_->test_set[0]).max_NN_spin);
  int max_angular = training_->max_NN_angular;
  if (!response_set_.empty()) {
    max_radial = std::max(
      max_radial, std::max(response_set_[0].max_NN_radial, response_data_[0]->max_NN_spin));
    max_angular = std::max(max_angular, response_set_[0].max_NN_angular);
  }
  for (const auto& filename : {std::string("nep.txt"), report.checkpoint}) {
    if (filename.empty())
      continue;
    FILE* file = my_fopen(filename.c_str(), "w");
    write_spin_model(file, report.parameters, max_radial, max_angular);
    fclose(file);
  }
  for (FILE* file : {stdout, training_->fid_loss_out}) {
    fprintf(
      file,
      "%d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f",
      report.generation + 1,
      report.total,
      report.l1,
      report.l2,
      train.energy,
      train.force,
      train.virial,
      mt,
      tt,
      test.energy,
      test.force,
      test.virial,
      mv,
      tv);
    if (para.split_mforce_loss)
      fprintf(file, " %.5f %.5f %.5f %.5f", mp_train, mt_train, mp_test, mt_test);
    if (para.has_ediff_combinations)
      fprintf(file, " %.5f %.5f", train.ediff, test.ediff);
    fprintf(file, "\n");
    fflush(file);
  }
  if (training_->has_test_set) {
    Dataset& data = training_->test_set[0];
    copy_nep_energy_predictions(data, para.energy_reference);
    magnetic(data).mforce.copy_to_host(magnetic(data).mforce_cpu.data());
    std::vector<std::pair<Dataset*, int>> structures;
    for (int nc = 0; nc < data.Nc; ++nc)
      structures.emplace_back(&data, nc);
    write_predictions("test", structures);
  }
}
void NEP_Spin_Model::predict(float* parameters)
{
  auto& para = *model_parameters_;
  for (int batch = 0; batch < training_->num_batches; ++batch) {
    find_force(para, parameters, training_->train_set[batch], false, 1);
    Dataset& data = training_->train_set[batch][0];
    copy_nep_energy_predictions(data, para.energy_reference);
    magnetic(data).mforce.copy_to_host(magnetic(data).mforce_cpu.data());
  }
  std::vector<std::pair<Dataset*, int>> structures;
  training_->get_prediction_order(structures);
  write_predictions("train", structures);
}
