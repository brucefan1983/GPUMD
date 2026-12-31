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
  Hongfu Huang: Initial implementation.
------------------------------------------------------------------------------*/

#include "parameters.cuh"
#include "restart.cuh"
#include "structure.cuh"
#include "utilities/error.cuh"
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#ifdef _WIN32
#include <windows.h>
#endif

namespace
{
// FNV-1a detects accidental changes, including a reordered or relabelled training set.
constexpr uint64_t offset = 14695981039346656037ULL;

void hash_bytes(uint64_t& hash, const void* data, size_t size)
{
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
}

uint64_t dataset_hash(const std::vector<Structure>& structures)
{
  uint64_t hash = offset;
  for (const auto& s : structures) {
    hash_bytes(hash, &s.num_atom, sizeof(s.num_atom));
    hash_bytes(hash, &s.has_virial, sizeof(s.has_virial));
    hash_bytes(hash, &s.weight, sizeof(s.weight));
    hash_bytes(hash, &s.energy, sizeof(s.energy));
    hash_bytes(hash, s.virial, sizeof(s.virial));
    hash_bytes(hash, s.box_original, sizeof(s.box_original));
    hash_bytes(hash, s.type.data(), s.type.size() * sizeof(int));
    for (const auto* values : {&s.x, &s.y, &s.z, &s.fx, &s.fy, &s.fz}) {
      hash_bytes(hash, values->data(), values->size() * sizeof(float));
    }
  }
  return hash;
}

std::string model_settings(const Parameters& p)
{
  std::ostringstream out;
  out << std::setprecision(9) << "# model " << p.num_types << ' ' << p.n_max_radial << ' '
      << p.n_max_angular << ' ' << p.basis_size_radial << ' ' << p.basis_size_angular << ' '
      << p.L_max << ' ' << p.num_neurons1;
  for (int i = 0; i < p.num_types; ++i) {
    out << ' ' << p.elements[i] << ' ' << p.rc_radial[i] << ' ' << p.rc_angular[i];
  }
  if (p.enable_zbl) {
    out << " zbl " << p.zbl_rc_inner << ' ' << p.zbl_rc_outer << ' ' << p.use_typewise_cutoff_zbl
        << ' ' << p.typewise_cutoff_zbl_factor;
    if (p.flexible_zbl) {
      for (int i = 0; i < 5 * p.num_types * (p.num_types + 1); ++i) {
        out << ' ' << p.zbl_para[i];
      }
    }
  }
  return out.str();
}

std::string training_plan(const Parameters& p, int num_batches)
{
  std::ostringstream out;
  out << std::setprecision(9) << "# plan " << p.epoch << ' ' << p.batch_size << ' ' << num_batches
      << ' ' << p.use_full_batch << ' ' << p.weight_decay << ' ' << p.lambda_e << ' ' << p.lambda_f
      << ' ' << p.lambda_v << ' ' << p.lambda_shear << ' ' << p.force_delta << ' ' << p.start_lr
      << ' ' << p.stop_lr << ' ' << p.lr_shoulder << ' ' << p.lr_restart_enable << ' '
      << p.lr_warmup_epochs << ' ' << p.lr_restart_initial_period_epochs << ' '
      << p.lr_restart_period_factor << ' ' << p.lr_restart_decay_factor;
  for (int i = 0; i < p.num_types; ++i) {
    out << ' ' << p.type_weight_cpu[i];
  }
  return out.str();
}

void expect(std::istream& in, const char* field)
{
  std::string prefix, name;
  if (!(in >> prefix >> name) || prefix != "#" || name != field) {
    const std::string message = std::string("gnep.restart: expected field ") + field + ".";
    PRINT_INPUT_ERROR(message.c_str());
  }
}

void read_values(std::istream& in, std::vector<float>& values, const char* name, bool positive)
{
  for (size_t i = 0; i < values.size(); ++i) {
    float& v = values[i];
    if (!(in >> v) || !std::isfinite(v) || (positive && v <= 0)) {
      const auto message =
        std::string("gnep.restart: invalid ") + name + " at index " + std::to_string(i) + ".";
      PRINT_INPUT_ERROR(message.c_str());
    }
  }
}

// Store moment bits as hex integers to preserve subnormals and avoid decimal formatting.
void read_moments(std::istream& in, std::vector<float>& values, const char* name, bool nonnegative)
{
  expect(in, name);
  in >> std::hex;
  for (size_t i = 0; i < values.size(); ++i) {
    uint32_t bits = 0;
    in >> bits;
    std::memcpy(&values[i], &bits, sizeof(bits));
    if (!in || !std::isfinite(values[i]) || (nonnegative && values[i] < 0)) {
      const auto message =
        std::string("gnep.restart: invalid ") + name + " at index " + std::to_string(i) + ".";
      PRINT_INPUT_ERROR(message.c_str());
    }
  }
  in >> std::dec;
}

bool replace_restart(const std::string& data)
{
  const auto tag = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string path = "gnep.restart.tmp." + std::to_string(tag);
  const char* tmp = path.c_str();
  FILE* file = std::fopen(tmp, "wbx");
  if (!file) {
    return false;
  }
  const bool written = std::fwrite(data.data(), 1, data.size(), file) == data.size();
  if (std::fclose(file) == 0 && written) {
#ifdef _WIN32
    if (MoveFileExA(tmp, "gnep.restart", MOVEFILE_REPLACE_EXISTING)) {
#else
    if (std::rename(tmp, "gnep.restart") == 0) {
#endif
      return true;
    }
  }
  std::remove(tmp);
  return false;
}
} // namespace

void GNEPRestart::initialize(
  Parameters& para,
  const std::vector<Structure>& train,
  const std::vector<Structure>& test,
  int num_batches)
{
  model_ = model_settings(para);
  plan_ = training_plan(para, num_batches);
  data_ =
    "# data " + std::to_string(dataset_hash(train)) + " " + std::to_string(dataset_hash(test));
  if (para.restart == 0) {
    return;
  }

  std::ifstream file("gnep.restart", std::ios::binary);
  if (!file) {
    if (errno != ENOENT || para.restart == 1) {
      PRINT_INPUT_ERROR("Cannot open gnep.restart for reading.");
    }
    return;
  }

  std::ostringstream buffer;
  if (!(buffer << file.rdbuf()) || file.bad()) {
    PRINT_INPUT_ERROR("Cannot read gnep.restart.");
  }
  const std::string text = buffer.str();
  std::istringstream in(text);
  parameters.resize(para.number_of_variables);
  read_values(in, parameters, "parameter", false);
  in >> std::ws;
  if (in.eof()) {
    if (para.restart > 0) {
      PRINT_INPUT_ERROR("Legacy gnep.restart has no q_scaler or optimizer state. Omit restart for "
                        "legacy initialization, or use restart 2 with nep.txt alone.");
    }
    printf("Legacy gnep.restart: initializing from weights only and recomputing q_scaler.\n");
    return;
  }

  std::string line;
  if (!std::getline(in, line) || line != "# gnep_restart_version 2") {
    PRINT_INPUT_ERROR("gnep.restart: invalid version or parameter count.");
  }
  const auto end = text.rfind("# checksum ");
  if (end == std::string::npos) {
    PRINT_INPUT_ERROR("gnep.restart: missing checksum.");
  }
  uint64_t hash = offset;
  hash_bytes(hash, text.data(), end);
  if (text.substr(end) != "# checksum " + std::to_string(hash) + "\n") {
    PRINT_INPUT_ERROR("gnep.restart: checksum mismatch.");
  }
  if (!std::getline(in, line) || line != model_) {
    PRINT_INPUT_ERROR("gnep.restart: incompatible elements, descriptors, network or ZBL settings.");
  }
  if (!std::getline(in, line) || (para.restart == 1 && line != plan_)) {
    PRINT_INPUT_ERROR("gnep.restart: training plan changed. Keep the original epoch, batch, "
                      "loss, optimizer and learning-rate settings for restart 1.");
  }
  if (!std::getline(in, line) || (para.restart == 1 && line != data_)) {
    PRINT_INPUT_ERROR("gnep.restart: train.xyz or test.xyz changed.");
  }
  expect(in, "q_scaler");
  read_values(in, para.q_scaler_cpu, "q_scaler", true);
  if (para.restart != 1) {
    para.restart = 2;
    printf("Fine-tuning from gnep.restart with saved q_scaler and a fresh optimizer.\n");
    return;
  }

  expect(in, "progress");
  int epoch;
  float lr;
  if (
    !(in >> epoch >> step >> lr) || epoch < 1 || epoch > para.epoch ||
    step != static_cast<long long>(epoch) * num_batches || !std::isfinite(lr) || lr < 0) {
    PRINT_INPUT_ERROR("gnep.restart: invalid epoch, update count or learning rate.");
  }
  if (epoch == para.epoch) {
    PRINT_INPUT_ERROR("gnep.restart: training already completed. Use restart 2 for fine-tuning.");
  }
  expect(in, "adam");
  if (
    !(in >> beta1 >> beta2 >> eps >> norm_average) || !std::isfinite(norm_average) ||
    norm_average < 0) {
    PRINT_INPUT_ERROR("gnep.restart: invalid Adam or gradient clipping state.");
  }
  m.resize(parameters.size());
  v.resize(parameters.size());
  read_moments(in, m, "m", false);
  read_moments(in, v, "v", true);
  expect(in, "batch_indices");
  batch_indices.resize(num_batches);
  std::vector<bool> seen(num_batches);
  for (int& id : batch_indices) {
    if (!(in >> id) || id < 0 || id >= num_batches || seen[id]) {
      PRINT_INPUT_ERROR("gnep.restart: invalid batch permutation.");
    }
    seen[id] = true;
  }
  expect(in, "rng");
  if (!(in >> shuffle_rng)) {
    PRINT_INPUT_ERROR("gnep.restart: invalid shuffle RNG.");
  }
  expect(in, "checksum");
  printf(
    "Resuming gnep.restart after epoch %d and %d updates. Last learning rate %.9g.\n",
    epoch,
    step,
    lr);
}

// Both nep.txt and gnep.restart use the same round-trip decimal representation.
void GNEPRestart::format_parameters(const float* values, int count)
{
  parameter_lines_.resize(count);
  for (int i = 0; i < count; ++i) {
    auto& line = parameter_lines_[i];
    const int n = std::snprintf(line.data(), line.size(), "%.9g\n", values[i]);
    if (n < 0 || size_t(n) >= line.size() || !std::isfinite(values[i])) {
      PRINT_INPUT_ERROR("Cannot write a finite GNEP model parameter.");
    }
  }
}

bool GNEPRestart::write(const std::vector<float>& scaler, int epoch, float lr) const
{
  std::ostringstream out;
  out << std::setprecision(9);
  // Legacy readers consume the numeric prefix only.
  for (const auto& line : parameter_lines_) {
    out << line.data();
  }
  out << "# gnep_restart_version 2\n" << model_ << '\n' << plan_ << '\n' << data_ << "\n# q_scaler";
  for (float value : scaler) {
    if (!std::isfinite(value) || value <= 0.0f) {
      return false;
    }
    out << ' ' << value;
  }
  out << "\n# progress " << epoch << ' ' << step << ' ' << lr << "\n# adam " << beta1 << ' '
      << beta2 << ' ' << eps << ' ' << norm_average;
  out << std::hex;
  for (const auto* values : {&m, &v}) {
    out << (values == &m ? "\n# m" : "\n# v");
    for (float value : *values) {
      if (!std::isfinite(value)) {
        return false;
      }
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      out << ' ' << bits;
    }
  }
  out << std::dec << "\n# batch_indices";
  for (int id : batch_indices) {
    out << ' ' << id;
  }
  out << "\n# rng " << shuffle_rng << '\n';
  if (!out || !std::isfinite(norm_average) || norm_average < 0 || !std::isfinite(lr)) {
    return false;
  }
  std::string data = out.str();
  uint64_t hash = offset;
  hash_bytes(hash, data.data(), data.size());
  data += "# checksum " + std::to_string(hash) + '\n';
  return replace_restart(data);
}
