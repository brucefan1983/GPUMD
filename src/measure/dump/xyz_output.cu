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

#include "utilities/common.cuh"
#include "xyz_output.cuh"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <new>
#include <thread>

void close_xyz(FILE* file)
{
  if (file && fclose(file) != 0) {
    fprintf(stderr, "Failed to close XYZ file.\n");
    exit(1);
  }
}

XYZ_Output::XYZ_Output()
{
  static const unsigned cores = std::thread::hardware_concurrency();
  if (cores)
    limit_ = cores < max_threads ? int(cores) : max_threads;
  if (const char* value = std::getenv("GPUMD_OUTPUT_THREADS")) {
    if (*value < '1' || *value > '8' || value[1]) {
      fprintf(stderr, "GPUMD_OUTPUT_THREADS must be between 1 and 8.\n");
      exit(1);
    }
    limit_ = *value - '0';
  }
  if (const char* value = std::getenv("GPUMD_ASYNC_XYZ")) {
    if ((*value != '0' && *value != '1') || value[1]) {
      fprintf(stderr, "GPUMD_ASYNC_XYZ must be 0 or 1.\n");
      exit(1);
    }
    async_ = *value == '1';
  }
}

void XYZ_Output::begin(
  int rows,
  const std::vector<std::string>& symbols,
  const std::vector<int>& types,
  int precision,
  const int* ids,
  bool packed)
{
  wait();
  rows_ = rows;
  stride_ = packed ? size_t(rows) : types.size();
  if (precision == 8)
    format_ = " %.8f";
  else
    format_ = precision == 9 ? " %.9g" : precision == 16 ? " %.16g" : " %.17g";
  symbols_ = &symbols;
  types_ = types.data();
  ids_ = ids;
  packed_ = packed;
  columns_.clear();
  groups_.clear();
}

void XYZ_Output::add(const double* values, int width)
{
  for (int d = 0; d < width && rows_; ++d)
    columns_.push_back({values + d * stride_, nullptr, Unit::Raw, false});
}

void XYZ_Output::add(const float* values, int width)
{
  for (int d = 0; d < width && rows_; ++d)
    columns_.push_back({nullptr, values + d * stride_, Unit::Raw, false});
}

void XYZ_Output::mass(const double* values)
{
  columns_.push_back({values, nullptr, Unit::Raw, true});
}

void XYZ_Output::velocity(const double* values, bool replica)
{
  const Unit unit = replica ? Unit::ReplicaVelocity : Unit::Velocity;
  for (int d = 0; d < 3 && rows_; ++d)
    columns_.push_back({values + d * stride_, nullptr, unit, false});
}

void XYZ_Output::virial(const double* values, const int* order)
{
  for (int d = 0; d < 9 && rows_; ++d)
    add(values + order[d] * stride_);
}

double XYZ_Output::Column::get(int row, int id) const
{
  const int i = global ? id : row;
  if (scalar)
    return scalar[i];
  if (unit == Unit::Velocity)
    return number[i] * (1.0 / TIME_UNIT_CONVERSION);
  if (unit == Unit::ReplicaVelocity)
    return number[i] / TIME_UNIT_CONVERSION;
  return number[i];
}

int XYZ_Output::thread_count() const { return rows_ < 4000 ? 1 : std::min(limit_, rows_ / 2000); }

void XYZ_Output::format_block(int block, int first, int last, bool restart)
try {
  auto& text = blocks_[block];
  text.clear();
  text.reserve(size_t(last - first) * (8 + 16 * columns_.size() + 4 * groups_.size()));
  char value[336];
  for (int n = first; n < last; ++n) {
    const int id = ids_ ? ids_[n] : n;
    text += (*symbols_)[types_[id]];
    for (const auto& column : columns_) {
      const int length =
        std::snprintf(value, sizeof(value), format_, column.get(packed_ ? n : id, id));
      if (length < 0 || size_t(length) >= sizeof(value)) {
        text.clear();
        return;
      }
      text.append(value, length);
    }
    for (const int* group : groups_) {
      const int length = std::snprintf(value, sizeof(value), " %d", group[id]);
      if (length < 0 || size_t(length) >= sizeof(value)) {
        text.clear();
        return;
      }
      text.append(value, length);
    }
    if (restart)
      text += ' ';
    text += '\n';
  }
} catch (const std::exception&) {
  blocks_[block].clear();
}

bool XYZ_Output::write_blocks(FILE* file, int threads, bool restart)
{
  const int block_size = std::min(16384, 1 + (rows_ - 1) / threads);
  for (int first = 0; first < rows_;) {
    const int count = std::min(threads, 1 + (rows_ - first - 1) / block_size);
    std::thread workers[max_threads];
    for (int b = 1; b < count; ++b) {
      const int begin = first + b * block_size;
      const int end = begin + std::min(block_size, rows_ - begin);
      try {
        workers[b] = std::thread(&XYZ_Output::format_block, this, b, begin, end, restart);
      } catch (const std::exception&) {
        format_block(b, begin, end, restart);
      }
    }
    format_block(0, first, first + std::min(block_size, rows_ - first), restart);
    bool ok = true;
    for (int b = 0; b < count; ++b) {
      if (workers[b].joinable())
        workers[b].join();
      const auto& text = blocks_[b];
      if (ok && (text.empty() || fwrite(text.data(), 1, text.size(), file) != text.size()))
        ok = false;
    }
    if (!ok)
      return false;
    first += std::min(count * block_size, rows_ - first);
  }
  return true;
}

bool XYZ_Output::snapshot()
{
  try {
    saved_symbols_ = *symbols_;
    saved_indices_.resize((1 + groups_.size()) * rows_);
    saved_values_.resize(columns_.size() * rows_);
  } catch (const std::bad_alloc&) {
    return false;
  }
  symbols_ = &saved_symbols_;
  int* types = saved_indices_.data();
  for (int n = 0; n < rows_; ++n)
    types[n] = types_[ids_ ? ids_[n] : n];
  types_ = types;
  for (size_t g = 0; g < groups_.size(); ++g) {
    int* labels = types + (g + 1) * rows_;
    for (int n = 0; n < rows_; ++n)
      labels[n] = groups_[g][ids_ ? ids_[n] : n];
    groups_[g] = labels;
  }
  for (size_t d = 0; d < columns_.size(); ++d) {
    auto& column = columns_[d];
    double* data = saved_values_.data() + d * rows_;
    if (column.number && (!ids_ || (packed_ && !column.global))) {
      std::copy_n(column.number, rows_, data);
      column.number = data;
    } else {
      for (int n = 0; n < rows_; ++n) {
        const int id = ids_ ? ids_[n] : n;
        data[n] = column.get(packed_ ? n : id, id);
      }
      column = {data, nullptr, Unit::Raw, false};
    }
  }
  ids_ = nullptr;
  return true;
}

void XYZ_Output::write_frame(FILE* file, int threads)
{
  written_ = write_blocks(file, threads, false) && !fflush(file) && !ferror(file);
}

static std::thread* pending_writer = nullptr;

static void finish_xyz()
{
  if (pending_writer && pending_writer->joinable())
    pending_writer->join();
}

void XYZ_Output::wait()
{
  if (writer_.joinable()) {
    writer_.join();
    pending_writer = nullptr;
  }
  if (!written_) {
    fprintf(stderr, "Failed to write XYZ data.\n");
    exit(1);
  }
}

void XYZ_Output::submit(FILE* file)
{
  const int threads = thread_count();
  const size_t bytes = sizeof(int) * (1 + groups_.size()) + sizeof(double) * columns_.size();
  if (threads == 1 || !async_ || size_t(rows_) > (128 * 1024 * 1024) / bytes || !snapshot()) {
    write(file);
    return;
  }
  static const bool registered = std::atexit(finish_xyz) == 0;
  if (!registered || pending_writer) {
    write(file);
    return;
  }
  try {
    writer_ = std::thread(&XYZ_Output::write_frame, this, file, threads);
    pending_writer = &writer_;
  } catch (const std::exception&) {
    write(file);
  }
}

void XYZ_Output::write(FILE* file, bool restart)
{
  const int threads = thread_count();
  bool ok = true;
  if (threads > 1)
    ok = write_blocks(file, threads, restart);
  else {
    for (int n = 0; n < rows_; ++n) {
      const int id = ids_ ? ids_[n] : n;
      fprintf(file, "%s", (*symbols_)[types_[id]].c_str());
      for (const auto& column : columns_)
        fprintf(file, format_, column.get(packed_ ? n : id, id));
      for (const int* group : groups_)
        fprintf(file, " %d", group[id]);
      fputs(restart ? " \n" : "\n", file);
    }
  }
  if (!ok || fflush(file) || ferror(file)) {
    fprintf(stderr, "Failed to write XYZ data.\n");
    exit(1);
  }
}
