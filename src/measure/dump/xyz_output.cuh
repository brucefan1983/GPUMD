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
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

void close_xyz(FILE* file);

class XYZ_Output
{
public:
  XYZ_Output();
  ~XYZ_Output() { wait(); }
  void submit(FILE* file);
  void wait();
  void begin(
    int rows,
    const std::vector<std::string>& symbols,
    const std::vector<int>& types,
    int precision,
    const int* ids = nullptr,
    bool packed = false);
  void add(const double* values, int width = 1);
  void add(const float* values, int width = 1);
  void mass(const double* values);
  void velocity(const double* values, bool replica = false);
  void virial(const double* values, const int* order);
  void group(const int* labels) { groups_.push_back(labels); }
  void write(FILE* file, bool restart = false);

private:
  enum class Unit { Raw, Velocity, ReplicaVelocity };
  struct Column {
    const double* number;
    const float* scalar;
    Unit unit;
    bool global;
    double get(int row, int id) const;
  };
  static constexpr int max_threads = 8;
  int limit_ = 1;
  std::thread writer_;
  bool async_ = true;
  bool written_ = true;
  std::vector<std::string> saved_symbols_;
  std::vector<int> saved_indices_;
  std::vector<double> saved_values_;
  bool snapshot();
  void write_frame(FILE* file, int threads);
  std::string blocks_[max_threads];
  int thread_count() const;
  void format_block(int block, int first, int last, bool restart);
  bool write_blocks(FILE* file, int threads, bool restart);

  int rows_ = 0;
  size_t stride_ = 0;
  const char* format_ = nullptr;
  const std::vector<std::string>* symbols_ = nullptr;
  const int* types_ = nullptr;
  const int* ids_ = nullptr;
  bool packed_ = false;
  std::vector<Column> columns_;
  std::vector<const int*> groups_;
};
