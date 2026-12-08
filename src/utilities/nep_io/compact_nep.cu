/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version. GPUMD is distributed in the hope that it will be useful, but
   WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
   PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details. You should have
   received a copy of the GNU Lesser General Public License along with GPUMD.  If not, see
   <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "compact_nep.cuh"
#include "nep_file.cuh"
#include "nep_model_file.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <vector>

struct CompactPotentialFile {
  std::string original;
  std::string compact;
  float rc_radial;
};

static std::vector<CompactPotentialFile> compact_files;
static bool compact_nep_types_available = false;
static std::vector<std::string> registered_required_species;
static bool cleanup_registered = false;

static int find_species(const std::vector<std::string>& species, const std::string& symbol)
{
  for (int n = 0; n < static_cast<int>(species.size()); ++n) {
    if (species[n] == symbol) {
      return n;
    }
  }
  return -1;
}

void register_compact_nep_required_species(const std::string& atom_symbol)
{
  if (find_species(registered_required_species, atom_symbol) < 0) {
    registered_required_species.push_back(atom_symbol);
  }
}

static bool is_compactable_nep(const std::vector<std::string>& tokens)
{
  if (tokens.size() < 3) {
    return false;
  }
  return NEP_File::is_nep_header(tokens[0]);
}

static std::vector<std::string> get_potential_files(const RunInput& run_input)
{
  std::vector<std::string> files;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "potential") {
      files.push_back(line.tokens[1]);
    }
  }
  return files;
}

static std::vector<std::string> get_first_line(const std::string& filename)
{
  std::ifstream input(filename);
  if (!input.is_open()) {
    std::string error = "Cannot open potential file " + filename + ".";
    PRINT_INPUT_ERROR(error.c_str());
  }
  std::vector<std::string> tokens = get_tokens(input);
  input.close();
  return tokens;
}

static void add_required_species(
  const std::vector<std::string>& species_full,
  const std::string& symbol,
  std::vector<int>& required)
{
  int type = find_species(species_full, symbol);
  if (type < 0) {
    std::string error = "The active species " + symbol + " is not supported by the potential.";
    PRINT_INPUT_ERROR(error.c_str());
  }
  required[type] = 1;
}

static void add_mc_species(
  const std::vector<std::string>& species_full,
  std::vector<int>& required,
  const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (tokens.size() < 7 || tokens[0] != "mc") {
      continue;
    }
    if (tokens[1] != "sgc" && tokens[1] != "vcsgc") {
      continue;
    }
    int num_types_mc = 0;
    if (!is_valid_int(tokens[6].c_str(), &num_types_mc) || num_types_mc < 1) {
      continue;
    }
    for (int n = 0; n < num_types_mc; ++n) {
      int index = 7 + n * 2;
      if (index >= static_cast<int>(tokens.size())) {
        break;
      }
      add_required_species(species_full, tokens[index], required);
    }
  }
}

static std::string get_compact_filename(const int file_index)
{
#ifdef _WIN32
  const int process_id = _getpid();
#else
  const int process_id = getpid();
#endif
  std::string compact_filename = ".gpumd_nep_" +
                                 std::to_string(static_cast<long long>(process_id)) + "_" +
                                 std::to_string(file_index) + ".tmp";
  return compact_filename;
}

static bool make_compact_model_file(
  const std::string& filename,
  const std::vector<std::string>& active_species,
  const int file_index,
  CompactPotentialFile& file)
{
  std::ifstream input(filename);
  NEP_File document;
  NEP_Model_File model;
  std::string error;
  if (!model.read(input, document, error)) {
#ifdef GPUMD_WPE_ENABLED
    return false;
#else
    PRINT_INPUT_ERROR(error.c_str());
#endif
  }
  if (!model.compact(active_species, document, error)) {
    PRINT_INPUT_ERROR(error.c_str());
  }
  const std::string compact_filename = get_compact_filename(file_index);
  std::ofstream output(compact_filename);
  if (!document.write(output, error)) {
    output.close();
    std::remove(compact_filename.c_str());
    PRINT_INPUT_ERROR(error.c_str());
  }
  output.close();
  if (!output) {
    std::remove(compact_filename.c_str());
    PRINT_INPUT_ERROR("Cannot write the compact NEP potential file.");
  }
  file.original = filename;
  file.compact = compact_filename;
  file.rc_radial = *std::max_element(model.rc_radial.begin(), model.rc_radial.end());
  return true;
}

void prepare_compact_nep_files(
  std::vector<std::string>& type_symbols,
  std::vector<int>& types,
  const RunInput& run_input,
  const bool compactable)
{
  if (!cleanup_registered) {
    std::atexit(remove_compact_nep_files);
    cleanup_registered = true;
  }
  remove_compact_nep_files();
  compact_nep_types_available = false;
  if (!compactable) {
    return;
  }

  const auto potential_files = get_potential_files(run_input);
  std::vector<int> required(type_symbols.size(), 0);
  for (const int type : types) {
    required[type] = 1;
  }
  add_mc_species(type_symbols, required, run_input);
  for (const auto& symbol : registered_required_species) {
    add_required_species(type_symbols, symbol, required);
  }
  std::vector<std::string> compact_species;
  std::vector<int> type_map(type_symbols.size(), -1);
  for (size_t t = 0; t < type_symbols.size(); ++t) {
    if (required[t]) {
      type_map[t] = static_cast<int>(compact_species.size());
      compact_species.push_back(type_symbols[t]);
    }
  }

  if (compact_species.size() == type_symbols.size()) {
    compact_nep_types_available = true;
    return;
  }

  for (int n = 0; n < static_cast<int>(potential_files.size()); ++n) {
    if (
      n + 1 != static_cast<int>(potential_files.size()) &&
      !is_compactable_nep(get_first_line(potential_files[n]))) {
      continue;
    }
    CompactPotentialFile file;
    if (!make_compact_model_file(potential_files[n], compact_species, n, file)) {
      remove_compact_nep_files();
      return;
    }
    compact_files.push_back(file);
  }

  for (int& type : types) {
    type = type_map[type];
  }
  type_symbols.swap(compact_species);
  compact_nep_types_available = true;
  printf("Active atom types for this simulation:\n");
  for (int n = 0; n < static_cast<int>(type_symbols.size()); ++n) {
    printf("    type %d = %s.\n", n, type_symbols[n].c_str());
  }
  printf("    Atom type indices in run.in refer to the active atom types above.\n");
}

std::string get_compact_nep_filename(const std::string& filename)
{
  for (int n = 0; n < static_cast<int>(compact_files.size()); ++n) {
    if (compact_files[n].original == filename) {
      return compact_files[n].compact;
    }
  }
  return filename;
}

// Long-range parameters must retain the cutoff of the full, uncompressed model.
float get_original_nep_radial_cutoff(const std::string& filename, float fallback)
{
  for (const auto& file : compact_files) {
    if (file.compact == filename) {
      return file.rc_radial;
    }
  }
  return fallback;
}

std::string get_first_potential_filename(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "potential") {
      return get_compact_nep_filename(line.tokens[1]);
    }
  }
  return "";
}

bool has_compact_nep_types() { return compact_nep_types_available; }

void remove_compact_nep_files()
{
  for (int n = 0; n < static_cast<int>(compact_files.size()); ++n) {
    std::remove(compact_files[n].compact.c_str());
  }
  compact_files.clear();
}
