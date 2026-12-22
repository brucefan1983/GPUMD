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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "parameters.cuh"
#include "utilities/error.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <utility>

namespace
{
template <typename T>
T read_number(const std::string& token, const std::string& context)
{
  std::istringstream input(token);
  T value;
  if (!(input >> value) || input.peek() != std::char_traits<char>::eof() || !std::isfinite(value)) {
    PRINT_INPUT_ERROR(("Invalid number '" + token + "' " + context + ".").c_str());
  }
  return value;
}

struct Keyword_Values {
  const std::vector<std::string>& tokens;
  const std::string& context;
  std::size_t position = 1;

  const std::string& next()
  {
    if (position == tokens.size()) {
      PRINT_INPUT_ERROR(("Missing value " + context + ".").c_str());
    }
    return tokens[position++];
  }

  template <typename T>
  T read()
  {
    return read_number<T>(next(), context);
  }
};

std::string model_location(const std::string& filename, int line_number)
{
  return filename + ":" + std::to_string(line_number);
}

void model_error(const std::string& filename, int line_number, const std::string& message)
{
  PRINT_INPUT_ERROR((message + " at " + model_location(filename, line_number) + ".").c_str());
}

int checked_size(const long long size)
{
  if (size <= 0 || size > std::numeric_limits<int>::max()) {
    PRINT_INPUT_ERROR("NeSK model size exceeds the supported integer range.");
  }
  return static_cast<int>(size);
}
} // namespace

Parameters::Parameters(const std::string& input_file)
{
  read_input(input_file);
  if (prediction == 1) {
    read_model_file("nesk.txt");
  }
  validate();
  derive_model_sizes();
  if (prediction == 1 && model_scaler_.size() != static_cast<std::size_t>(dim)) {
    PRINT_INPUT_ERROR("NeSK q_scaler count does not match the model architecture.");
  }
  if (band_max != 0) {
    derive_band_weights();
  }
}

void Parameters::read_input(const std::string& filename)
{
  std::ifstream input(filename);
  if (!input.is_open()) {
    PRINT_INPUT_ERROR(("Failed to open " + filename + ".").c_str());
  }

  std::string line;
  int line_number = 0;
  std::set<std::string> keywords;
  while (std::getline(input, line)) {
    ++line_number;
    const auto tokens = get_tokens_without_comments(line);
    if (!tokens.empty()) {
      keywords.insert(tokens[0]);
      parse_keyword(tokens, filename + ":" + std::to_string(line_number));
    }
  }
  if (input.bad()) {
    PRINT_INPUT_ERROR(("Failed to read " + filename + ".").c_str());
  }
  if (prediction == 1) {
    const std::set<std::string> controls = {"prediction", "band_range"};
    for (const auto& keyword : keywords) {
      if (!controls.count(keyword)) {
        PRINT_INPUT_ERROR(("Keyword '" + keyword + "' is not used in prediction mode.").c_str());
      }
    }
    if (!keywords.count("band_range")) {
      band_max = 0;
    }
  }
}

void Parameters::read_model_file(const std::string& filename)
{
  std::ifstream input(filename);
  if (!input.is_open()) {
    PRINT_INPUT_ERROR(("Failed to open " + filename + ".").c_str());
  }
  std::string line;
  int line_number = 1;
  if (!std::getline(input, line)) {
    model_error(filename, line_number, "Empty NeSK model");
  }
  auto tokens = get_tokens(line.substr(0, line.find('#')));
  if (tokens.empty() || tokens[0] != "nesk") {
    model_error(filename, line_number, "Expected nesk N symbol1 ... symbolN on the first line");
  }
  tokens[0] = "type";
  parse_keyword(tokens, model_location(filename, line_number));

  std::set<std::string> fields = {
    "format_version", "basis", "cutoff", "n_max", "basis_size", "l_max", "neuron", "energy_shift"};
  std::set<std::string> blocks = {"parameters", "q_scaler"};
  while (std::getline(input, line)) {
    ++line_number;
    tokens = get_tokens(line.substr(0, line.find('#')));
    if (tokens.empty()) {
      continue;
    }
    convert_to_lowercase(tokens[0]);
    if (tokens[0] == "@") {
      if (tokens.size() != 3) {
        model_error(filename, line_number, "Expected @ name count");
      }
      std::string name = tokens[1];
      convert_to_lowercase(name);
      if (!blocks.erase(name)) {
        model_error(filename, line_number, "Unknown or duplicate model block '" + name + "'");
      }
      const int count = read_number<int>(tokens[2], model_location(filename, line_number));
      if (count <= 0) {
        model_error(filename, line_number, "Model block count must be positive");
      }
      int remaining = count;
      while (remaining > 0 && std::getline(input, line)) {
        ++line_number;
        tokens = get_tokens(line.substr(0, line.find('#')));
        if (tokens.size() > static_cast<std::size_t>(remaining)) {
          model_error(filename, line_number, "Too many values in model block '" + name + "'");
        }
        for (const auto& token : tokens) {
          const double value = read_number<double>(token, model_location(filename, line_number));
          if (std::fabs(value) > std::numeric_limits<float>::max()) {
            model_error(
              filename, line_number, "Model block value is outside the single-precision GPU range");
          }
          if (name == "parameters") {
            model_parameters_.push_back(value);
          } else {
            const float scale = static_cast<float>(value);
            if (!(scale > 0.0f)) {
              model_error(
                filename, line_number, "q_scaler values must be positive in single precision");
            }
            model_scaler_.push_back(scale);
          }
          --remaining;
        }
      }
      if (remaining != 0) {
        model_error(filename, line_number, "Incomplete model block '" + name + "'");
      }
    } else {
      const auto& name = tokens[0];
      if (!fields.erase(name)) {
        model_error(filename, line_number, "Unknown or duplicate model field '" + name + "'");
      }
      if (name == "format_version") {
        if (
          tokens.size() != 2 ||
          read_number<int>(tokens[1], model_location(filename, line_number)) != 1) {
          model_error(filename, line_number, "Unsupported NeSK format_version");
        }
      } else if (name == "energy_shift") {
        if (tokens.size() != 2) {
          model_error(filename, line_number, "Expected one energy_shift value");
        }
        model_energy_shift_ = read_number<double>(tokens[1], model_location(filename, line_number));
      } else {
        parse_keyword(tokens, model_location(filename, line_number));
      }
    }
  }
  if (input.bad()) {
    model_error(filename, line_number, "Failed to read NeSK model");
  }
  if (!fields.empty()) {
    model_error(filename, line_number, "Missing model field '" + *fields.begin() + "'");
  }
  if (!blocks.empty()) {
    model_error(filename, line_number, "Missing model block '" + *blocks.begin() + "'");
  }
}

void Parameters::write_model_file(
  const std::string& filename,
  const double* parameters,
  const std::vector<float>& scaler,
  const double energy_shift) const
{
  std::ofstream output(filename);
  if (!output.is_open()) {
    PRINT_INPUT_ERROR(("Failed to open " + filename + " for writing.").c_str());
  }
  if (scaler.size() != static_cast<std::size_t>(dim) || !std::isfinite(energy_shift)) {
    PRINT_INPUT_ERROR("Invalid NeSK model data.");
  }
  output << std::setprecision(17) << "nesk " << num_types;
  for (const auto& element : elements) {
    output << " " << element;
  }
  output << "\nformat_version 1\n";
  output << "basis " << basis_ << "\n";
  output << "cutoff " << rc_radial << " " << rc_angular << " " << rc_hopping << "\n";
  output << "n_max " << n_max_radial << " " << n_max_angular << "\n";
  output << "basis_size " << basis_size_radial << " " << basis_size_angular << "\n";
  output << "l_max " << L_max << "\n";
  output << "neuron " << num_neurons_onsite << " " << num_neurons_hopping << "\n";
  output << "energy_shift " << energy_shift << "\n";
  output << "@ parameters " << number_of_variables << "\n";
  output << std::scientific << std::setprecision(16);
  for (int v = 0; v < number_of_variables; ++v) {
    output << parameters[v] << "\n";
  }
  output << "@ q_scaler " << scaler.size() << "\n";
  output << std::setprecision(9);
  for (float value : scaler) {
    output << value << "\n";
  }
  output.close();
  if (!output) {
    PRINT_INPUT_ERROR(("Failed to write " + filename + ".").c_str());
  }
}

void Parameters::parse_keyword(const std::vector<std::string>& tokens, const std::string& location)
{
  const std::string& keyword = tokens[0];
  const std::string context = "for keyword '" + keyword + "' at " + location;
  Keyword_Values values{tokens, context};

  if (keyword == "type") {
    if (!elements.empty()) {
      PRINT_INPUT_ERROR(
        ("The type keyword can only be specified once (" + location + ").").c_str());
    }
    num_types = values.read<int>();
    if (num_types <= 0 || tokens.size() - values.position != static_cast<std::size_t>(num_types)) {
      PRINT_INPUT_ERROR(
        ("Expected type N symbol1 ... symbolN with positive N at " + location + ".").c_str());
    }
    elements.assign(tokens.begin() + values.position, tokens.end());
    return;
  }

  if (keyword == "prediction") {
    prediction = values.read<int>();
  } else if (keyword == "basis") {
    basis_ = values.next();
  } else if (keyword == "cutoff") {
    rc_radial = values.read<double>();
    rc_angular = values.read<double>();
    rc_hopping = values.read<double>();
  } else if (keyword == "n_max") {
    n_max_radial = values.read<int>();
    n_max_angular = values.read<int>();
  } else if (keyword == "basis_size") {
    basis_size_radial = values.read<int>();
    basis_size_angular = values.read<int>();
  } else if (keyword == "l_max") {
    L_max = values.read<int>();
  } else if (keyword == "neuron") {
    num_neurons_onsite = values.read<int>();
    num_neurons_hopping = values.read<int>();
  } else if (keyword == "epoch") {
    maximum_epoch = values.read<int>();
  } else if (keyword == "seed") {
    seed = values.read<int>();
  } else if (keyword == "learning_rate") {
    learning_rate = values.read<double>();
  } else if (keyword == "weight_decay") {
    weight_decay = values.read<double>();
  } else if (keyword == "batch") {
    k_batch = values.read<int>();
  } else if (keyword == "band_range") {
    band_min = values.read<int>();
    band_max = values.read<int>();
    if (band_min < 0 || band_max <= band_min) {
      PRINT_INPUT_ERROR("band_range must satisfy 0 <= min < max.");
    }
  } else if (keyword == "band_weight") {
    BandWeightRange range;
    range.band_min = values.read<int>();
    range.band_max = values.read<int>();
    range.weight = values.read<double>();
    band_weight_ranges_.push_back(range);
  } else {
    PRINT_INPUT_ERROR(("Unknown keyword '" + keyword + "' at " + location + ".").c_str());
  }

  if (values.position != tokens.size()) {
    PRINT_INPUT_ERROR(("Too many values " + context + ".").c_str());
  }
}

void Parameters::validate() const
{
  if (prediction != 0 && prediction != 1) {
    PRINT_INPUT_ERROR("prediction must be 0 or 1.");
  }
  if (elements.empty()) {
    PRINT_INPUT_ERROR("The type keyword is required: type N symbol1 ... symbolN.");
  }
  for (std::size_t i = 0; i < elements.size(); ++i) {
    if (elements[i].empty()) {
      PRINT_INPUT_ERROR("Element symbols cannot be empty.");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (elements[i] == elements[j]) {
        PRINT_INPUT_ERROR(("Duplicate element symbol '" + elements[i] + "'.").c_str());
      }
    }
  }
  if (basis_ != "sp3" && basis_ != "sp3sstar" && basis_ != "sp3d5" && basis_ != "sp3d5sstar") {
    PRINT_INPUT_ERROR("basis must be one of: sp3, sp3sstar, sp3d5, sp3d5sstar.");
  }
  if (rc_radial <= 0.0 || rc_angular <= 0.0 || rc_hopping <= 0.0) {
    PRINT_INPUT_ERROR("All cutoff radii must be positive.");
  }
  for (double cutoff : {rc_radial, rc_angular, rc_hopping}) {
    if (cutoff < std::numeric_limits<float>::min() || cutoff > std::numeric_limits<float>::max()) {
      PRINT_INPUT_ERROR("Cutoff radii are outside the single-precision GPU range.");
    }
  }
  if (rc_angular > rc_radial) {
    PRINT_INPUT_ERROR("rc_angular must not exceed rc_radial.");
  }
  if (rc_hopping > rc_radial) {
    PRINT_INPUT_ERROR("Factorized hopping requires rc_hopping <= rc_radial.");
  }
  if (n_max_radial < 0 || n_max_angular < 0 || basis_size_radial < 0 || basis_size_angular < 0) {
    PRINT_INPUT_ERROR("Descriptor orders must be non-negative.");
  }
  if (
    n_max_radial > 16 || n_max_angular > 16 || basis_size_radial > 16 || basis_size_angular > 16) {
    PRINT_INPUT_ERROR(
      "n_max and basis_size cannot exceed 16 in the current NEP descriptor implementation.");
  }
  if (L_max <= 0 || L_max > 8) {
    PRINT_INPUT_ERROR("l_max must be in [1, 8].");
  }
  if (num_neurons_onsite <= 0 || num_neurons_hopping <= 0) {
    PRINT_INPUT_ERROR("Neuron counts must be positive.");
  }
  if (maximum_epoch <= 0) {
    PRINT_INPUT_ERROR("epoch must be positive.");
  }
  if (seed < 0) {
    PRINT_INPUT_ERROR("seed must be non-negative.");
  }
  if (learning_rate <= 0.0 || !std::isfinite(learning_rate)) {
    PRINT_INPUT_ERROR("learning_rate must be finite and positive.");
  }
  if (weight_decay < 0.0 || !std::isfinite(weight_decay)) {
    PRINT_INPUT_ERROR("weight_decay must be finite and non-negative.");
  }
  if (learning_rate < lr_min) {
    PRINT_INPUT_ERROR("learning_rate must be at least the internal minimum learning rate.");
  }
  if (k_batch <= 0) {
    PRINT_INPUT_ERROR("batch must be positive.");
  }
  if (!prediction || band_max != 0) {
    validate_band_selection();
  }
  if (!prediction && maximum_epoch < band_max - band_min) {
    PRINT_INPUT_ERROR("epoch must be at least the number of selected bands.");
  }
}

void Parameters::resolve_prediction_band_count(const int count)
{
  if (prediction != 1 || band_max != 0 || count <= 0) {
    PRINT_INPUT_ERROR("Invalid automatic prediction band range.");
  }
  band_max = count;
  validate_band_selection();
  derive_band_weights();
}

void Parameters::validate_band_selection() const
{
  if (band_min < 0 || band_max <= band_min) {
    PRINT_INPUT_ERROR("band_range must satisfy 0 <= min < max.");
  }
  for (const auto& range : band_weight_ranges_) {
    if (
      range.band_min < band_min || range.band_max > band_max || range.band_max <= range.band_min) {
      PRINT_INPUT_ERROR("Each band_weight range must lie inside band_range and satisfy min < max.");
    }
    if (!std::isfinite(range.weight) || range.weight < 0.0) {
      PRINT_INPUT_ERROR("band_weight values must be finite and non-negative.");
    }
  }
}

int Parameters::hopping_block_size(const int outputs) const
{
  return checked_size(
    static_cast<long long>(num_neurons_hopping) * (dim + 1 + dim_radial) + dim_radial +
    outputs * (dim_radial + 1));
}

void Parameters::derive_model_sizes()
{
  if (basis_ == "sp3") {
    orbitals_per_atom = 4;
    num_onsite_outputs = 2;
    num_hopping_outputs_homo = 4;
    num_hopping_outputs_hetero = 5;
  } else if (basis_ == "sp3sstar") {
    orbitals_per_atom = 5;
    num_onsite_outputs = 3;
    num_hopping_outputs_homo = 7;
    num_hopping_outputs_hetero = 10;
  } else if (basis_ == "sp3d5") {
    orbitals_per_atom = 9;
    num_onsite_outputs = 3;
    num_hopping_outputs_homo = 10;
    num_hopping_outputs_hetero = 14;
  } else if (basis_ == "sp3d5sstar") {
    orbitals_per_atom = 10;
    num_onsite_outputs = 4;
    num_hopping_outputs_homo = 14;
    num_hopping_outputs_hetero = 21;
  } else {
    PRINT_INPUT_ERROR("Internal error: unsupported basis.");
  }
  max_hopping_outputs = (num_types > 1) ? num_hopping_outputs_hetero : num_hopping_outputs_homo;

  dim_radial = n_max_radial + 1;
  const int dim_angular = (n_max_angular + 1) * L_max;
  dim = dim_radial + dim_angular;
  if (dim_angular > 90) {
    PRINT_INPUT_ERROR("The angular descriptor dimension cannot exceed 90.");
  }

  num_c_radial = (n_max_radial + 1) * (basis_size_radial + 1);
  const int num_c_angular = (n_max_angular + 1) * (basis_size_angular + 1);
  descriptor_block_size = num_c_radial + num_c_angular;

  onsite_block_size = checked_size(
    static_cast<long long>(num_neurons_onsite) * (dim + 1 + num_onsite_outputs) +
    num_onsite_outputs);
  offset_hopping = checked_size(static_cast<long long>(num_types) * onsite_block_size);
  const int ordered_pairs = checked_size(static_cast<long long>(num_types) * num_types);
  number_of_variables_descriptor =
    checked_size(static_cast<long long>(ordered_pairs) * descriptor_block_size);
  num_element_pairs = static_cast<int>((static_cast<long long>(ordered_pairs) + num_types) / 2);
  const int homo_block_size = hopping_block_size(num_hopping_outputs_homo);
  const int hetero_block_size = hopping_block_size(num_hopping_outputs_hetero);
  const long long hopping_size =
    static_cast<long long>(num_types) * homo_block_size +
    static_cast<long long>(num_element_pairs - num_types) * hetero_block_size;
  offset_descriptor = checked_size(offset_hopping + hopping_size);
  number_of_variables =
    checked_size(static_cast<long long>(offset_descriptor) + number_of_variables_descriptor);
  if (
    prediction == 1 && model_parameters_.size() != static_cast<std::size_t>(number_of_variables)) {
    PRINT_INPUT_ERROR("NeSK parameter count does not match the model architecture.");
  }
  hopping_pair_offsets.assign(num_element_pairs, 0);
  hopping_pair_outputs.assign(num_element_pairs, 0);
  int hopping_offset = 0;
  for (int a = 0; a < num_types; ++a) {
    for (int b = a; b < num_types; ++b) {
      const int p = unordered_type_pair_index(a, b);
      hopping_pair_offsets[p] = hopping_offset;
      hopping_pair_outputs[p] = hopping_outputs_for_pair(a, b);
      hopping_offset += a == b ? homo_block_size : hetero_block_size;
    }
  }
}

void Parameters::derive_band_weights()
{
  const int num_selected = band_max - band_min;
  band_weights.assign(num_selected, 1.0);

  for (const auto& range : band_weight_ranges_) {
    for (int n = range.band_min; n < range.band_max; ++n) {
      band_weights[n - band_min] = range.weight;
    }
  }

  band_weight_sum = 0.0;
  for (const double weight : band_weights) {
    band_weight_sum += weight;
  }
  if (!(band_weight_sum > 0.0) || !std::isfinite(band_weight_sum)) {
    PRINT_INPUT_ERROR("Selected band weights must have a finite, positive sum.");
  }
  if (!prediction && !(band_weights.front() > 0.0)) {
    PRINT_INPUT_ERROR("The lowest selected band must have positive band_weight during training.");
  }
}

int Parameters::unordered_type_pair_index(int type_a, int type_b) const
{
  if (type_a < 0 || type_a >= num_types || type_b < 0 || type_b >= num_types) {
    return -1;
  }
  if (type_a > type_b) {
    std::swap(type_a, type_b);
  }
  return type_a * num_types - type_a * (type_a - 1) / 2 + (type_b - type_a);
}

int Parameters::hopping_outputs_for_pair(const int type_a, const int type_b) const
{
  return type_a == type_b ? num_hopping_outputs_homo : num_hopping_outputs_hetero;
}

void Parameters::print() const
{
  print_line_1();
  printf("NeSK parameters\n");
  print_line_2();
  printf("type          = %d", num_types);
  for (const auto& element : elements) {
    printf(" %s", element.c_str());
  }
  printf("\n");
  printf("basis         = %s\n", basis_.c_str());
  printf("cutoff        = %g %g %g A\n", rc_radial, rc_angular, rc_hopping);
  printf("n_max         = %d %d\n", n_max_radial, n_max_angular);
  printf("basis_size    = %d %d\n", basis_size_radial, basis_size_angular);
  printf("l_max         = %d\n", L_max);
  printf("neuron        = %d %d\n", num_neurons_onsite, num_neurons_hopping);
  printf("\nband_range    = %d %d\n", band_min, band_max);
  if (!prediction) {
    const int num_bands = band_max - band_min;
    for (int first = 0; first < num_bands;) {
      int last = first + 1;
      while (last < num_bands && band_weights[last] == band_weights[first]) {
        ++last;
      }
      if (first == 0 && last == num_bands) {
        printf("band_weight   = %.9g (all bands)\n", band_weights[first]);
      } else {
        printf(
          "band_weight   = %d %d %.9g\n", band_min + first, band_min + last, band_weights[first]);
      }
      first = last;
    }
    printf("\nbatch         = %d\n", k_batch);
    printf("epoch         = %d\n", maximum_epoch);
    printf("seed          = %d\n", seed);
    printf("learning_rate = %g\n", learning_rate);
    printf("weight_decay  = %g\n", weight_decay);
  }
  printf("\nNumber of orbitals per atom = %d\n", orbitals_per_atom);
  printf("Descriptor dimension        = %d\n", dim);
  printf("Number of parameters        = %d\n", number_of_variables);
}
