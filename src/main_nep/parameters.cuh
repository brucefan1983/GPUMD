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

class Parameters
{
public:
  Parameters();
  bool parse_keyword(const char** param, int num_param);
  void set_regularization_defaults();

  int batch_size;
  int num_types;
  int population_size;
  int seed;
  int maximum_generation;
  int save_potential;
  int save_potential_format;
  int save_potential_restart;
  int output_interval;
  float lambda_1;
  float lambda_2;
  int prediction;
  float sigma0;
  bool is_prediction_set;
  bool is_lambda_1_set;
  bool is_lambda_2_set;
  bool is_batch_set;
  bool is_population_set;
  bool is_seed_set;
  bool is_generation_set;
  bool is_save_potential_set;
  bool is_output_interval_set;
  int number_of_variables;

private:
  void parse_prediction(const char** param, int num_param);
  void parse_lambda_1(const char** param, int num_param);
  void parse_lambda_2(const char** param, int num_param);
  void parse_batch(const char** param, int num_param);
  void parse_population(const char** param, int num_param);
  void parse_seed(const char** param, int num_param);
  void parse_generation(const char** param, int num_param);
  void parse_save_potential(const char** param, int num_param);
  void parse_output_interval(const char** param, int num_param);
  void parse_sigma0(const char** param, int num_param);
};
