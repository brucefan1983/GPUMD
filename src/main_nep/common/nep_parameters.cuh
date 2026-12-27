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
#include "main_nep/parameter_input.cuh"
#include "main_nep/parameters.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class NEP_Parameters : public Parameters
{
public:
  NEP_Parameters();
  virtual ~NEP_Parameters() = default;
  void read(const ParameterInput& input);
  void finish_reading(const ParameterInput& input, const char* model_description = nullptr);
  virtual bool parse_keyword(const char** param, int num_param);

  int version;
  int smooth_cutoff;
  int num_neurons1;
  int basis_size_radial;
  int basis_size_angular;
  int n_max_radial;
  int n_max_angular;
  int L_max;
  int has_q_222;
  int has_q_1111;
  int has_q_112;
  int has_q_123;
  int has_q_233;
  int has_q_134;
  float lambda_e;
  float lambda_f;
  float lambda_v;
  float lambda_shear;
  float force_delta;
  bool enable_zbl;
  bool flexible_zbl;
  float zbl_rc_inner;
  float zbl_rc_outer;
  bool use_typewise_cutoff_zbl;
  float typewise_cutoff_zbl_factor;
  int output_descriptor;
  int fine_tune = 0;
  int fine_tune_descriptor = 1;
  std::string fine_tune_nep_txt = "";
  std::string fine_tune_nep_restart = "";
  bool import_q_scaler = false;
  bool nep_compile = true;

  bool is_version_set;
  bool is_type_set;
  bool is_cutoff_set;
  bool is_smooth_cutoff_set;
  bool is_n_max_set;
  bool is_basis_size_set;
  bool is_l_max_set;
  bool is_neuron_set;
  bool is_lambda_e_set;
  bool is_lambda_f_set;
  bool is_lambda_v_set;
  bool is_lambda_shear_set;
  bool is_force_delta_set;
  bool is_zbl_set;
  bool is_use_typewise_cutoff_zbl_set;

  int dim;
  int dim_radial;
  int dim_angular;
  std::string model_name;
  std::vector<double> energy_reference;
  int ann_count;
  int global_parameters;
  int number_of_variables_ann;
  int number_of_variables_ann_1;
  int number_of_variables_descriptor;

  std::vector<float> q_scaler_cpu;
  std::vector<std::string> elements;
  std::vector<int> atomic_numbers;
  std::vector<float> zbl_para;
  std::vector<float> rc_radial;
  std::vector<float> rc_angular;
  float rc_radial_max = 0.0f;
  float rc_angular_max = 0.0f;
  bool has_multiple_cutoffs = false;

  GPU_Vector<float> q_scaler_gpu[16];
  GPU_Vector<float> q_scaler_max[16];
  GPU_Vector<float> q_scaler_min[16];

protected:
  void report_inputs(const ParameterInput& input, const char* model_description = nullptr);
  virtual void report_model_inputs() const {}
  virtual void read_zbl_in();

private:
  void validate_zbl_cutoffs() const;
  void initialize_q_scaler();
  void parse_nep_compile(const char** param, int num_param);
  void parse_version(const char** param, int num_param);
  void parse_type(const char** param, int num_param);
  void parse_zbl(const char** param, int num_param);
  void parse_force_delta(const char** param, int num_param);
  void parse_cutoff(const char** param, int num_param);
  void parse_smooth_cutoff(const char** param, int num_param);
  void parse_n_max(const char** param, int num_param);
  void parse_basis_size(const char** param, int num_param);
  void parse_l_max(const char** param, int num_param);
  void parse_neuron(const char** param, int num_param);
  void parse_lambda_e(const char** param, int num_param);
  void parse_lambda_f(const char** param, int num_param);
  void parse_lambda_v(const char** param, int num_param);
  void parse_lambda_shear(const char** param, int num_param);
  void parse_use_typewise_cutoff_zbl(const char** param, int num_param);
  void parse_output_descriptor(const char** param, int num_param);
  void parse_fine_tune(const char** param, int num_param);
  void parse_import_q_scaler(const char** param, int num_param);
};

class NEP_Energy_Parameters : public NEP_Parameters
{
public:
  float lambda_d = 0.0f;
  bool is_lambda_d_set = false;
  bool has_ediff_combinations = false;
  bool parse_keyword(const char** param, int num_param) override;

protected:
  void report_model_inputs() const override;

private:
  void parse_lambda_d(const char** param, int num_param);
};
