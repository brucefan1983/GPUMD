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
#include "main_nep/common/nep_parameters.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
class Spin_Parameters : public NEP_Energy_Parameters
{
public:
  explicit Spin_Parameters(const ParameterInput& input);
  int spin_n_max = 2, spin_order = 2, spin_soc = 1;
  int spin_basis_size = 0;
  int spin_l_max = 2;
  float spin_cutoff = 8.0f;
  float lambda_m = 1.0f, lambda_tau = 0.0f, lambda_spin_response = 0.0f;
  float lambda_m_parallel = 0.0f, lambda_m_perp = 0.0f;
  bool split_mforce_loss = false;
  bool is_spin_type_set = false;
  bool spin_restart = false;
  int dim_struct = 0, dim_spin = 0;
  int number_of_variables_spin_projection = 0;
  std::vector<int> spin_type_active;
  std::vector<float> spin_cutoff_by_type;
  const std::vector<Spin_Walls>& spin_walls() const { return spin_walls_; }
  bool needs_spin_wall_bounds() const;
  void
  resolve_spin_wall_bounds(const std::vector<double>& minima, const std::vector<double>& maxima);
  GPU_Vector<float> q_scaler_square_sum[16];
  GPU_Vector<unsigned long long> q_scaler_count[16];

private:
  bool parse_keyword(const char**, int) override;
  void report_model_inputs() const override;
  void read_zbl_in() override;
  std::vector<std::string> spin_type_names_;
  void initialize_spin_checkpoint();
  void configure_spin_walls(const std::vector<Spin_Walls>& checkpoint);
  void validate_spin_wall_order() const;
  std::vector<Spin_Walls> spin_walls_;
  std::vector<std::string> spin_wall_input_;
  std::vector<Spin_Walls> auto_walls_; // threshold stores the margin until resolution
  void validate_spin_parameters();
  void calculate_spin_dimensions();
  bool is_lambda_m_set_ = false;
  bool is_lambda_m_parallel_set_ = false, is_lambda_m_perp_set_ = false;
  bool is_lambda_spin_response_set_ = false;
  bool is_lambda_tau_set_ = false;
  bool is_spin_basis_size_set_ = false;
  bool is_spin_n_max_set_ = false;
  bool is_spin_cutoff_set_ = false;
  bool is_spin_l_max_set_ = false;
  bool is_spin_order_set_ = false;
  bool is_spin_soc_set_ = false;
  void parse_lambda_m(const char** param, int num_param);
  void parse_lambda_m_component(const char** param, int num_param, float&, bool&);
  void parse_lambda_tau(const char** param, int num_param);
  void parse_lambda_spin_response(const char** param, int num_param);
  void parse_spin_n_max(const char** param, int num_param);
  void parse_spin_order(const char** param, int num_param);
  void parse_spin_soc(const char** param, int num_param);
  void parse_spin_basis_size(const char** param, int num_param);
  void parse_spin_l_max(const char** param, int num_param);
  void parse_spin_cutoff(const char** param, int num_param);
  void parse_spin_type(const char** param, int num_param);
};
