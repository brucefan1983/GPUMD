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
#include "main_nep/common/energy_difference.cuh"
#include "main_nep/common/nep_batch_data.cuh"
#include "main_nep/common/nep_common.cuh"
#include "main_nep/common/nep_compile.cuh"
#include "main_nep/common/nep_energy_reader.cuh"
#include "main_nep/common/nep_evaluate.cuh"
#include "main_nep/common/nep_parameters.cuh"
#include "main_nep/common/nep_training.cuh"
#include "main_nep/dataset.cuh"
#include "main_nep/potential.cuh"
#include "utilities/nep_spin/spin_storage.cuh"
#include <memory>
#include <set>

#include "spin_data.cuh"
class NEP_Spin_Model : public Potential
{
public:
  explicit NEP_Spin_Model(const ParameterInput&);
  int prepare_data() override;
  void prepare_training() override;
  void evaluate(int, const float*) override;
  void accumulate_fitness(float*) override;
  void print_training_header() override;
  void report_error(const TrainingReport&) override;
  void predict(float*) override;
  Parameters& get_parameters() override { return *model_parameters_; }
  void initialize_parameters(std::mt19937&, std::vector<float>&, std::vector<float>&) override;
  void parameter_groups(std::vector<int>&) override;
  void read_model(float*) override;
  void write_restart(const char*, const std::vector<float>&, const std::vector<float>&) override;

private:
  class ResponseLoss
  {
  public:
    void append(int device_id, Dataset& dataset, Spin_Data& spin_data);
    float value() const;

  private:
    struct Point {
      std::string group;
      double coordinate;
      double prediction;
      double target;
    };
    std::vector<Point> points_;
  };

  class Spin_Reader : public NEP_Energy_Reader
  {
  public:
    Spin_Reader(Spin_Parameters& p, EnergyDifference& e, NEP_Batch_Data<Spin_Data>& d)
      : NEP_Energy_Reader(p, e), parameters_(p), data_(d)
    {
    }
    void read_response(std::vector<Structure>&, std::vector<Spin_Data::FrameInput>&);

  private:
    void prepare_train(std::vector<Structure>&, int, int&, std::vector<int>&) override;
    void prepare_test(const std::vector<Structure>&, bool) override;
    void prepare_dataset(Dataset&) override;
    const char* energy_difference_conflict(const Structure&, const Structure&) const override;
    void begin_reading() override { labels_.clear(); }
    void read_structure(const XYZ_Record&, Structure&) override;
    struct Frame {
      const Structure& geometry;
      Spin_Data::FrameInput& label;
      static bool by_coordinate(const Frame* left, const Frame* right)
      {
        return left->label.spin_response_coordinate < right->label.spin_response_coordinate;
      }
    };
    void derive_spin_response_tangents(std::vector<Frame>&);
    Spin_Parameters& parameters_;
    NEP_Batch_Data<Spin_Data>& data_;
    std::vector<Spin_Data::FrameInput> labels_;
    std::set<std::string> train_groups_, test_groups_, test_frames_;
  };

  void write_spin_model(FILE*, const float*, int max_radial, int max_angular);
  void finalize_q_scaler();
  void initialize_search(std::mt19937&, std::vector<float>&, std::vector<float>&) const;
  std::unique_ptr<Spin_Parameters> model_parameters_;
  std::unique_ptr<NEP_Training> training_;
  NEP_Batch_Data<Spin_Data> magnetic_data_;
  std::vector<Dataset> response_set_;
  std::vector<std::unique_ptr<Spin_Data>> response_data_;
  std::vector<float> fitness_mforce_, fitness_tau_, fitness_response_;
  std::vector<float> fitness_energy_, fitness_force_, fitness_virial_, fitness_ediff_;
  EnergyDifference energy_difference_;
  NEP_Neighbor neighbor_[16];
  NEP_Descriptor_Parameters paramb_;
  NEP_ANN annmb_[16];
  NEP_Data nep_data_[16];
  NEP_ZBL zbl_;
  std::unique_ptr<NEP_Compiled_Evaluation> compiled_kernel_;
  std::unique_ptr<NEP_Compile> compiled_spin_;
  using SpinCacheFunction =
    void (*)(int, int, const float*, const int*, const int*, const int*, const double*, float*);
  NEP_Compiled_Function<SpinCacheFunction> spin_cache_jit_;
  using SpinDescriptorFunction = void (*)(
    int atom_count,
    int struct_dim,
    const float* spin_cutoff_pair,
    const int* type,
    const int* spin_type_active,
    const double* position,
    const double* spin,
    const int* NN_spin,
    const int* NL_spin,
    const double* r12_spin,
    int r12_plane_size,
    const float* descriptor_coefficients,
    const float* projection,
    float* moments,
    float* descriptors,
    double* wide_spin_descriptors,
    const double* wide_radial,
    nep_spin::ProjectionView forward);
  NEP_Compiled_Function<SpinDescriptorFunction> spin_descriptor_jit_;
  using SpinForceFunction = void (*)(
    int atom_count,
    int struct_dim,
    const float* spin_cutoff_pair,
    const int* type,
    const int* spin_type_active,
    const double* position,
    const double* spin,
    const int* NN_spin,
    const int* NL_spin,
    const double* r12_spin,
    int r12_plane_size,
    const float* Fp,
    const float* descriptor_coefficients,
    const float* projection,
    const float* moments,
    double* force,
    double* mforce,
    double* virial,
    const double* wide_radial,
    nep_spin::ProjectionView transpose);
  NEP_Compiled_Function<SpinForceFunction> spin_force_jit_;
  void initialize_spin_compiled(const Spin_Parameters&);
  void initialize(Spin_Parameters&, int, int);
  void initialize_model(const Spin_Parameters&);
  void initialize_device(const Spin_Parameters&, int, int);
  void initialize_compiled_kernel(const Spin_Parameters&);
  void initialize_spin(Spin_Parameters&, int, int);
  template <int Capacity, bool Wide>
  void launch_spin_ann(Spin_Parameters&, Dataset&, int);
  template <bool Force>
  struct Spin_Launch;
  void find_force(Spin_Parameters&, const float*, std::vector<Dataset>&, bool, int);
  Spin_Data& magnetic(Dataset& dataset);
  void find_additional_descriptors(Spin_Parameters&, Dataset&, int);
  void initialize_additional_outputs(Dataset&, int);
  void find_additional_force(Spin_Parameters&, Dataset&, int);
  float response_loss(int);
  NEP_Energy_Error get_energy_error(Dataset&, bool is_train, int batch);
  void write_predictions(const char*, const std::vector<std::pair<Dataset*, int>>&);
  void write_magnetic_predictions(const char*, const std::vector<std::pair<Dataset*, int>>&);
  struct Spin_Workspace {
    nep_spin::Storage spin_layout;
    GPU_Vector<int> spin_type_active;
    GPU_Vector<Spin_Walls> spin_walls;
    GPU_Vector<float> spin_cutoff_pair;
    GPU_Vector<float> spin_moments;
    GPU_Vector<double> wide_spin_descriptors, wide_radial;
    GPU_Vector<float> radial_coefficients;
    GPU_Vector<double> force;
    GPU_Vector<double> mforce;
    GPU_Vector<double> virial;
  };
  int spin_projection_offset_ = 0;
  int struct_dim_ = 0;
  int num_types_ = 0;
  Spin_Workspace spin_data_[16];
};
