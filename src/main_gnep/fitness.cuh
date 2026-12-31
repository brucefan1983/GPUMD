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
#include "adam.cuh"
#include "dataset.cuh"
#include "potential.cuh"
#include "restart.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <stdio.h>
#include <vector>

class Parameters;

struct GNEPTrainingBatch {
  std::vector<Dataset> shards;
  std::vector<Structure> output_structures;
  std::unique_ptr<Dataset> merged;
  int output_device = 0;
  Dataset& prediction() { return merged ? *merged : shards.front(); }
  struct Configuration {
    int device;
    int local;
  };
  std::vector<Configuration> configuration_order;
  int num_configurations = 0;
  int num_atoms = 0;
  int virial_components = 0;
};

class Fitness
{
public:
  Fitness(Parameters& para, Adam* adam);
  ~Fitness();
  void compute(Parameters& para);
  void report_error(
    Parameters& para,
    float time_used,
    const int epoch,
    const float loss_total,
    const float rmse_energy_train,
    const float rmse_force_train,
    const float rmse_virial_train,
    const float lr,
    float* step_parameters);
  void predict(Parameters& para, float* step_parameters);

protected:
  bool has_test_set = false;
  int N; // max atom number
  int num_batches = 0;
  int number_of_variables = 10; // number of variables
  int maximum_epochs = 50;      // maximum number of epochs
  int maximum_steps = 10000;    // maximum number of steps
  float lr;                     // learning rate
  float start_lr;               // start learning rate
  float stop_lr;                // stop learning rate
  int max_NN_radial;            // radial neighbor list size
  int max_NN_angular;           // angular neighbor list size
  Adam* optimizer;
  FILE* fid_loss_out = NULL;
  std::unique_ptr<Potential> potential;
  std::vector<GNEPTrainingBatch> train_set;
  std::vector<Dataset> test_set;
  std::vector<int> batch_indices;

private:
  GNEPRestart restart_;
  int output_threads_ = 1;
  std::vector<char> force_buffer_ = std::vector<char>(256 * 1024);
  void evaluate_shard(
    Parameters& para, float* parameters, GNEPTrainingBatch& batch, bool train, int device_id);
  void output(
    bool is_stress,
    int num_components,
    FILE* fid,
    float* prediction,
    float* reference,
    Dataset& dataset);
  // Update learning rate with Cosine Annealing
  void update_learning_rate_cos(float& lr, int step, int num_batches, bool shoulder);
  void update_learning_rate_cos_restart(
    float& lr,
    int step,
    int num_batches,
    Parameters& para); // Update learning rate with Cosine Annealing Warmup Restarts
  const char* write_predictions(bool training);
  bool write_forces(FILE* file, bool training);
  void update_dipole(FILE* fid_dipole, Dataset& dataset);
  void update_polarizability(FILE* fid_polarizability, Dataset& dataset);
  void write_snapshot(Parameters& para, int epoch, float* parameters);
  void write_gnep_txt(FILE* fid_gnep, Parameters& para, float* step_parameters);
};
