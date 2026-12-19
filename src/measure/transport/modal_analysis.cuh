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
#include "measure/action.cuh"
#include "transport_buffer.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#ifdef USE_HIP
#include <hipblas/hipblas.h>
#else
#include <cublas_v2.h>
#endif
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define NO_METHOD -1
#define GKMA_METHOD 0
#define HNEMA_METHOD 1

class MODAL_ANALYSIS : public Action
{
public:
  // Bookkeeping variables
  int compute = 0;
  int method = NO_METHOD; // Method to compute
  int output_interval;    // number of times steps to output average heat current
  int sample_interval;    // steps per heat current computation
  int first_mode;         // first mode to consider
  int last_mode;          // last mode to consider
  int bin_size;           // number of modes per bin
  double f_bin_size;      // freq. range per bin (THz)
  int f_flag;             // 0 -> modes, 1 -> freq.
  int num_modes;          // total number of modes to consider
  int atom_begin;         // Beginning atom group/type
  int atom_end;           // End atom group/type

  GPU_Vector<float> jm;
  GPU_Vector<int> bin_indices_;

  GPU_Vector<float> bin_out; // modal binning structure
  GPU_Vector<int> bin_count; // Number of modes per bin when f_flag=1
  GPU_Vector<int> bin_sum;   // Running sum from bin_count

  char eig_file_position[200];
  char output_file_position[200];

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void end_of_step(
    const int number_of_steps,
    const int step,
    const double global_time,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void post_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    Atom& atom,
    Box& box) override;

  MODAL_ANALYSIS(
    const std::vector<std::string>& tokens, const int number_of_types, int method_input);
  void parse_compute_gkma(const std::vector<std::string>& tokens, const int number_of_types);
  void parse_compute_hnema(const std::vector<std::string>& tokens, const int number_of_types);

private:
  int samples_per_output_; // samples to be averaged for output
  int num_bins_;           // number of bins to output
  int num_participating_;  // Number of particles participating
  int num_heat_stored_;    // Number of stored heat current elements

  double fe_x_ = 0.0;
  double fe_y_ = 0.0;
  double fe_z_ = 0.0;
  double fe_;
  TransportBuffer force_sum_;
  GPU_Vector<int> participating_atoms_;
  std::vector<int> cpu_participating_atoms_;
  std::vector<float> cpu_bin_out_;

  struct Projection {
    int device;
    int begin;
    int count;
    gpublasHandle_t handle;
    GPU_Vector<float> eigx, eigy, eigz;
    GPU_Vector<float> xdot;
    GPU_Vector<float> sqrtmass, rsqrtmass;
    GPU_Vector<float> jmx, jmy, jmz;
    GPU_Vector<float> smx_, smy_, smz_;
    GPU_Vector<float> mvx_, mvy_, mvz_;
    GPU_Vector<double> velocity, virial;

    void project(
      int num_modes,
      const int* participating_atoms,
      const GPU_Vector<double>& velocity_per_atom,
      const GPU_Vector<double>& virial_per_atom);
  };

  std::vector<Projection> projections_;
  void merge_projection(GPU_Vector<float> Projection::* field);
  void compute_heat(Atom& atom);

  void set_participating_atoms(const Atom& atom);
  void copy_atom_data(
    const Projection& block,
    int components,
    const std::vector<double>& source,
    GPU_Vector<double>& target) const;
  void read_eigenvectors(std::ifstream& eigfile);
};
