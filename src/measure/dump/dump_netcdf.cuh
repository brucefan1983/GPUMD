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

#ifdef USE_NETCDF

#pragma once
#include "measure/action.cuh"
#include "measure/parse_utilities.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
class Atom;
class Box;
class Group;
class Sample_Field;

class DUMP_NETCDF : public Action
{
public:
  DUMP_NETCDF(
    const std::vector<std::string>& tokens,
    const std::vector<Group>& groups,
    Atom& atom,
    bool is_nep_charge);
  void parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups);
  void pre_run(
    const int number_of_steps,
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

private:
  bool is_nep_charge_ = false;
  int grouping_method_ = -1;
  int group_id_ = 0;
  int interval_ = 1;
  int precision_ = 1;                   // 1 = single precision, 2 = double
  bool use_unwrapped_position_ = false; // coordinates written in the coordinates variable
  int compression_level_ = -1;          // -1 = classic NetCDF, 0-9 = NetCDF4 deflate
  int number_of_atoms_to_dump_ = 0;
  int number_of_atoms_ = 0;
  int number_of_grouping_methods_ = 0;
  DumpQuantities quantities_;
  std::string filename_;
  // the requested quantities in a canonical order, stored in the file as gpumd_quantities and
  // compared against when appending
  std::string quantity_list_;

  // maps an atom of the output to its index in the full system. Used for the quantities that are
  // host-resident anyway, namely the types, the masses and the group labels, and uploaded to the
  // device to drive the gather for everything else.
  std::vector<int> dump_indices_;

  std::vector<int> cpu_type_to_dump_;
  std::vector<int> cpu_group_labels_;

  // Staging for one quantity of one frame, holding only the atoms that are written. When a group
  // is selected its values are gathered into the device buffer first, so that the copy across the
  // bus is the size of the group rather than of the system. One buffer per element type is enough,
  // since the quantities are staged and written one at a time.
  GPU_Vector<int> gpu_dump_indices_;
  GPU_Vector<double> gather_double_;
  GPU_Vector<float> gather_float_;
  std::vector<double> host_double_;
  std::vector<float> host_float_;

  // scratch for one variable of one frame, in the element type the file uses; only the one
  // matching precision_ is allocated
  std::vector<float> pack_float_;
  std::vector<double> pack_double_;

  int ncid_ = -1; // NetCDF ID
  static std::vector<std::string> active_files_;

  // dimensions
  int frame_dim_;
  int spatial_dim_;
  int atom_dim_;
  int cell_spatial_dim_;
  int cell_angular_dim_;
  int label_dim_;
  int grouping_method_dim_;

  // label variables
  int spatial_var_;
  int cell_spatial_var_;
  int cell_angular_var_;

  // data variables
  int time_var_;
  int cell_lengths_var_;
  int cell_angles_var_;
  int coordinates_var_;
  int type_var_;
  int velocities_var_;
  int forces_var_;
  int unwrapped_coordinates_var_;
  int potential_var_;
  int charge_var_;
  int bec_var_;
  int virial_var_;
  int mass_var_;
  int group_labels_var_;

  size_t lenp_; // frame number

  void create_file(const std::vector<Group>& groups);
  void define_per_frame_variable(
    const char* name, const int rank, const int values_per_atom, const char* units, int& var);
  void load_file_definition();
  void validate_file_definition();
  void append_mismatch(const char* what);
  void put_packed(const int var, const size_t* start, const size_t* count);
  const std::vector<double>& stage(Atom& atom, Sample_Field& field, int components);
  const std::vector<float>& stage_charge(Atom& atom, Force& force, bool bec);
  template <typename T>
  const std::vector<T>& stage(const std::vector<T>& values, int components, std::vector<T>& host);
  template <typename T>
  void
  stage(GPU_Vector<T>& source, const int components, GPU_Vector<T>& scratch, std::vector<T>& host);
  void write(const double global_time, const Box& box, Atom& atom, Force& force);
};

#endif
