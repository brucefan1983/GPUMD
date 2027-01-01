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

#ifdef USE_DEEPMD
#pragma once
#include "DeepPot.h"
#include "force/neighbor.cuh"
#include "force/potential.cuh"
#include "utilities/gpu_scan.cuh"
#include <cstddef>
#include <cstdint>
#include <stdio.h>
#include <vector>

namespace deepmd_compat = deepmd;

class DP : public Potential
{
public:
  DP(const char*, int);
  virtual ~DP(void);
  void compute(const Force_Input& input) override;
  void initialize_dp(const char* filename_dp);

protected:
  double ener_unit_cvt_factor_;
  double dist_unit_cvt_factor_;
  double force_unit_cvt_factor_;
  double virial_unit_cvt_factor_;

  Neighbor dp_neighbor_;
  GPU_Vector<int> dp_NN_local_;
  GPU_Vector<int> dp_NL_local_;
  GPU_Vector<double> dp_position_gpu_;
  std::vector<int> type_cpu_;
  GPU_Vector<double> e_f_v_gpu_;

  deepmd_compat::DeepPot deep_pot_;

  GPU_Vector<int> source_count_;
  GPU_Vector<int> source_cursor_;
  GPU_Vector<std::int64_t> source_order_;
  GPU_Vector<double> canonical_coord_;

  std::vector<double> dp_position_cpu_;
  GPU_Vector<double> dp_position_gpu_trans_;
  std::vector<double> fallback_box_;

  GPU_Vector<int> dp_edge_index_;
  GPU_Vector<double> dp_edge_vec_;
  GPU_Vector<int> dp_edge_offset_;
  GPU_Vector<double> dp_atom_energy_gpu_;
  GPU_Vector<double> dp_force_rowmajor_;
  GPU_Vector<double> dp_atom_virial_gpu_;
  void compute_gpu_edges(const Force_Input& input);

  std::vector<double> dp_ene_all_;
  std::vector<double> dp_ene_atom_;
  std::vector<double> dp_force_;
  std::vector<double> dp_vir_all_;
  std::vector<double> dp_vir_atom_;

  void set_dp_coeff();

private:
  GPU_Exclusive_Scan edge_scan_;
};
#endif
