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
#include "nep_hessian_diagnostics.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Box;
class Atom;
class NEP_Hessian_Model;

bool compute_nep_analytic_hessian(
  const NEP_Hessian_Model& model,
  const Box& box,
  const Atom& atom,
  std::vector<double>& hessian_soa, // 3N x 3N, row-major SoA
  std::vector<double>& force_soa,   // 3N, component * N + atom
  double& pe_out,
  nep_hessian::Diagnostics& diagnostics,
  std::string& error,
  sparse_hessian::BlockPattern* sparse_pattern = nullptr);
