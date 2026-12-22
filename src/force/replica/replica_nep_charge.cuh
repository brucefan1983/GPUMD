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
Charge NEP (qNEP) for replica dynamics.

------------------------------------------------------------------------------*/

#pragma once
#include "force/nep_charge/nep_charge.cuh"
#include "replica_neighbor.cuh"
#include <map>
#include <memory>

class NEP_Charge_Replica
{
public:
  NEP_Charge_Replica(const char* filename, int n, const RunInput& input, bool verbose);
  void prepare_stream(gpuStream_t stream);
  void compute(const Force_Domain& domain) const;

private:
  struct Workspace {
    Replica_Neighbor neighbor;
    NEP_Charge_Model::Workspace work;
  };

  NEP_Charge_Model model_;
  int num_atoms_;
  bool verbose_;
  std::map<gpuStream_t, std::unique_ptr<Workspace>> workspaces_;
};
