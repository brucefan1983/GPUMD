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
Force evaluation of the replicas on one GPU.

------------------------------------------------------------------------------*/

#pragma once
#include "force/single_potential.cuh"
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <string>

constexpr int REPLICA_SMALL_BOX_NEIGHBORS = 2000;

struct Force_Domain;

void prepare_replica_force(const Force_Domain& domain, double* position);

class NEP_Replica;
class NEP_Charge_Replica;
class RunInput;

Potential_Model read_replica_potential(
  std::vector<std::string>& tokens,
  const RunInput& run_input,
  const Atom& atom,
  const std::vector<Group>& group,
  unsigned long long& hash);

struct Replica_Model {
  Replica_Model();
  ~Replica_Model();
  void initialize(
    const Potential_Model& model,
    const std::string& filename,
    int n,
    const RunInput& input,
    bool verbose);

  std::unique_ptr<NEP_Replica> energy_nep;
  std::unique_ptr<NEP_Charge_Replica> charge_nep;
};

class Replica_Force
{
public:
  explicit Replica_Force(const std::vector<Group>& group) : group_(group) {}
  void initialize(
    Replica_Model& shared,
    const Potential_Model& model,
    const std::vector<std::string>& tokens,
    const Box& box,
    Atom& atom,
    const RunInput& input,
    gpuStream_t stream);
  void compute(Box& box, Atom& atom, gpuStream_t stream);
  void reset_state();

private:
  const std::vector<Group>& group_;
  Replica_Model* shared_ = nullptr;
  std::unique_ptr<Potential> potential_;
  bool wrap_ = true;
};
