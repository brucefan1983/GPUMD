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
#include "force/ewald.cuh"
#include "force/potential.cuh"

#include <memory>

class Atom;
class Distributed_PPPM;
class MultiGPU;
class PPPM;
struct MolecularInput;

class Molecular : public Potential
{
public:
  Molecular(const char* forcefield, const char* topology, Atom& atom, bool distributed = false);
  ~Molecular() override;
  bool use_neighbor_list(const Box& box) const;
  void compute_partitions(MultiGPU& devices, Box& box, bool rebuilt, bool use_neighbors);
  void compute(
    const int N,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;

private:
  Ewald ewald_;
  std::unique_ptr<PPPM> pppm_;
  float alpha_ = 0.0f;
  struct Workspace;
  std::unique_ptr<Workspace[]> work_;
  std::unique_ptr<Distributed_PPPM> distributed_pppm_;
  std::unique_ptr<MolecularInput> input_;
  std::vector<int> index_;
  int num_atoms_;
};
