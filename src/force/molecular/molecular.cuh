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
#include "force/long_range/ewald.cuh"
#include "force/potential.cuh"
#include "utilities/gpu_scan.cuh"

#include <memory>

class Atom;
class Distributed_PPPM;
class MultiGPU;
class PPPM;
struct MolecularInput;
struct MolecularAngle;
struct MolecularDihedral;
struct MolecularDihedralType;
struct MolecularImproperType;

class Molecular : public Potential
{
public:
  Molecular(const char* forcefield, const char* topology, Atom& atom, bool distributed = false);
  ~Molecular() override;
  bool use_neighbor_list(const Box& box) const;
  void compute_partitions(MultiGPU& devices, Box& box, bool rebuilt, bool use_neighbors);
  void compute(const Force_Input& input) override;

private:
  Ewald ewald_;
  std::unique_ptr<PPPM> pppm_;
  float alpha_ = 0.0f;
  struct Workspace {
    void upload_parameters(const MolecularInput& input);
    void upload_topology(const MolecularInput& input, int owned);
    void update(const MolecularInput& input, std::vector<int>& index);
    void compute_pairs(
      const Force_Domain& domain,
      const Molecular& model,
      const int* ids = nullptr,
      const Candidate_List& candidates = {});
    void compute_bonded(const Force_Domain& domain);
    GPU_Vector<float> charges_, coulomb_weights_, charge_derivative_;
    GPU_Exclusive_Scan cell_scan_;
    GPU_Vector<int> cell_count_, cell_sum_, cell_contents_;
    int num_types_;
    GPU_Vector<int> types_;
    GPU_Vector<float> c6_, c12_;
    GPU_Vector<int> offsets_, partners_;
    GPU_Vector<float> lj_weights_;
    GPU_Vector<int> bond_offsets_, bond_partners_, bond_types_;
    GPU_Vector<float> bond_k_, bond_r0_;
    GPU_Vector<MolecularDihedral> dihedrals_;
    GPU_Vector<MolecularDihedralType> dihedral_types_;
    GPU_Vector<int> dihedral_offsets_, dihedral_indices_;
    GPU_Vector<MolecularDihedral> impropers_;
    GPU_Vector<MolecularImproperType> improper_types_;
    GPU_Vector<int> improper_offsets_, improper_indices_;
    GPU_Vector<MolecularAngle> angles_;
    GPU_Vector<int> angle_offsets_, angle_indices_;
    GPU_Vector<float> angle_k_, angle_theta0_, angle_pi_minus_theta0_;
    int owned_ = 0;
    std::vector<int> ids_;
  };
  std::unique_ptr<Workspace[]> work_;
  std::unique_ptr<Distributed_PPPM> distributed_pppm_;
  std::unique_ptr<MolecularInput> input_;
  std::vector<int> index_;
  int num_atoms_;
};
