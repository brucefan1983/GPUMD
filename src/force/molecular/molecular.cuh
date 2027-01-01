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
class PPPM;
struct MolecularInput;
struct MolecularAngle;
struct MolecularDihedral;
struct MolecularDihedralType;
struct MolecularImproperType;

class Molecular : public Potential
{
public:
  Molecular(MolecularInput input, Atom& atom);
  ~Molecular() override;
  void compute(const Force_Input& input) override;

  static float prepare_charges(MolecularInput& input, Atom& atom);
  struct Workspace {
    void upload_parameters(const MolecularInput& input, float alpha);
    void upload_topology(const MolecularInput& input, int owned);
    void
    compute_pairs(const Force_Domain& domain, const int* ids, const Candidate_List& candidates);
    void compute_bonded(const Force_Domain& domain);
    GPU_Vector<float> charges_, charge_derivative_;
    GPU_Vector<int> types_, cell_contents_;

  private:
    GPU_Vector<float> coulomb_weights_;
    GPU_Exclusive_Scan cell_scan_;
    GPU_Vector<int> cell_count_, cell_sum_;
    double cutoff_;
    float alpha_;
    int num_types_;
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
  };

private:
  Ewald ewald_;
  std::unique_ptr<PPPM> pppm_;
  Workspace workspace_;
};
