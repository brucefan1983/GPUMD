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

#include "distributed_pppm.cuh"
#include "force/molecular/input.cuh"
#include "force/molecular/molecular.cuh"
#include "force/single_potential.cuh"
#include "model/local_atoms.cuh"
#include <algorithm>
#include <utility>

class Molecular_Partitions : public Potential
{
public:
  Molecular_Partitions(MolecularInput input, Atom& atom) : input_(std::move(input))
  {
    rc = input_.cutoff_;
    alpha_ = Molecular::prepare_charges(input_, atom);
    if (!input_.charges_.empty())
      pppm_ = std::make_unique<Distributed_PPPM>();
    index_.resize(atom.number_of_atoms, -1);
    mapped_.resize(
      std::max({input_.angles_.size(), input_.dihedrals_.size(), input_.impropers_.size()}), -1);
  }
  void compute_partitions(const Force_Batch& batch) override;

private:
  struct Partition {
    Molecular::Workspace work;
    int owned = 0;
    std::vector<int> ids;
  };
  MolecularInput input_;
  float alpha_;
  std::unique_ptr<Distributed_PPPM> pppm_;
  std::unique_ptr<Partition[]> partitions_;
  std::vector<int> index_, mapped_, ghosts_;
  void update(MultiGPU& devices, int p);
};

std::unique_ptr<Potential> create_molecular_partitions(MolecularInput input, Atom& atom)
{
  return std::make_unique<Molecular_Partitions>(std::move(input), atom);
}

static int local_atom(const std::vector<int>& index, int id)
{
  if (index[id] < 0)
    PRINT_INPUT_ERROR("A molecular topology atom is outside the partition ghost region.");
  return index[id];
}

static void remap_term(const std::vector<int>& index, MolecularAngle& angle)
{
  angle.first_ = local_atom(index, angle.first_);
  angle.center_ = local_atom(index, angle.center_);
  angle.last_ = local_atom(index, angle.last_);
}

static void remap_term(const std::vector<int>& index, MolecularDihedral& term)
{
  for (int& id : term.atoms_)
    id = local_atom(index, id);
}

template <int roles, typename T>
static void local_terms(
  int owned,
  const std::vector<int>& ids,
  const std::vector<int>& index,
  std::vector<int>& mapped,
  const std::vector<T>& terms,
  const std::vector<int>& offsets,
  const std::vector<int>& indices,
  std::vector<T>& local,
  std::vector<int>& local_offsets,
  std::vector<int>& local_indices)
{
  if (terms.empty())
    return;
  local_offsets.push_back(0);
  for (int i = 0; i < owned; ++i) {
    int id = ids[i];
    for (int j = offsets[id]; j < offsets[id + 1]; ++j) {
      const int t = indices[j] / roles;
      if (mapped[t] < 0) {
        mapped[t] = static_cast<int>(local.size());
        local.push_back(terms[t]);
        remap_term(index, local.back());
      }
      local_indices.push_back(roles * mapped[t] + indices[j] % roles);
    }
    local_offsets.push_back(static_cast<int>(local_indices.size()));
  }
  for (int i = 0; i < owned; ++i)
    for (int j = offsets[ids[i]]; j < offsets[ids[i] + 1]; ++j)
      mapped[indices[j] / roles] = -1;
}

void Molecular_Partitions::update(MultiGPU& devices, int p)
{
  auto& local_partition = partitions_[p];
  auto& ids = local_partition.ids;
  const auto& input = input_;
  auto& index = index_;
  auto& mapped = mapped_;
  auto& part = devices.partition(p);
  const int n = part.atom.number_of_atoms;
  const size_t count = part.num_local;
  if (part.cpu_global_id.size() != size_t(n) || count < size_t(n) || part.local_id.size() != count)
    PRINT_INPUT_ERROR("Invalid partition topology indices.");
  ghosts_.resize(count - n);
  if (!ghosts_.empty())
    part.local_id.copy_to_host(ghosts_.data(), ghosts_.size(), n);
  if (
    local_partition.owned == n && ids.size() == count &&
    std::equal(part.cpu_global_id.begin(), part.cpu_global_id.end(), ids.begin()) &&
    std::equal(ghosts_.begin(), ghosts_.end(), ids.begin() + n))
    return;
  if (ids.empty())
    local_partition.work.upload_parameters(input, alpha_);
  local_partition.owned = n;
  ids = part.cpu_global_id;
  ids.insert(ids.end(), ghosts_.begin(), ghosts_.end());

  const int owned = local_partition.owned;
  MolecularInput local;
  local.types_.reserve(count);
  if (!input.charges_.empty())
    local.charges_.reserve(count);
  for (size_t i = 0; i < ids.size(); ++i) {
    int id = ids[i];
    index[id] = static_cast<int>(i);
    local.types_.push_back(input.types_[id]);
    if (!input.charges_.empty())
      local.charges_.push_back(input.charges_[id]);
  }
  if (!input.partners_.empty()) {
    local.offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids[i];
      for (int j = input.offsets_[id]; j < input.offsets_[id + 1]; ++j) {
        int partner = input.partners_[j];
        if (
          index[partner] < 0 && input.lj_weights_[j] == 0.0f &&
          (input.charges_.empty() || input.charges_[id] == 0.0f || input.charges_[partner] == 0.0f))
          continue;
        local.partners_.push_back(local_atom(index, partner));
        local.lj_weights_.push_back(input.lj_weights_[j]);
        local.coulomb_weights_.push_back(input.coulomb_weights_[j]);
      }
      local.offsets_.push_back(static_cast<int>(local.partners_.size()));
    }
  }
  if (!input.bond_partners_.empty()) {
    local.bond_offsets_.push_back(0);
    for (int i = 0; i < owned; ++i) {
      int id = ids[i];
      for (int j = input.bond_offsets_[id]; j < input.bond_offsets_[id + 1]; ++j) {
        local.bond_partners_.push_back(local_atom(index, input.bond_partners_[j]));
        local.bond_types_.push_back(input.bond_types_[j]);
      }
      local.bond_offsets_.push_back(static_cast<int>(local.bond_partners_.size()));
    }
  }
  local_terms<1>(
    owned,
    ids,
    index,
    mapped,
    input.angles_,
    input.angle_offsets_,
    input.angle_indices_,
    local.angles_,
    local.angle_offsets_,
    local.angle_indices_);
  local_terms<4>(
    owned,
    ids,
    index,
    mapped,
    input.dihedrals_,
    input.dihedral_offsets_,
    input.dihedral_indices_,
    local.dihedrals_,
    local.dihedral_offsets_,
    local.dihedral_indices_);
  local_terms<4>(
    owned,
    ids,
    index,
    mapped,
    input.impropers_,
    input.improper_offsets_,
    input.improper_indices_,
    local.impropers_,
    local.improper_offsets_,
    local.improper_indices_);
  for (int id : ids)
    index[id] = -1;
  local_partition.work.upload_topology(local, owned);
  CHECK(gpuStreamSynchronize(nullptr));
}

void Molecular_Partitions::compute_partitions(const Force_Batch& batch)
{
  auto& devices = batch.devices;
  auto& box = batch.box;
  if (size_t(devices.number_of_atoms()) != index_.size())
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  if (!partitions_)
    partitions_ = std::make_unique<Partition[]>(devices.number_of_partitions());
  if (batch.rebuilt)
    devices.synchronize();
  Reciprocal_Atoms atoms[MultiGPU::max_partitions] = {};
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& part = devices.partition(p);
    auto& atom = part.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    auto& work = partitions_[p].work;
    if (batch.rebuilt)
      update(devices, p);
    const auto domain = batch.domain(p);
    work.compute_pairs(domain, part.local_id.data(), batch.candidates(p));
    work.compute_bonded(domain);
    if (!pppm_)
      continue;
    atoms[p] = {
      n,
      atom.charge.data(),
      nullptr,
      work.charge_derivative_.data(),
      nullptr,
      atom.potential_per_atom.data(),
      atom.force_per_atom.data(),
      atom.virial_per_atom.data()};
  }
  if (pppm_) {
    devices.synchronize();
    pppm_->compute(devices, box, atoms, alpha_, true, input_.pppm_spacing_, true, false);
  }
}
