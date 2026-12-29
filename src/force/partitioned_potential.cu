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
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force.cuh"
#include "force/molecular/input.cuh"
#include "force/molecular/molecular.cuh"
#include "force/nep/nep.cuh"
#include "force/nep/nep_model.cuh"
#include "force/nep_charge/data.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/nep_spin/nep_spin.cuh"
#include "model/multigpu.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/nep_io/nep_spin_model_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <utility>

namespace
{
class Domain_Partitions final : public Partitioned_Potential
{
public:
  Domain_Partitions(bool stream_verlet, bool device_error)
    : Partitioned_Potential(stream_verlet, device_error)
  {
  }

  double cutoff() const override { return local_.front()->rc; }

  void initialize_atoms(Atom& atom) override { local_.front()->initialize_atoms(atom); }

  void compute_partitions(const Force_Batch& batch) override
  {
    for (auto atoms : make_atom_range(&batch.devices)) {
      if (!atoms.atom.number_of_atoms)
        continue;
      const int p = atoms.index;
      auto& part = batch.devices.partition(p);
      auto& potential = *local_[p];
      part.neighbor_manager.check_cutoff(potential.domain_cutoff());
      potential.compute_domain(batch.domain(p), batch.candidates(p), batch.context(p));
    }
  }

  void append(std::unique_ptr<Potential> potential)
  {
    if (!potential)
      PRINT_INPUT_ERROR("Potential creation failed.");
    const double cutoff = potential->domain_cutoff();
    if (!(cutoff > 0.0 && potential->rc >= cutoff && std::isfinite(potential->rc)))
      PRINT_INPUT_ERROR("Invalid partitioned potential cutoff.");
    if (
      !local_.empty() &&
      (cutoff != local_.front()->domain_cutoff() || potential->rc != local_.front()->rc))
      PRINT_INPUT_ERROR("Potential cutoffs differ between partitions.");
    local_.push_back(std::move(potential));
  }

  void append_nep(const NEP_Model_File& file, int device, bool verbose)
  {
    if (models_.size() <= size_t(device))
      models_.resize(device + 1);
    auto& model = models_[device];
    if (!model)
      model = std::make_unique<NEP_Model>(file, verbose);
    append(std::make_unique<NEP>(*model, 1));
    CHECK(gpuStreamSynchronize(nullptr));
  }

private:
  std::vector<std::unique_ptr<NEP_Model>> models_;
  std::vector<std::unique_ptr<Potential>> local_;
};

static __global__ void sum_charge_field(int n, const float* field, double* result)
{
  __shared__ double sum[256];
  const int tid = threadIdx.x;
  double local = 0.0;
  for (int i = tid; i < n; i += blockDim.x)
    local += field[i];
  sum[tid] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset >>= 1) {
    if (tid < offset)
      sum[tid] += sum[tid + offset];
    __syncthreads();
  }
  if (!tid)
    result[0] = sum[0];
}

static __global__ void subtract_charge_mean(int n, float mean, float* field)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    field[i] -= mean;
}

template <class Model>
class Charge_Partitions final : public Partitioned_Potential
{
public:
  double cutoff() const override { return model_.cutoff(); }

  explicit Charge_Partitions(const Partition_Input& input)
    : Partitioned_Potential(false, true),
      model_(input.tokens[1].c_str(), input.run_input),
      publish_charge_(input.first && model_.has_charge())
  {
    if (model_.has_charge())
      slab_.initialize(input.run_input, model_.slab_cutoff());
    initialize(*input.atom.partitions);
  }

  void compute_partitions(const Force_Batch& batch) override
  {
    const auto& model = model_;
    const bool dispersion = model.has_dispersion();
    auto& devices = batch.devices;
    auto& box = batch.box;
    const bool has_charge = model.has_charge();
    check_charge_boundaries(box, has_charge);
    if (!box.pbc_z)
      prepare_slab(batch);

    Reciprocal_Atoms atoms{};
    const auto atoms_by_partition = make_atom_range(&devices);
    for (auto local_atoms : atoms_by_partition) {
      const int p = local_atoms.index;
      auto& atom = local_atoms.atom;
      const int n = atom.number_of_atoms;
      if (publish_charge_) {
        if (atom.model_charge.size() != size_t(n))
          MultiGPU::resize_field(atom.model_charge, n);
        if (model.options().need_bec && atom.model_bec.size() != size_t(9) * n)
          MultiGPU::resize_field(atom.model_bec, size_t(9) * n);
      }
      if (!n)
        continue;
      auto& work = partitions_[p];
      auto& data = work.data;
      const auto local = batch.domain(p);
      model.find_neighbors(local, batch.candidates(p), data, local.pending_error);
      model.compute_descriptors(local, work.ann, data);
      atoms.charge[p] = data.charge.data();
      atoms.C6[p] = data.C6.data();
      atoms.D_real[p] = data.D_real.data();
      atoms.D_C6[p] = data.D_C6.data();
    }

    if (has_charge)
      remove_mean(devices, atoms.charge, Rows::Centers);

    pppm_.compute(
      devices,
      box,
      atoms,
      model.alpha(),
      model.options().need_peratom_virial,
      model.options().spacing,
      has_charge,
      dispersion);

    if (has_charge) {
      for (auto local_atoms : atoms_by_partition) {
        if (!local_atoms.atom.number_of_atoms)
          continue;
        const int p = local_atoms.index;
        auto& work = partitions_[p];
        const auto local = batch.domain(p);
        model.compute_charge_terms(local, work.data);
        if (publish_charge_) {
          local_atoms.atom.model_charge.copy_from_device_async(
            work.data.charge.data(), local.stream);
          if (model.options().need_bec)
            model.compute_bec(local, work.ann, work.data, local_atoms.atom.model_bec.data());
        }
      }
      if (!box.pbc_z)
        correct_slab(batch, atoms);
      remove_mean(devices, atoms.D_real, Rows::Owned);
      devices.exchange_inner(atoms.D_real);
    }
    if (dispersion)
      devices.exchange_inner(atoms.D_C6);

    for (auto local_atoms : atoms_by_partition) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      auto& work = partitions_[p];
      const auto local = batch.domain(p);
      model.compute_forces(local, work.ann, work.data);
    }
  }

private:
  Model model_;
  const bool publish_charge_;
  enum class Rows { Owned, Centers };
  NEP_Slab slab_;
  Partitioned_PPPM pppm_;
  struct Partition {
    typename Model::ANN ann;
    NEP_Charge_Data data;
    Charge_Weights weights;
  };
  std::vector<Partition> partitions_;
  GPU_Vector<double> sums_[MultiGPU::max_partitions];

  void initialize(MultiGPU& devices)
  {
    const int count = devices.number_of_partitions();
    partitions_.resize(count);
    std::vector<float> parameters;
    std::vector<double> reference;
    const auto& weights = model_.weights();
    const int source = weights.parameters.device_id();
    for (int p = 0; p < count; ++p) {
      const int device = devices.device_id(p);
      gpu_detail::Device_Guard guard(device);
      auto& work = partitions_[p];
      if (device == source) {
        work.ann = model_.make_ann(weights);
      } else {
        if (parameters.empty()) {
          gpu_detail::Device_Guard source_guard(source);
          parameters.resize(weights.parameters.size());
          reference.resize(weights.energy_reference.size());
          weights.parameters.copy_to_host(parameters.data());
          weights.energy_reference.copy_to_host(reference.data());
        }
        work.weights.parameters.assign(parameters);
        work.weights.energy_reference.assign(reference);
        work.ann = model_.make_ann(work.weights);
      }
      if (model_.has_charge())
        sums_[p].resize(3);
      CHECK(gpuStreamSynchronize(nullptr));
    }
  }

  double slab_origin_ = 0.0;

  void prepare_slab(const Force_Batch& batch)
  {
    auto& devices = batch.devices;
    slab_.check_box(batch.box);
    for (auto local_atoms : make_atom_range(&devices)) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_bounds(batch.domain(p), 1, sums_[p].data());
    }
    const auto* local = devices.read_partials(sums_, 2);
    double bounds[] = {DBL_MAX, -DBL_MAX};
    for (int p = 0; p < devices.number_of_partitions(); ++p) {
      if (!devices.local_atom(p).number_of_atoms)
        continue;
      bounds[0] = std::min(bounds[0], local[2 * p]);
      bounds[1] = std::max(bounds[1], local[2 * p + 1]);
    }
    slab_.check_bounds(batch.box, bounds);
    slab_origin_ = bounds[0];
  }

  void correct_slab(const Force_Batch& batch, const Reciprocal_Atoms& atoms)
  {
    auto& devices = batch.devices;
    const auto range = make_atom_range(&devices);
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::compute_moments(
        batch.domain(p), atoms.charge[p], 1, sums_[p].data(), slab_origin_, false);
    }
    double sums[3];
    devices.reduce_sum(sums_, sums, 3);
    sums[1] /= devices.number_of_atoms();
    sums[2] -= sums[0] * sums[1];
    sums[0] /= devices.number_of_atoms();
    for (auto local_atoms : range) {
      if (!local_atoms.atom.number_of_atoms)
        continue;
      const int p = local_atoms.index;
      NEP_Slab::correct(
        batch.domain(p), atoms.charge[p], atoms.D_real[p], nullptr, slab_origin_, sums);
    }
  }

  void remove_mean(MultiGPU& devices, float* const* field, Rows rows)
  {
    const auto atoms = make_atom_range(&devices);
    for (auto local_atoms : atoms) {
      const int n = local_atoms.atom.number_of_atoms;
      if (!n)
        continue;
      const int p = local_atoms.index;
      sum_charge_field<<<1, 256, 0, local_atoms.stream>>>(n, field[p], sums_[p].data());
      GPU_CHECK_KERNEL
    }
    double total;
    devices.reduce_sum(sums_, &total, 1);
    const float mean = float(total / devices.number_of_atoms());
    for (auto local_atoms : atoms) {
      const int owned = local_atoms.atom.number_of_atoms;
      if (!owned)
        continue;
      const int p = local_atoms.index;
      const int n = rows == Rows::Centers ? devices.partition(p).num_centers : owned;
      subtract_charge_mean<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(n, mean, field[p]);
      GPU_CHECK_KERNEL
    }
  }
};

class Molecular_Partitions final : public Partitioned_Potential
{
public:
  double cutoff() const override { return input_.cutoff_; }

  Molecular_Partitions(MolecularInput input, Atom& atom)
    : input_(std::move(input)),
      partitions_(std::make_unique<Partition[]>(atom.partitions->number_of_partitions()))
  {
    alpha_ = Molecular::prepare_charges(input_, atom);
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
  Partitioned_PPPM pppm_;
  float alpha_;
  std::unique_ptr<Partition[]> partitions_;
  std::vector<int> index_, mapped_, ghosts_;
  void update(MultiGPU& devices, int p);

  int local_atom(int id) const
  {
    if (index_[id] < 0)
      PRINT_INPUT_ERROR("A molecular topology atom is outside the partition ghost region.");
    return index_[id];
  }

  void remap_term(MolecularAngle& angle) const
  {
    angle.first_ = local_atom(angle.first_);
    angle.center_ = local_atom(angle.center_);
    angle.last_ = local_atom(angle.last_);
  }

  void remap_term(MolecularDihedral& term) const
  {
    for (int& id : term.atoms_)
      id = local_atom(id);
  }

  template <int roles, typename T>
  void local_terms(
    const Partition& part,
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
    for (int i = 0; i < part.owned; ++i) {
      const int id = part.ids[i];
      for (int j = offsets[id]; j < offsets[id + 1]; ++j) {
        const int t = indices[j] / roles;
        if (mapped_[t] < 0) {
          mapped_[t] = static_cast<int>(local.size());
          local.push_back(terms[t]);
          remap_term(local.back());
        }
        local_indices.push_back(roles * mapped_[t] + indices[j] % roles);
      }
      local_offsets.push_back(static_cast<int>(local_indices.size()));
    }
    for (int i = 0; i < part.owned; ++i)
      for (int j = offsets[part.ids[i]]; j < offsets[part.ids[i] + 1]; ++j)
        mapped_[indices[j] / roles] = -1;
  }
};

void Molecular_Partitions::update(MultiGPU& devices, int p)
{
  auto& local_partition = partitions_[p];
  auto& ids = local_partition.ids;
  const auto& input = input_;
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
    index_[id] = static_cast<int>(i);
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
          index_[partner] < 0 && input.lj_weights_[j] == 0.0f &&
          (input.charges_.empty() || input.charges_[id] == 0.0f || input.charges_[partner] == 0.0f))
          continue;
        local.partners_.push_back(local_atom(partner));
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
        local.bond_partners_.push_back(local_atom(input.bond_partners_[j]));
        local.bond_types_.push_back(input.bond_types_[j]);
      }
      local.bond_offsets_.push_back(static_cast<int>(local.bond_partners_.size()));
    }
  }
  local_terms<1>(
    local_partition,
    input.angles_,
    input.angle_offsets_,
    input.angle_indices_,
    local.angles_,
    local.angle_offsets_,
    local.angle_indices_);
  local_terms<4>(
    local_partition,
    input.dihedrals_,
    input.dihedral_offsets_,
    input.dihedral_indices_,
    local.dihedrals_,
    local.dihedral_offsets_,
    local.dihedral_indices_);
  local_terms<4>(
    local_partition,
    input.impropers_,
    input.improper_offsets_,
    input.improper_indices_,
    local.impropers_,
    local.improper_offsets_,
    local.improper_indices_);
  for (int id : ids)
    index_[id] = -1;
  local_partition.work.upload_topology(local, owned);
  CHECK(gpuStreamSynchronize(nullptr));
}

void Molecular_Partitions::compute_partitions(const Force_Batch& batch)
{
  auto& devices = batch.devices;
  const bool has_charge = !input_.charges_.empty();
  if (size_t(devices.number_of_atoms()) != index_.size())
    PRINT_INPUT_ERROR("The atom count must match the fixed molecular topology.");
  if (batch.rebuilt)
    devices.synchronize();
  Reciprocal_Atoms atoms{};
  for (auto local : make_atom_range(&devices)) {
    const int p = local.index;
    auto& part = devices.partition(p);
    auto& atom = local.atom;
    const int n = atom.number_of_atoms;
    if (!n)
      continue;
    auto& work = partitions_[p].work;
    if (batch.rebuilt)
      update(devices, p);
    const auto domain = batch.domain(p);
    work.compute_pairs(domain, part.local_id.data(), batch.candidates(p));
    work.compute_bonded(domain);
    if (has_charge) {
      atoms.charge[p] = atom.charge.data();
      atoms.D_real[p] = work.charge_derivative_.data();
    }
  }
  if (has_charge)
    pppm_.compute(devices, batch.box, atoms, alpha_, true, input_.pppm_spacing_, true, false);
}

}

std::unique_ptr<Partitioned_Potential> create_domain_partitions(const Partition_Input& input)
{
  auto parts = std::make_unique<Domain_Partitions>(true, false);
  for (auto local : make_atom_range(input.atom.partitions)) {
    (void)local;
    parts->append(
      create_single_potential(input.model, input.tokens, input.box, input.atom, input.run_input));
  }
  return parts;
}

std::unique_ptr<Partitioned_Potential> create_nep_partitions(const Partition_Input& input)
{
  const auto file = NEP_Model::read(input.tokens[1].c_str());
  auto parts = std::make_unique<Domain_Partitions>(
    input.model.type == Potential_Model::Nep && !input.run_input.contains("dftd3"), true);
  auto& devices = *input.atom.partitions;
  for (auto local : make_atom_range(&devices))
    parts->append_nep(file, devices.device_id(local.index), local.index == 0);
  return parts;
}

std::unique_ptr<Partitioned_Potential> create_spin_partitions(const Partition_Input& input)
{
  const auto file = NEP_Spin::read_model(input.tokens[1].c_str(), input.run_input);
  auto parts = std::make_unique<Domain_Partitions>(false, false);
  for (auto local : make_atom_range(input.atom.partitions))
    parts->append(std::make_unique<NEP_Spin>(file, 0, local.index == 0));
  return parts;
}

std::unique_ptr<Partitioned_Potential> create_charge_partitions(const Partition_Input& input)
{
  return std::make_unique<Charge_Partitions<NEP_Charge_Model>>(input);
}

std::unique_ptr<Partitioned_Potential> create_vdw_partitions(const Partition_Input& input)
{
  return std::make_unique<Charge_Partitions<NEP_Charge_VDW_Model>>(input);
}

const char* check_molecular_partitions(
  const std::vector<std::string>& tokens, const Box& box, const Atom& atom, double& cutoff)
{
  if (tokens.size() != 3)
    return nullptr;
  const auto input = read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom);
  cutoff = std::max(cutoff, input.cutoff_);
  if (!input.pppm_spacing_)
    for (float charge : input.charges_)
      if (charge != 0.0f)
        return "molecular Ewald";
  if (
    MultiGPU::neighbor_cells(box, input.cutoff_) > std::max(1048576.0, 64.0 * atom.number_of_atoms))
    return "sparse molecular grid";
  return nullptr;
}

std::unique_ptr<Partitioned_Potential> create_molecular_partitions(const Partition_Input& input)
{
  const auto& tokens = input.tokens;
  if (tokens.size() != 3 || input.run_input.contains("dftd3"))
    PRINT_INPUT_ERROR(("MultiGPU does not support potential " + input.model.name + ".").c_str());
  return std::make_unique<Molecular_Partitions>(
    read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), input.atom), input.atom);
}
