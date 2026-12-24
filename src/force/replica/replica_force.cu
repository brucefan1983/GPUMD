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
Force evaluation of the replicas on one GPU, see replica_force.cuh.

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/fcp/fcp.cuh"
#include "force/ilp/ilp_nep.cuh"
#include "force/meam/meam_parameters.cuh"
#include "force/nep/nep.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "force/reaxff/reaxff.cuh"
#include "model/atom.cuh"
#include "replica_force.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/run_input.cuh"
#include <fstream>

namespace
{

unsigned long long hash_file(const std::string& filename)
{
  std::ifstream input(filename, std::ios::binary);
  if (!input.is_open())
    PRINT_INPUT_ERROR("Cannot open the multi_replica potential file.");

  unsigned long long hash = 1469598103934665603ULL;
  char buffer[8192];
  while (input.good()) {
    input.read(buffer, sizeof(buffer));
    const std::streamsize count = input.gcount();
    for (std::streamsize i = 0; i < count; ++i) {
      hash ^= static_cast<unsigned char>(buffer[i]);
      hash *= 1099511628211ULL;
    }
  }
  if (input.bad())
    PRINT_INPUT_ERROR("Cannot read the multi_replica potential file.");
  return hash;
}

void mix_input(unsigned long long& hash, const void* values, size_t bytes)
{
  const auto* data = static_cast<const unsigned char*>(values);
  hash = (hash ^ bytes) * 1099511628211ULL;
  for (size_t i = 0; i < bytes; ++i)
    hash = (hash ^ data[i]) * 1099511628211ULL;
}

// Wraps atoms into the box. Coordinates are rewritten only when an atom is wrapped:
// the x -> s -> x round trip is not exact, so rewriting every atom would perturb
// positions in the last bit at each extra evaluation (e.g. after a resume).
__device__ bool wrap_replica_axis(double& s, int periodic)
{
  if (periodic != 1 || !(s < 0.0 || s > 1.0))
    return false;
  s += s < 0.0 ? 1.0 : -1.0;
  return true;
}

__global__ void gpu_prepare_replica_force(
  int count, Box box, double* x, double* force, double* potential, double* virial)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= count)
    return;
  double* y = x + count;
  double* z = y + count;
  double sx = box.cpu_h[9] * x[n] + box.cpu_h[10] * y[n] + box.cpu_h[11] * z[n];
  double sy = box.cpu_h[12] * x[n] + box.cpu_h[13] * y[n] + box.cpu_h[14] * z[n];
  double sz = box.cpu_h[15] * x[n] + box.cpu_h[16] * y[n] + box.cpu_h[17] * z[n];
  const bool wrapped_x = wrap_replica_axis(sx, box.pbc_x);
  const bool wrapped_y = wrap_replica_axis(sy, box.pbc_y);
  const bool wrapped_z = wrap_replica_axis(sz, box.pbc_z);
  if (wrapped_x || wrapped_y || wrapped_z) {
    x[n] = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
    y[n] = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
    z[n] = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
  }
  potential[n] = 0.0;
  for (int d = 0; d < 3; ++d)
    force[n + d * count] = 0.0;
  for (int d = 0; d < 9; ++d)
    virial[n + static_cast<size_t>(d) * count] = 0.0;
}

} // namespace

Potential_Model read_replica_potential(
  std::vector<std::string>& tokens,
  const RunInput& run_input,
  const Atom& atom,
  const std::vector<Group>& group,
  unsigned long long& hash)
{
  hash = hash_file(tokens[1]);
  tokens[1] = get_compact_nep_filename(tokens[1]);
  const auto model = read_potential_model(tokens[1], atom);
  if (model.type == Potential_Model::Spin || model.type == Potential_Model::Temperature)
    PRINT_INPUT_ERROR("Replica dynamics requires a temperature-independent model without spin.");
  if (model.replica == Potential_Model::Disabled)
    PRINT_INPUT_ERROR("This external potential does not support replica streams.");
  if (tokens.size() != (model.second_file ? 3u : 2u))
    PRINT_INPUT_ERROR("Incorrect number of files for the replica potential.");
  std::vector<std::string> files;
  if (model.type == Potential_Model::Meam)
    files = meam_parameter_files(tokens[1].c_str());
  if (model.type == Potential_Model::IlpNep)
    files = ilp_nep_files(tokens[2].c_str());
  if (model.type == Potential_Model::Fcp)
    files = fcp_parameter_files(tokens[1].c_str());
  if (model.type == Potential_Model::Reaxff) {
    files = reaxff_parameter_files(tokens[1].c_str());
    mix_input(hash, atom.cpu_charge.data(), atom.cpu_charge.size() * sizeof(float));
  }
  if (model.layout == Potential_Model::Layers)
    for (const auto& g : group)
      mix_input(hash, g.cpu_label.data(), g.cpu_label.size() * sizeof(int));
  if (tokens.size() == 3)
    files.push_back(tokens[2]);
  for (const auto& file : files) {
    const auto value = hash_file(file);
    mix_input(hash, &value, sizeof(value));
  }
  const auto* d3 = run_input.find_first("dftd3");
  if (d3)
    for (const auto& token : d3->tokens)
      mix_input(hash, token.data(), token.size());
  return model;
}

void prepare_replica_force(const Force_Domain& domain, double* position)
{
  const int n = domain.num_owned;
  gpu_prepare_replica_force<<<(n - 1) / 128 + 1, 128, 0, domain.stream>>>(
    n, domain.box, position, domain.force, domain.potential, domain.virial);
  GPU_CHECK_KERNEL
}

Replica_Model::Replica_Model() = default;
Replica_Model::~Replica_Model() = default;

void Replica_Model::initialize(
  const Potential_Model& model, const std::string& filename, const RunInput& input, bool verbose)
{
  if (model.type == Potential_Model::Nep) {
    energy_nep = std::make_unique<NEP_Model>(NEP_Model::read(filename.c_str()), verbose);
  } else if (model.type == Potential_Model::Charge) {
    charge_nep = std::make_unique<NEP_Charge_Model>(filename.c_str(), input, verbose);
  } else if (model.type == Potential_Model::Vdw) {
    vdw_nep = std::make_unique<NEP_Charge_VDW_Model>(filename.c_str(), input);
  }
}

void Replica_Force::initialize(
  const Replica_Model& shared,
  const Potential_Model& model,
  const std::vector<std::string>& tokens,
  const Box& box,
  Atom& atom,
  const RunInput& input,
  gpuStream_t stream,
  bool verbose)
{
  if (shared.energy_nep)
    potential_ = std::make_unique<NEP>(*shared.energy_nep, atom.number_of_atoms, &input);
  else if (shared.charge_nep)
    potential_ = std::make_unique<NEP_Charge>(
      *shared.charge_nep, atom.number_of_atoms, input, stream, verbose);
  else if (shared.vdw_nep)
    potential_ = std::make_unique<NEP_Charge_VDW>(*shared.vdw_nep, atom.number_of_atoms, input);
  else
    potential_ = create_single_potential(model, tokens, box, atom, input);
  wrap_ = model.type != Potential_Model::Fcp;
  check_force_array_sizes(
    atom.number_of_atoms,
    atom.type,
    atom.position_per_atom,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom);
}

void Replica_Force::reset_state() { potential_->reset_state(); }

void Replica_Force::compute(Box& box, Atom& atom, gpuStream_t stream)
{
  Box local_box = box;
  const Force_Input input{
    atom.number_of_atoms,
    local_box,
    atom.type,
    atom.position_per_atom,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom,
    group_,
    0.0f,
    stream};
  const auto domain = input.domain();
  if (wrap_)
    prepare_replica_force(domain, atom.position_per_atom.data());
  else
    clear_force_properties(
      input.number_of_atoms, input.potential, input.force, input.virial, stream);
  potential_->compute(input);
}
