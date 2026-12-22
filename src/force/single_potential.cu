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

#include "force/nep/nep.cuh"
#include "force/nep_charge/nep_charge.cuh"
#include "force/nep_charge_vdw/nep_charge_vdw.cuh"
#include "model/atom.cuh"
#include "multigpu/multigpu.cuh"
#include "single_potential.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_file.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <fstream>

std::string read_nep_model_if_present(const std::string& filename, const Atom& atom)
{
  const auto header = get_potential_header(filename);
  if (!std::equal(
        header.begin() + 2, header.end(), atom.type_symbols.begin(), atom.type_symbols.end())) {
    PRINT_INPUT_ERROR(("The atomic species and/or the order of the species are not consistent "
                       "between the multiple potentials: " +
                       filename)
                        .c_str());
  }
  if (!NEP_File::is_nep_header(header.front())) {
    return {};
  }
  std::ifstream input(filename);
  std::string model;
  std::string error;
  if (!NEP_File::read_model_name(input, model, error)) {
    PRINT_INPUT_ERROR(error.c_str());
  }
  return model;
}

std::unique_ptr<Potential> create_nep(
  const std::string& model,
  const std::string& filename,
  const int number_of_atoms,
  const RunInput& run_input,
  MultiGPU* devices)
{
  if (model == "nep" || model == "nep_temperature") {
    if (devices) {
      gpu_detail::Device_Guard guard(devices->device_id(0));
      return std::make_unique<NEP>(NEP_Model::read(filename.c_str()), *devices, run_input);
    }
    return std::make_unique<NEP>(filename.c_str(), number_of_atoms, run_input);
  }
  const int capacity = devices ? 1 : number_of_atoms;
  if (model == "qnep1" || model == "qnep2" || model == "qnep3") {
    return std::make_unique<NEP_Charge>(filename.c_str(), capacity, run_input);
  }
  if (model == "nep_vdw" || model == "qnep3_vdw") {
    return std::make_unique<NEP_Charge_VDW>(filename.c_str(), capacity, run_input);
  }
  PRINT_INPUT_ERROR("illegal potential model.\n");
}

static __global__ void initialize_properties(
  int N, double* g_fx, double* g_fy, double* g_fz, double* g_pe, double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_fx[n1] = 0.0;
    g_fy[n1] = 0.0;
    g_fz[n1] = 0.0;
    g_pe[n1] = 0.0;
    g_virial[n1 + 0 * N] = 0.0;
    g_virial[n1 + 1 * N] = 0.0;
    g_virial[n1 + 2 * N] = 0.0;
    g_virial[n1 + 3 * N] = 0.0;
    g_virial[n1 + 4 * N] = 0.0;
    g_virial[n1 + 5 * N] = 0.0;
    g_virial[n1 + 6 * N] = 0.0;
    g_virial[n1 + 7 * N] = 0.0;
    g_virial[n1 + 8 * N] = 0.0;
  }
}

void clear_force_properties(
  const int number_of_atoms,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  gpuStream_t stream)
{
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128, 0, stream>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + number_of_atoms * 2,
    potential_per_atom.data(),
    virial_per_atom.data());
  GPU_CHECK_KERNEL
}

void check_force_array_sizes(
  const int number_of_atoms,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const GPU_Vector<double>& potential,
  const GPU_Vector<double>& force,
  const GPU_Vector<double>& virial)
{
  const auto N = static_cast<size_t>(number_of_atoms);
  if (
    number_of_atoms <= 0 || type.size() != N || position.size() != 3 * N || potential.size() != N ||
    force.size() != 3 * N || virial.size() != 9 * N) {
    PRINT_INPUT_ERROR("Force input and output arrays must match the current atom count.");
  }
}

void compute_partitioned_nep(
  Potential& potential,
  MultiGPU& devices,
  Box& box,
  float temperature,
  bool publish,
  Auxiliary_Force* output)
{
  if (auto* nep = dynamic_cast<NEP*>(&potential)) {
    nep->compute_partitions(devices, box, temperature, output);
  } else if (auto* charge = dynamic_cast<NEP_Charge*>(&potential)) {
    charge->compute_partitions(devices, box, publish, output);
  } else if (auto* vdw = dynamic_cast<NEP_Charge_VDW*>(&potential)) {
    vdw->compute_partitions(devices, box, publish, output);
  } else {
    PRINT_INPUT_ERROR("Unsupported partitioned NEP model.");
  }
}

void compute_single_potential(
  Potential& potential,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  const Atom& atom,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const float temperature)
{
  const int number_of_atoms = atom.number_of_atoms;
  check_force_array_sizes(
    number_of_atoms,
    atom.type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);
  clear_force_properties(number_of_atoms, potential_per_atom, force_per_atom, virial_per_atom);
  potential.compute(
    number_of_atoms,
    box,
    atom.type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    group,
    potential.is_temperature_dependent() ? temperature : 0.0f);
}
