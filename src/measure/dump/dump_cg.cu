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

/*-----------------------------------------------------------------------------------------------100
Dump training data for NEP-CG

Major contributors:
  Zheyong Fan: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "dump_cg.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <iostream>
#include <string>
#include <vector>

static __global__ void gpu_sum(const int N, const double* g_data, double* g_data_sum)
{
  int number_of_rounds = (N - 1) / 1024 + 1;
  __shared__ double s_data[1024];
  s_data[threadIdx.x] = 0.0;
  for (int round = 0; round < number_of_rounds; ++round) {
    int n = threadIdx.x + round * 1024;
    if (n < N) {
      s_data[threadIdx.x] += g_data[n + blockIdx.x * N];
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_data[threadIdx.x] += s_data[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    g_data_sum[blockIdx.x] = s_data[0];
  }
}

Dump_CG::Dump_CG(const std::vector<std::string>& tokens, std::vector<Group>& group)
{
  parse(tokens, group);
  action_name = "dump_cg";
}

void Dump_CG::parse(const std::vector<std::string>& tokens, std::vector<Group>& group)
{
  const int num_param = tokens.size();
  printf("Dump train.xyz for NEP-CG.\n");

  if (num_param < 3) {
    PRINT_INPUT_ERROR("dump_cg should have at least 2 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("dump interval should > 0.");
  }

  printf("    every %d steps.\n", dump_interval_);

  if (!is_valid_int(tokens[2], &grouping_method_)) {
    PRINT_INPUT_ERROR("grouping method should be an integer.");
  }
  if (grouping_method_ < 0) {
    PRINT_INPUT_ERROR("grouping method should >= 0.");
  }
  if (static_cast<size_t>(grouping_method_) >= group.size()) {
    PRINT_INPUT_ERROR("grouping method should < number of grouping methods.");
  }

  for (int count : group[grouping_method_].cpu_size) {
    if (count == 0) {
      PRINT_INPUT_ERROR("dump_cg requires consecutive bead labels starting from zero.");
    }
  }
  printf("    using grouping method %d to define beads.\n", grouping_method_);
}

void Dump_CG::pre_run(
  const int number_of_steps,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  Force&)
{
  if (number_of_steps < dump_interval_) {
    PRINT_INPUT_ERROR("dump_cg interval cannot exceed the number of steps.");
  }
  fid_ = my_fopen("train.xyz", "a");

  gpu_total_virial_.initialize(multigpu_, 6);
  cpu_force_per_atom_.resize(atom.number_of_atoms * 3);
  bead_name_.resize(atom.number_of_atoms);

  std::ifstream input("bead_name.txt");
  if (!input.is_open()) {
    std::cout << "Failed to open bead_name.txt." << std::endl;
    exit(1);
  } else {
    for (int n = 0; n < atom.number_of_atoms; ++n) {
      std::vector<std::string> tokens = get_tokens(input);
      if (tokens.size() != 1) {
        std::cout << "Each line of bead_name.txt should have one value." << std::endl;
        exit(1);
      }
      bead_name_[n] = tokens[0];
    }
    input.close();
  }
}

void Dump_CG::output_line2(
  const Box& box,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& thermo,
  const double extra_virial)
{
  double energy;
  thermo.copy_to_host(&energy, 1, 1);
  for (int p = 0; p < gpu_total_virial_.count(); ++p) {
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    auto& virial = multigpu_ ? multigpu_->local_atom(p).virial_per_atom : virial_per_atom;
    const int n = multigpu_ ? multigpu_->local_atom(p).number_of_atoms : virial.size() / 9;
    gpu_sum<<<6, 1024>>>(n, virial.data(), gpu_total_virial_[p].data());
    GPU_CHECK_KERNEL
  }
  gpu_total_virial_.sum(cpu_total_virial_);
  const auto& virial = cpu_total_virial_;

  // PBC
  fprintf(
    fid_, " pbc=\"%c %c %c\"", box.pbc_x ? 'T' : 'F', box.pbc_y ? 'T' : 'F', box.pbc_z ? 'T' : 'F');

  // box
  fprintf(
    fid_,
    " Lattice=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\"",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);

  fprintf(fid_, " energy=%.8f", energy);
  fprintf(
    fid_,
    " virial=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\"",
    virial[0] + extra_virial,
    virial[3],
    virial[4],
    virial[3],
    virial[1] + extra_virial,
    virial[5],
    virial[4],
    virial[5],
    virial[2] + extra_virial);

  // Properties
  fprintf(fid_, " Properties=species:S:1:pos:R:3:forces:R:3\n");
}

void Dump_CG::output_beads(const Group& group, const Atom& atom, const Box& box)
{
  const int N = atom.number_of_atoms;
  const auto& position = atom.cpu_position_per_atom;
  for (int b = 0; b < group.number; ++b) {
    const int start = group.cpu_size_sum[b];
    const int first = group.cpu_contents[start];
    double mass = 0.0;
    double center[3] = {0.0, 0.0, 0.0};
    double force[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < group.cpu_size[b]; ++k) {
      const int n = group.cpu_contents[start + k];
      double dr[3];
      for (int d = 0; d < 3; ++d) {
        dr[d] = position[n + d * N] - position[first + d * N];
      }
      apply_mic(box, dr[0], dr[1], dr[2]);
      mass += atom.cpu_mass[n];
      for (int d = 0; d < 3; ++d) {
        center[d] += (position[first + d * N] + dr[d]) * atom.cpu_mass[n];
        force[d] += cpu_force_per_atom_[n + d * N];
      }
    }
    fprintf(fid_, "%s", bead_name_[first].c_str());
    for (int d = 0; d < 3; ++d) {
      fprintf(fid_, " %.8f", center[d] / mass);
    }
    for (int d = 0; d < 3; ++d) {
      fprintf(fid_, " %.8f", force[d]);
    }
    fprintf(fid_, "\n");
  }
}

void Dump_CG::end_of_step(
  const int,
  const int step,
  const double,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>& thermo,
  Force&)
{
  if ((step + 1) % dump_interval_ != 0) {
    return;
  }

  const Group& g = group[grouping_method_];
  if (multigpu_) {
    multigpu_->gather(&Atom::position_per_atom, atom.cpu_position_per_atom);
    multigpu_->gather(&Atom::force_per_atom, cpu_force_per_atom_);
  } else {
    atom.position_per_atom.copy_to_host(atom.cpu_position_per_atom.data());
    atom.force_per_atom.copy_to_host(cpu_force_per_atom_.data());
  }

  const double extra_virial =
    (atom.number_of_atoms - g.number) * K_B * integrate.get_temperature2();
  fprintf(fid_, "%d\n", g.number);
  output_line2(box, atom.virial_per_atom, thermo, extra_virial);
  output_beads(g, atom, box);
  fflush(fid_);
}

void Dump_CG::post_run(const int, const double, Integrate&, Atom&, Box&) { fclose(fid_); }
