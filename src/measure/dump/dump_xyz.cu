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
Dump per-atom data to user-specified file(s) in the extended XYZ format

Major contributors:
  Zheyong Fan: Initial implementation.
  Paul Erhart: Configurable trajectory precision.
  Xiangyang Liu: Trajectory splitting by frame count.
  Chengbing Chen: Spin trajectories, magnetic forces, and full spin virials.
  Ting Liang: Output of unwrapped positions only.
--------------------------------------------------------------------------------------------------*/

#include "dump_xyz.cuh"
#include "force/force.cuh"
#include "measure/parse_utilities.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"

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

Dump_XYZ::Dump_XYZ(
  const std::vector<std::string>& tokens,
  const std::vector<Group>& groups,
  Atom& atom,
  bool is_nep_charge_input)
{
  is_nep_charge_ = is_nep_charge_input;

  parse(tokens, groups);

  if (use_unwrapped_position_ || quantities_.has_unwrapped_position_) {
    atom.enable_unwrapped_position();
  }

  action_name = "dump_xyz";
  sync_after_end_of_step_ = false;
}

void Dump_XYZ::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  const int num_param = tokens.size();
  printf("Dump extended XYZ.\n");

  if (num_param < 3) {
    PRINT_INPUT_ERROR("dump_xyz should have at least 2 parameters.\n");
  }

  // The old syntax started with <grouping_method> <group_id> <interval>, so tokens[2] and
  // tokens[3] were both integers. In the current syntax tokens[2] is the file name and tokens[3]
  // is an option or a quantity keyword, neither of which is an integer.
  int scratch;
  if (num_param >= 4 && is_valid_int(tokens[2], &scratch) && is_valid_int(tokens[3], &scratch)) {
    PRINT_INPUT_ERROR("dump_xyz no longer takes <grouping_method> <group_id> as its first two "
                      "parameters. Use dump_xyz <interval> <filename> [group <grouping_method> "
                      "<group_id>] instead.");
  }

  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("dump interval should > 0.");
  } else {
    printf("    every %d steps.\n", dump_interval_);
  }

  // filename
  std::string filename_temp = tokens[2];
  printf("    into file %s.\n", filename_temp.c_str());
  if (filename_temp.back() == '*') {
    separated_ = 1;
    filename_ = filename_temp.substr(0, filename_temp.size() - 1);
  } else {
    separated_ = 0;
    filename_ = filename_temp;
  }

  bool group_seen = false;
  bool precision_seen = false;
  bool split_seen = false;

  for (int m = 3; m < num_param; ++m) {
    if (tokens[m] == "spin") {
      has_spin_ = true;
      continue;
    }
    if (tokens[m] == "mforce") {
      has_mforce_ = true;
      continue;
    }

    if (tokens[m] == "spin_velocity") {
      has_spin_velocity_ = true;
      continue;
    }

    if (tokens[m] == "group") {
      if (group_seen) {
        PRINT_INPUT_ERROR("Option 'group' is specified more than once in dump_xyz.\n");
      }
      // A bare 'group' used to be the quantity that writes the group labels as a column, so say
      // what it is called now rather than only complaining about the missing arguments.
      int probe;
      if (
        m + 2 >= num_param || !is_valid_int(tokens[m + 1], &probe) ||
        !is_valid_int(tokens[m + 2], &probe)) {
        PRINT_INPUT_ERROR(
          "Option 'group' should be followed by a grouping method and a group ID. The quantity "
          "that writes group labels as a column is now called 'group_labels'.");
      }
      parse_group(tokens, false, groups, m, grouping_method_, group_id_);
      group_seen = true;
      continue;
    }
    if (tokens[m] == "unwrapped_position_only") {
      if (use_unwrapped_position_) {
        PRINT_INPUT_ERROR(
          "Option 'unwrapped_position_only' is specified more than once in dump_xyz.\n");
      }
      use_unwrapped_position_ = true;
      printf("    unwrapped positions only.\n");
      continue;
    }
    if (tokens[m] == "precision") {
      if (precision_seen) {
        PRINT_INPUT_ERROR("Option 'precision' is specified more than once in dump_xyz.\n");
      }
      parse_precision(tokens, m, precision_);
      precision_seen = true;
      continue;
    }
    if (tokens[m] == "split") {
      if (split_seen) {
        PRINT_INPUT_ERROR("Option 'split' is specified more than once in dump_xyz.\n");
      }
      if (
        m + 1 >= num_param || !is_valid_int(tokens[m + 1], &split_frames_) || split_frames_ <= 0) {
        PRINT_INPUT_ERROR("Option 'split' requires a positive number of frames.\n");
      }
      ++m;
      split_seen = true;
      printf("    split every %d frames.\n", split_frames_);
      continue;
    }
    if (!parse_dump_quantity(tokens[m], quantities_, is_nep_charge_, groups, "dump_xyz")) {
      PRINT_INPUT_ERROR("Unrecognized argument in dump_xyz.\n");
    }
  }

  if (use_unwrapped_position_ && quantities_.has_unwrapped_position_) {
    PRINT_INPUT_ERROR("Options 'unwrapped_position' and 'unwrapped_position_only' are mutually "
                      "exclusive in dump_xyz.\n");
  }

  if (split_frames_ > 0 && separated_) {
    PRINT_INPUT_ERROR("Option 'split' cannot be combined with a filename ending in '*'.\n");
  }

  if (grouping_method_ < 0) {
    printf("    for the whole system.\n");
  }
}

void Dump_XYZ::pre_run(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  if (split_frames_ > 0) {
    splitter_.reset(filename_, split_frames_);
    fid_ = nullptr;
  } else if (separated_ == 0) {
    fid_ = my_fopen(filename_.c_str(), "a");
  }

  // %g rather than %f so that quantities of any magnitude keep all their significant digits;
  // %.9g round-trips a float and %.17g round-trips a double.
  fmt_ = (precision_ == 1) ? " %.9g" : " %.17g";

  const int num_components = atom.has_spin ? 9 : 6;
  gpu_total_virial_.resize(multigpu_ ? multigpu_->number_of_partitions() : 1);
  if (multigpu_) {
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      gpu_detail::Device_Guard guard(multigpu_->partition(p).device_id);
      gpu_total_virial_[p].resize(num_components);
    }
  } else {
    gpu_total_virial_[0].resize(num_components);
  }
  cpu_total_virial_.resize(num_components);
  if (quantities_.has_force_) {
    cpu_force_per_atom_.resize(atom.number_of_atoms * 3);
  }
  if ((has_spin_ || has_mforce_ || has_spin_velocity_) && !atom.has_spin) {
    PRINT_INPUT_ERROR(
      "dump_xyz spin/mforce/spin_velocity require a NEP-spin model and spin:R:3 in model.xyz.");
  }
  if (has_spin_velocity_ && !atom.spin_velocity_initialized) {
    PRINT_INPUT_ERROR("dump_xyz spin_velocity requires TSPIN or spin_vel:R:3 in model.xyz.");
  }

  if (has_spin_) {
    cpu_spin_per_atom_.resize(atom.number_of_atoms * 3);
  }
  if (has_mforce_) {
    cpu_mforce_per_atom_.resize(atom.number_of_atoms * 3);
  }
  if (has_spin_velocity_) {
    cpu_spin_velocity_per_atom_.resize(atom.number_of_atoms * 3);
  }

  if (quantities_.has_potential_) {
    cpu_potential_per_atom_.resize(atom.number_of_atoms);
  }
  if (use_unwrapped_position_ || quantities_.has_unwrapped_position_) {
    cpu_unwrapped_position_.resize(atom.number_of_atoms * 3);
  }
  if (quantities_.has_virial_) {
    cpu_virial_per_atom_.resize(atom.number_of_atoms * 9);
  }
  if (quantities_.has_bec_) {
    cpu_bec_.resize(atom.number_of_atoms * 9);
  }
}

void Dump_XYZ::read_quantity(
  Atom& atom, GPU_Vector<double> Atom::* quantity, std::vector<double>& data)
{
  if (multigpu_) {
    multigpu_->gather(quantity, data);
  } else {
    (atom.*quantity).copy_to_host(data.data());
  }
}

void Dump_XYZ::print_tensor(const char* name, const double* tensor)
{
  // fmt_ carries a leading space, which is wanted between values but not right after the quote
  const char* separated_fmt = fmt_.c_str();
  const char* first_fmt = separated_fmt + 1;
  fprintf(fid_, " %s=\"", name);
  for (int d = 0; d < 9; ++d) {
    fprintf(fid_, (d == 0) ? first_fmt : separated_fmt, tensor[d]);
  }
  fprintf(fid_, "\"");
}

void Dump_XYZ::output_line2(
  const double time,
  const Box& box,
  std::vector<Group>& groups,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& gpu_thermo)
{
  // time
  fprintf(fid_, "Time=%.8f", time * TIME_UNIT_CONVERSION); // output time is in units of fs

  // PBC
  fprintf(
    fid_, " pbc=\"%c %c %c\"", box.pbc_x ? 'T' : 'F', box.pbc_y ? 'T' : 'F', box.pbc_z ? 'T' : 'F');

  // box
  const double lattice[9] = {
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]};
  print_tensor("Lattice", lattice);

  // Energy and virials in eV, and symmetric stress in eV/A^3.
  double cpu_thermo[8];
  gpu_thermo.copy_to_host(cpu_thermo, 8);
  const int components = cpu_total_virial_.size();
  if (multigpu_) {
    cpu_total_virial_.assign(components, 0.0);
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      auto& part = multigpu_->partition(p);
      const int n = part.atom.number_of_atoms;
      if (n == 0) {
        continue;
      }
      gpu_detail::Device_Guard guard(part.device_id);
      gpu_sum<<<components, 1024, 0, part.stream.get()>>>(
        n, part.atom.virial_per_atom.data(), gpu_total_virial_[p].data());
      GPU_CHECK_KERNEL
      double local[9];
      part.stream.synchronize();
      gpu_total_virial_[p].copy_to_host(local);
      for (int d = 0; d < components; ++d) {
        cpu_total_virial_[d] += local[d];
      }
    }
  } else {
    const int N = virial_per_atom.size() / 9;
    gpu_sum<<<components, 1024>>>(N, virial_per_atom.data(), gpu_total_virial_[0].data());
    GPU_CHECK_KERNEL
    gpu_total_virial_[0].copy_to_host(cpu_total_virial_.data());
  }

  fprintf(fid_, " energy=");
  fprintf(fid_, fmt_.c_str() + 1, cpu_thermo[1]);

  const double virial[9] = {
    cpu_total_virial_[0],
    cpu_total_virial_[3],
    cpu_total_virial_[4],
    cpu_total_virial_[3],
    cpu_total_virial_[1],
    cpu_total_virial_[5],
    cpu_total_virial_[4],
    cpu_total_virial_[5],
    cpu_total_virial_[2]};
  print_tensor("virial", virial);

  if (cpu_total_virial_.size() == 9) {
    const double spin_virial[9] = {
      cpu_total_virial_[0],
      cpu_total_virial_[3],
      cpu_total_virial_[4],
      cpu_total_virial_[6],
      cpu_total_virial_[1],
      cpu_total_virial_[5],
      cpu_total_virial_[7],
      cpu_total_virial_[8],
      cpu_total_virial_[2]};
    print_tensor("spin_virial", spin_virial);
  }

  const double stress[9] = {
    cpu_thermo[2],
    cpu_thermo[5],
    cpu_thermo[6],
    cpu_thermo[5],
    cpu_thermo[3],
    cpu_thermo[7],
    cpu_thermo[6],
    cpu_thermo[7],
    cpu_thermo[4]};
  print_tensor("stress", stress);

  // Properties
  fprintf(fid_, " Properties=species:S:1:pos:R:3");

  if (quantities_.has_mass_) {
    fprintf(fid_, ":mass:R:1");
  }
  if (quantities_.has_charge_) {
    fprintf(fid_, ":charge:R:1");
  }
  if (quantities_.has_bec_) {
    fprintf(fid_, ":bec:R:9");
  }
  if (quantities_.has_velocity_) {
    fprintf(fid_, ":vel:R:3");
  }
  if (quantities_.has_force_) {
    fprintf(fid_, ":forces:R:3");
  }
  if (has_spin_) {
    fprintf(fid_, ":spin:R:3");
  }
  if (has_mforce_) {
    fprintf(fid_, ":mforce:R:3");
  }
  if (has_spin_velocity_) {
    fprintf(fid_, ":spin_vel:R:3");
  }

  if (quantities_.has_potential_) {
    fprintf(fid_, ":energy_atom:R:1");
  }
  if (quantities_.has_unwrapped_position_) {
    fprintf(fid_, ":unwrapped_position:R:3");
  }
  if (quantities_.has_virial_) {
    fprintf(fid_, ":virial:R:9");
  }
  if (quantities_.has_group_) {
    const int num_grouping_methods = groups.size();
    fprintf(fid_, ":group:I:%d", num_grouping_methods);
  }

  if (use_unwrapped_position_) {
    fprintf(fid_, " position_mode=unwrapped");
  }

  // Over
  fprintf(fid_, "\n");
}

void Dump_XYZ::end_of_step(
  const int,
  const int step,
  const double global_time,
  Integrate&,
  std::vector<Group>& groups,
  Atom& atom,
  Box& box,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if ((step + 1) % dump_interval_ != 0)
    return;

  int number_of_atoms_to_dump = atom.number_of_atoms;
  if (grouping_method_ >= 0) {
    number_of_atoms_to_dump = groups[grouping_method_].cpu_size[group_id_];
  }

  read_quantity(atom, &Atom::position_per_atom, atom.cpu_position_per_atom);
  if (!multigpu_ && quantities_.has_mass_) {
    atom.mass.copy_to_host(atom.cpu_mass.data());
  }
  if (multigpu_ && quantities_.has_charge_) {
    multigpu_->gather(is_nep_charge_ ? &Atom::model_charge : &Atom::charge, cpu_charge_);
  } else if (quantities_.has_charge_) {
    GPU_Vector<float>& pot_charge = force.get_potential(0).get_charge_reference();
    if (static_cast<int>(pot_charge.size()) == atom.number_of_atoms) {
      pot_charge.copy_to_host(atom.cpu_charge.data());
    } else {
      atom.charge.copy_to_host(atom.cpu_charge.data());
    }
  }
  if (quantities_.has_bec_) {
    if (multigpu_) {
      multigpu_->gather(&Atom::model_bec, cpu_bec_);
    } else {
      force.get_potential(0).get_bec_reference().copy_to_host(cpu_bec_.data());
    }
  }
  if (quantities_.has_velocity_) {
    read_quantity(atom, &Atom::velocity_per_atom, atom.cpu_velocity_per_atom);
  }
  if (quantities_.has_force_) {
    read_quantity(atom, &Atom::force_per_atom, cpu_force_per_atom_);
  }
  if (has_spin_) {
    read_quantity(atom, &Atom::spin_per_atom, cpu_spin_per_atom_);
  }
  if (has_mforce_) {
    read_quantity(atom, &Atom::mforce_per_atom, cpu_mforce_per_atom_);
  }
  if (has_spin_velocity_) {
    read_quantity(atom, &Atom::spin_velocity_per_atom, cpu_spin_velocity_per_atom_);
  }

  if (quantities_.has_potential_) {
    read_quantity(atom, &Atom::potential_per_atom, cpu_potential_per_atom_);
  }
  if (use_unwrapped_position_ || quantities_.has_unwrapped_position_) {
    read_quantity(atom, &Atom::unwrapped_position, cpu_unwrapped_position_);
  }
  if (quantities_.has_virial_) {
    read_quantity(atom, &Atom::virial_per_atom, cpu_virial_per_atom_);
  }

  if (separated_) {
    std::string filename = filename_ + std::to_string(step + 1);
    fid_ = my_fopen(filename.data(), "w");
  } else if (split_frames_ > 0 && splitter_.needs_new_file()) {
    if (fid_ != nullptr) {
      fclose(fid_);
    }
    const std::string filename = splitter_.next_filename();
    fid_ = my_fopen(filename.c_str(), "w");
  }

  // line 1
  fprintf(fid_, "%d\n", number_of_atoms_to_dump);

  // line 2
  output_line2(global_time, box, groups, atom.virial_per_atom, thermo);

  // other lines
  const auto& positions =
    use_unwrapped_position_ ? cpu_unwrapped_position_ : atom.cpu_position_per_atom;
  for (int n = 0; n < number_of_atoms_to_dump; n++) {

    int m = n;
    if (grouping_method_ >= 0) {
      int group_size_sum = groups[grouping_method_].cpu_size_sum[group_id_];
      m = groups[grouping_method_].cpu_contents[group_size_sum + n];
    }

    fprintf(fid_, "%s", atom.get_symbol(m).c_str());
    for (int d = 0; d < 3; ++d) {
      fprintf(fid_, fmt_.c_str(), positions[m + atom.number_of_atoms * d]);
    }
    if (quantities_.has_mass_) {
      fprintf(fid_, fmt_.c_str(), atom.cpu_mass[m]);
    }
    if (quantities_.has_charge_) {
      fprintf(fid_, fmt_.c_str(), multigpu_ ? cpu_charge_[m] : atom.cpu_charge[m]);
    }
    if (quantities_.has_bec_) {
      for (int d = 0; d < 9; ++d) {
        fprintf(fid_, fmt_.c_str(), cpu_bec_[m + atom.number_of_atoms * d]);
      }
    }
    if (quantities_.has_velocity_) {
      const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
      for (int d = 0; d < 3; ++d) {
        fprintf(
          fid_,
          fmt_.c_str(),
          atom.cpu_velocity_per_atom[m + atom.number_of_atoms * d] * natural_to_A_per_fs);
      }
    }
    if (quantities_.has_force_) {
      for (int d = 0; d < 3; ++d) {
        fprintf(fid_, fmt_.c_str(), cpu_force_per_atom_[m + atom.number_of_atoms * d]);
      }
    }
    if (has_spin_) {
      for (int d = 0; d < 3; ++d) {
        fprintf(fid_, fmt_.c_str(), cpu_spin_per_atom_[m + atom.number_of_atoms * d]);
      }
    }
    if (has_mforce_) {
      for (int d = 0; d < 3; ++d) {
        fprintf(fid_, fmt_.c_str(), cpu_mforce_per_atom_[m + atom.number_of_atoms * d]);
      }
    }
    if (has_spin_velocity_) {
      const double natural_to_per_fs = 1.0 / TIME_UNIT_CONVERSION;
      for (int d = 0; d < 3; ++d) {
        fprintf(
          fid_,
          fmt_.c_str(),
          cpu_spin_velocity_per_atom_[m + atom.number_of_atoms * d] * natural_to_per_fs);
      }
    }

    if (quantities_.has_potential_) {
      fprintf(fid_, fmt_.c_str(), cpu_potential_per_atom_[m]);
    }
    if (quantities_.has_unwrapped_position_) {
      for (int d = 0; d < 3; ++d) {
        fprintf(fid_, fmt_.c_str(), cpu_unwrapped_position_[m + atom.number_of_atoms * d]);
      }
    }
    if (quantities_.has_virial_) {
      const int index[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
      for (int d = 0; d < 9; ++d) {
        fprintf(fid_, fmt_.c_str(), cpu_virial_per_atom_[m + atom.number_of_atoms * index[d]]);
      }
    }
    if (quantities_.has_group_) {
      for (const auto& group : groups) {
        fprintf(fid_, " %d", group.cpu_label[m]);
      }
    }
    fprintf(fid_, "\n");
  }
  if (separated_) {
    fclose(fid_);
  } else {
    fflush(fid_);
    if (split_frames_ > 0) {
      splitter_.frame_written();
    }
  }
}

void Dump_XYZ::post_run(const int, const double, Integrate&, Atom&, Box&)
{
  if (separated_ == 0 && fid_ != nullptr) {
    fclose(fid_);
    fid_ = nullptr;
  }
}
