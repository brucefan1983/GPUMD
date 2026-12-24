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
The driver class for the various MC ensembles.

Major contributors:
  Zheyong Fan: Initial implementation.
  Paul Erhart: Corrected species counts when restarting Monte Carlo.
------------------------------------------------------------------------------*/

#include "mc.cuh"
#include "mc_ensemble_canonical.cuh"
#include "mc_ensemble_sgc.cuh"
#include "model/atom.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_io/nep_file.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>

MC::MC(
  const std::vector<std::string>& tokens,
  std::vector<Group>& group,
  Atom& atom,
  const std::string& potential_file_name)
{
  apply_every_step(0, Update::BeforeForce);
  action_name = "mc";
  parse_mc(tokens, group, atom, potential_file_name);
}

void MC::pre_force(
  const int number_of_steps,
  const int step,
  const double,
  Integrate&,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force&)
{
  if ((step + 1) % num_steps_md_ == 0) {
    const double temperature =
      temperature_initial_ + step * (temperature_final_ - temperature_initial_) / number_of_steps;
    mc_ensemble->compute(step + 1, temperature, atom, box, group, grouping_method_, group_id_);
  }
}

void MC::parse_group(
  const std::vector<std::string>& tokens, std::vector<Group>& groups, int num_param_before_group)
{
  if (tokens[num_param_before_group] != "group") {
    PRINT_INPUT_ERROR("invalid option for mc.\n");
  }
  if (!is_valid_int(tokens[num_param_before_group + 1], &grouping_method_)) {
    PRINT_INPUT_ERROR("grouping method of MCMD should be an integer.\n");
  }
  if (grouping_method_ < 0) {
    PRINT_INPUT_ERROR("grouping method of MCMD should >= 0.\n");
  }
  if (static_cast<size_t>(grouping_method_) >= groups.size()) {
    PRINT_INPUT_ERROR("Grouping method should < number of grouping methods.");
  }
  if (!is_valid_int(tokens[num_param_before_group + 2], &group_id_)) {
    PRINT_INPUT_ERROR("group ID of MCMD should be an integer.\n");
  }
  if (group_id_ < 0) {
    PRINT_INPUT_ERROR("group ID of MCMD should >= 0.\n");
  }
  if (group_id_ >= groups[grouping_method_].number) {
    PRINT_INPUT_ERROR("Group ID should < number of groups.");
  }
}

void MC::check_species_canonical(std::vector<Group>& groups, Atom& atom)
{
  bool has_multi_types = false;
  int type0 = 0;

  if (grouping_method_ < 0) {
    for (int n = 0; n < atom.number_of_atoms; ++n) {
      if (n == 0) {
        type0 = atom.cpu_type[n];
      } else {
        if (atom.cpu_type[n] != type0) {
          has_multi_types = true;
          break;
        }
      }
    }
  } else {
    for (int k = 0; k < groups[grouping_method_].cpu_size[group_id_]; ++k) {
      int n =
        groups[grouping_method_].cpu_contents[groups[grouping_method_].cpu_size_sum[group_id_] + k];
      if (k == 0) {
        type0 = atom.cpu_type[n];
      } else {
        if (atom.cpu_type[n] != type0) {
          has_multi_types = true;
          break;
        }
      }
    }
  }

  if (!has_multi_types) {
    PRINT_INPUT_ERROR("Must have more than one atom type for canonical MCMD.");
  }
}

void MC::check_species_sgc(std::vector<Group>& groups, Atom& atom)
{
  for (size_t s = 0; s < species_.size(); ++s) {
    types_[s] = atom.get_type(species_[s]);
    if (types_[s] < 0) {
      PRINT_INPUT_ERROR("There are listed species not allowed in the NEP model.");
    }
    if (std::find(types_.begin(), types_.begin() + s, types_[s]) != types_.begin() + s) {
      PRINT_INPUT_ERROR("SGC/VCSGC species must be distinct.");
    }
  }

  if (grouping_method_ < 0) {
    for (size_t s = 0; s < species_.size(); ++s) {
      num_atoms_species_[s] = atom.cpu_type_size[types_[s]];
    }
  } else {
    for (size_t s = 0; s < species_.size(); ++s) {
      for (int k = 0; k < groups[grouping_method_].cpu_size[group_id_]; ++k) {
        int n = groups[grouping_method_]
                  .cpu_contents[groups[grouping_method_].cpu_size_sum[group_id_] + k];
        if (atom.cpu_type[n] == types_[s]) {
          ++num_atoms_species_[s];
        }
      }
    }
  }

  printf("    the initial system or specified group has:\n");
  bool has_at_least_one_species = false;
  for (size_t s = 0; s < species_.size(); ++s) {
    printf("        %d %s atoms.\n", num_atoms_species_[s], species_[s].c_str());
    if (num_atoms_species_[s] > 0) {
      has_at_least_one_species = true;
    }
  }

  if (!has_at_least_one_species) {
    PRINT_INPUT_ERROR(
      "Must have at least one listed species in the initial model system or specified group.");
  }
}

void MC::parse_mc(
  const std::vector<std::string>& tokens,
  std::vector<Group>& groups,
  Atom& atom,
  const std::string& potential_file_name)
{
  const int num_param = tokens.size();
  if (num_param < 6) {
    PRINT_INPUT_ERROR("mc should have at least 5 parameters.\n");
  }

  int mc_ensemble_type = 0;
  if (tokens[1] == "canonical") {
    printf("Perform canonical MCMD:\n");
    mc_ensemble_type = 0;
  } else if (tokens[1] == "sgc") {
    printf("Perform SGC MCMD:\n");
    mc_ensemble_type = 1;
  } else if (tokens[1] == "vcsgc") {
    printf("Perform VCSGC MCMD:\n");
    mc_ensemble_type = 2;
  } else {
    PRINT_INPUT_ERROR("invalid MC ensemble for MCMD.\n");
  }

  if (!is_valid_int(tokens[2], &num_steps_md_)) {
    PRINT_INPUT_ERROR("number of MD steps for MCMD should be an integer.\n");
  }
  if (num_steps_md_ <= 0) {
    PRINT_INPUT_ERROR("number of MD steps for MCMD should be positive.\n");
  }

  if (!is_valid_int(tokens[3], &num_steps_mc_)) {
    PRINT_INPUT_ERROR("number of MC steps for MCMD should be an integer.\n");
  }
  if (num_steps_mc_ <= 0) {
    PRINT_INPUT_ERROR("number of MC steps for MCMD should be positive.\n");
  }

  printf("    after every %d MD steps, do %d MC trials.\n", num_steps_md_, num_steps_mc_);

  if (!is_valid_real(tokens[4], &temperature_initial_)) {
    PRINT_INPUT_ERROR("initial temperature for MCMD should be a number.\n");
  }
  if (temperature_initial_ <= 0) {
    PRINT_INPUT_ERROR("initial temperature for MCMD should be positive.\n");
  }

  if (!is_valid_real(tokens[5], &temperature_final_)) {
    PRINT_INPUT_ERROR("final temperature for MCMD should be a number.\n");
  }
  if (temperature_final_ <= 0) {
    PRINT_INPUT_ERROR("final temperature for MCMD should be positive.\n");
  }

  printf(
    "    with an initial temperature of %g K and a final temperature of %g K.\n",
    temperature_initial_,
    temperature_final_);

  if (mc_ensemble_type == 1 || mc_ensemble_type == 2) {
    if (num_param < 7) {
      PRINT_INPUT_ERROR("reading error for num_types in SGC/VCSGC MCMD.\n");
    }
    if (!is_valid_int(tokens[6], &num_types_mc_)) {
      PRINT_INPUT_ERROR("number of types in SGC/VCSGC MC trials should be an integer.\n");
    }
    if (num_types_mc_ < 2 || num_types_mc_ > 4) {
      PRINT_INPUT_ERROR("number of types in SGC/VCSGC MC trials should be 2 to 4.\n");
    }
    printf("    number of species involved in SGC/VCSGC = %d.\n", num_types_mc_);

    if (num_param < (7 + num_types_mc_ * 2)) {
      PRINT_INPUT_ERROR("not enough (species, mu) or (species, phi) inputs.\n");
    }

    species_.resize(num_types_mc_);
    mu_or_phi_.resize(num_types_mc_);
    for (int n = 0; n < num_types_mc_; ++n) {
      species_[n] = tokens[7 + n * 2];
      if (!is_valid_real(tokens[7 + n * 2 + 1], &mu_or_phi_[n])) {
        PRINT_INPUT_ERROR("mu or phi should be a number.\n");
      }
      printf("        species = %s, mu/phi= %g\n", species_[n].c_str(), mu_or_phi_[n]);
    }
  }

  if (mc_ensemble_type == 2) {
    if (num_param < 7 + num_types_mc_ * 2 + 1) {
      PRINT_INPUT_ERROR("Should have kappa for VCSGC.\n");
    }
    if (!is_valid_real(tokens[7 + num_types_mc_ * 2], &kappa_)) {
      PRINT_INPUT_ERROR("kappa should be a number.\n");
    }
    if (kappa_ < 0) {
      PRINT_INPUT_ERROR("kappa should be positive.\n");
    }
    printf("    kappa = %g\n", kappa_);
  }

  int num_param_before_group = 6;
  if (mc_ensemble_type == 1) {
    num_param_before_group = 7 + num_types_mc_ * 2;
  } else if (mc_ensemble_type == 2) {
    num_param_before_group = 8 + num_types_mc_ * 2;
  }

  if (num_param > num_param_before_group) {
    if (num_param != num_param_before_group + 3) {
      PRINT_INPUT_ERROR("reading error grouping method.\n");
    }
    parse_group(tokens, groups, num_param_before_group);
    printf("    only for atoms in group %d of grouping method %d.\n", group_id_, grouping_method_);
  }

  const auto header = get_potential_header(potential_file_name);
  if (!NEP_File::is_nep_header(header.front())) {
    PRINT_INPUT_ERROR("MCMD only supports NEP models.");
  }
  if (!std::equal(
        header.begin() + 2, header.end(), atom.type_symbols.begin(), atom.type_symbols.end())) {
    PRINT_INPUT_ERROR("The MC potential type mapping does not match the atom type mapping.");
  }

  types_.resize(num_types_mc_);
  num_atoms_species_.assign(num_types_mc_, 0);
  if (mc_ensemble_type == 0) {
    check_species_canonical(groups, atom);
    mc_ensemble.reset(new MC_Ensemble_Canonical(tokens, num_steps_mc_, potential_file_name));
  } else {
    check_species_sgc(groups, atom);
    mc_ensemble.reset(new MC_Ensemble_SGC(
      tokens,
      num_steps_mc_,
      mc_ensemble_type == 2,
      types_,
      num_atoms_species_,
      mu_or_phi_,
      kappa_,
      potential_file_name));
  }
}
