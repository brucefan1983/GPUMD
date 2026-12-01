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

/*
Spin input implementation.

Major contributors:
  Chengbing Chen: Initial implementation.
*/

#include "integrate/ensemble_mttk.cuh"
#include "integrate/ensemble_nhc.cuh"
#include "integrator.cuh"
#include "model/atom.cuh"
#include "spin_ensemble.cuh"
#include "utilities/common.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

class Spin_Ensemble::Lattice_MTTK final : public Ensemble_MTTK
{
public:
  Lattice_MTTK(const std::vector<std::string>& tokens, const GPU_Vector<double>& pressure_virial)
    : Ensemble_MTTK(tokens), pressure_virial_(pressure_virial)
  {
  }

  double get_temperature_period() const { return t_period; }

private:
  const GPU_Vector<double>& pressure_virial_;

  void find_thermo(
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override
  {
    Ensemble::find_thermo(
      box.get_volume(),
      group,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      pressure_virial_,
      thermo);
  }
};

namespace
{
bool is_tspin_option(const char* value)
{
  return strcmp(value, "lattice") == 0 || strcmp(value, "mass_factor") == 0 ||
         strcmp(value, "seed") == 0;
}

bool is_langevin_spin_option(const char* value)
{
  return strcmp(value, "lattice") == 0 || strcmp(value, "alpha") == 0 ||
         strcmp(value, "damping") == 0 || strcmp(value, "mobility") == 0 ||
         strcmp(value, "gamma") == 0 || strcmp(value, "stemp") == 0 || strcmp(value, "seed") == 0 ||
         strcmp(value, "midpoint_tol") == 0 || strcmp(value, "midpoint_max_iter") == 0;
}

void print_spin_mass_factors(const Atom& atom, const std::vector<double>& mass_factor_by_type)
{
  for (std::size_t type = 0; type < mass_factor_by_type.size(); ++type) {
    for (int atom_index = 0; atom_index < atom.number_of_atoms; ++atom_index) {
      if (atom.cpu_type[atom_index] == static_cast<int>(type)) {
        printf(
          "    spin mass factor for %s is %g.\n",
          atom.cpu_atom_symbol[atom_index].c_str(),
          mass_factor_by_type[type]);
        break;
      }
    }
  }
}
} // namespace

bool Spin_Ensemble::supports(const std::string& name)
{
  for (const char* ensemble :
       {"nve_tspin",
        "nve_sib",
        "nve_glsd",
        "nvt_lan_tspin",
        "nvt_lan_sib",
        "nvt_lan_glsd",
        "nvt_tspin",
        "nvt_sib",
        "nvt_glsd",
        "npt_tspin",
        "npt_sib",
        "npt_glsd"})
    if (name == ensemble)
      return true;
  return false;
}

Spin_Ensemble::Spin_Ensemble(
  const std::vector<std::string>& tokens,
  const Atom& atom,
  const Box& box,
  const std::vector<Group>& group,
  Force& force)
  : force_(force)
{
  if (!atom.has_spin)
    PRINT_INPUT_ERROR("A spin ensemble requires NEP-spin and spin:R:3.");
  const auto& name = tokens[1];
  const bool nve = name.compare(0, 4, "nve_") == 0;
  const bool langevin = name.compare(0, 8, "nvt_lan_") == 0;
  const auto method = name.substr(name.rfind('_') + 1);
  use_spin_tspin = method == "tspin";
  use_spin_sib = method == "sib";
  use_spin_glsd = method == "glsd";
  const int num_param = tokens.size();
  std::vector<const char*> args;
  for (const auto& token : tokens)
    args.push_back(token.c_str());
  const char** param = args.data();
  spin_lattice_enabled = !nve || use_spin_tspin;
  spin_mass_factor_by_type.assign(atom.cpu_type_size.size(), 1.0);
  spin_seed = 12345;
  spin_sib_alpha = 0.0;
  spin_dynamics_gamma = 2.0 * 1000.0 / (HBAR * TIME_UNIT_CONVERSION);
  spin_dynamics_temperature = nve ? -1.0 : 0.0;
  spin_dynamics_seed = 12345;
  spin_glsd_damping = spin_glsd_mobility = 0.0;
  const bool npt = tokens[1] == "npt_tspin" || tokens[1] == "npt_sib" || tokens[1] == "npt_glsd";
  int spin_option_start = nve ? 2 : 5;
  if (npt) {
    spin_option_start = num_param;
    for (int i = 2; i < num_param; ++i) {
      if (use_spin_tspin ? is_tspin_option(param[i]) : is_langevin_spin_option(param[i])) {
        spin_option_start = i;
        break;
      }
    }
  }
  if (num_param < spin_option_start)
    PRINT_INPUT_ERROR("Missing spin ensemble parameters.");
  if (use_spin_tspin) {
    bool has_lattice = false;
    bool has_mass_factor = false;
    bool has_seed = false;
    int index = spin_option_start;
    while (index < num_param) {
      if (strcmp(param[index], "lattice") == 0) {
        if (index + 1 >= num_param) {
          PRINT_INPUT_ERROR("TSPIN lattice requires on or off.");
        }
        if (strcmp(param[1], "nvt_tspin") != 0) {
          PRINT_INPUT_ERROR("TSPIN lattice is only valid for nvt_tspin.");
        }
        if (has_lattice) {
          PRINT_INPUT_ERROR("TSPIN lattice cannot be repeated.");
        }
        has_lattice = true;
        if (strcmp(param[index + 1], "on") == 0) {
          spin_lattice_enabled = true;
        } else if (strcmp(param[index + 1], "off") == 0) {
          spin_lattice_enabled = false;
        } else {
          PRINT_INPUT_ERROR("TSPIN lattice should be on or off.");
        }
        index += 2;
      } else if (strcmp(param[index], "mass_factor") == 0) {
        if (has_mass_factor) {
          PRINT_INPUT_ERROR("TSPIN mass_factor cannot be repeated.");
        }
        has_mass_factor = true;
        if (index + 1 >= num_param) {
          PRINT_INPUT_ERROR("TSPIN mass_factor requires a value or element-value pairs.");
        }
        double common_factor = 0.0;
        if (is_valid_real(param[index + 1], &common_factor)) {
          if (!std::isfinite(common_factor) || common_factor <= 0.0) {
            PRINT_INPUT_ERROR("Scalar TSPIN mass_factor should be finite and > 0.");
          }
          std::fill(
            spin_mass_factor_by_type.begin(), spin_mass_factor_by_type.end(), common_factor);
          index += 2;
        } else {
          std::vector<int> configured(atom.cpu_type_size.size(), 0);
          ++index;
          while (index < num_param && !is_tspin_option(param[index])) {
            if (index + 1 >= num_param || is_tspin_option(param[index + 1])) {
              PRINT_INPUT_ERROR("Element-wise TSPIN mass_factor requires element-value pairs.");
            }
            int type = -1;
            for (int atom_index = 0; atom_index < atom.number_of_atoms; ++atom_index) {
              if (atom.cpu_atom_symbol[atom_index] == param[index]) {
                type = atom.cpu_type[atom_index];
                break;
              }
            }
            if (type < 0) {
              PRINT_INPUT_ERROR("Unknown element in TSPIN mass_factor.");
            }
            if (configured[type] != 0) {
              PRINT_INPUT_ERROR("Element in TSPIN mass_factor cannot be repeated.");
            }
            double factor = 0.0;
            if (
              !is_valid_real(param[index + 1], &factor) || !std::isfinite(factor) || factor < 0.0) {
              PRINT_INPUT_ERROR("Element-wise TSPIN mass_factor should be finite and >= 0.");
            }
            spin_mass_factor_by_type[type] = factor;
            configured[type] = 1;
            index += 2;
          }
          for (int atom_index = 0; atom_index < atom.number_of_atoms; ++atom_index) {
            if (configured[atom.cpu_type[atom_index]] == 0) {
              PRINT_INPUT_ERROR(
                "Element-wise TSPIN mass_factor must list every element in model.xyz.");
            }
          }
        }
      } else if (strcmp(param[index], "seed") == 0) {
        if (index + 1 >= num_param) {
          PRINT_INPUT_ERROR("TSPIN seed requires a value.");
        }
        if (has_seed) {
          PRINT_INPUT_ERROR("TSPIN seed cannot be repeated.");
        }
        has_seed = true;
        if (!is_valid_int(param[index + 1], &spin_seed) || spin_seed <= 0) {
          PRINT_INPUT_ERROR("TSPIN seed should be a positive integer.");
        }
        index += 2;
      } else {
        PRINT_INPUT_ERROR("Unknown TSPIN optional keyword.");
      }
    }
  }

  if (use_spin_sib || use_spin_glsd) {
    bool has_lattice = false;
    bool has_damping = false;
    bool has_alpha = false;
    bool has_gamma = false;
    bool has_spin_temperature = false;
    bool has_seed = false;
    bool has_midpoint_tol = false, has_midpoint_max_iter = false;
    int index = spin_option_start;
    while (index < num_param) {
      if (index + 1 >= num_param) {
        PRINT_INPUT_ERROR("SIB/GLSD optional keywords require a value.");
      }
      if (strcmp(param[index], "lattice") == 0) {
        if (npt || langevin || (nve && strcmp(param[index + 1], "on") != 0)) {
          PRINT_INPUT_ERROR(
            "Use lattice on for coupled NVE, or lattice on|off with nvt_sib/nvt_glsd.");
        }
        if (has_lattice) {
          PRINT_INPUT_ERROR("SIB/GLSD lattice cannot be repeated.");
        }
        has_lattice = true;
        if (strcmp(param[index + 1], "on") == 0) {
          spin_lattice_enabled = true;
        } else if (strcmp(param[index + 1], "off") == 0) {
          spin_lattice_enabled = false;
        } else {
          PRINT_INPUT_ERROR("SIB/GLSD lattice should be on or off.");
        }
      } else if (strcmp(param[index], "damping") == 0) {
        if (
          !use_spin_glsd || has_damping || !is_valid_real(param[index + 1], &spin_glsd_damping) ||
          !std::isfinite(spin_glsd_damping) || spin_glsd_damping < 0.0) {
          PRINT_INPUT_ERROR("GLSD requires finite dimensionless damping >= 0 exactly once; SIB "
                            "does not accept damping.");
        }
        has_damping = true;
      } else if (strcmp(param[index], "mobility") == 0) {
        PRINT_INPUT_ERROR(
          "mobility is not supported; GLSD uses dimensionless damping = hbar * gamma_s_prime.");
      } else if (strcmp(param[index], "midpoint_tol") == 0) {
        if (
          !use_spin_glsd || has_midpoint_tol ||
          !is_valid_real(param[index + 1], &spin_glsd_midpoint_tol) ||
          !std::isfinite(spin_glsd_midpoint_tol) || spin_glsd_midpoint_tol <= 0.0) {
          PRINT_INPUT_ERROR("GLSD midpoint_tol must be finite and > 0, and cannot be repeated.");
        }
        has_midpoint_tol = true;
      } else if (strcmp(param[index], "midpoint_max_iter") == 0) {
        if (
          !use_spin_glsd || has_midpoint_max_iter ||
          !is_valid_int(param[index + 1], &spin_glsd_midpoint_max_iter) ||
          spin_glsd_midpoint_max_iter <= 0) {
          PRINT_INPUT_ERROR(
            "GLSD midpoint_max_iter must be a positive integer and cannot be repeated.");
        }
        has_midpoint_max_iter = true;
      } else if (strcmp(param[index], "alpha") == 0) {
        if (use_spin_glsd || has_alpha) {
          PRINT_INPUT_ERROR("alpha belongs only to SIB and cannot be repeated.");
        }
        has_alpha = true;
        if (
          !is_valid_real(param[index + 1], &spin_sib_alpha) || !std::isfinite(spin_sib_alpha) ||
          spin_sib_alpha < 0.0) {
          PRINT_INPUT_ERROR("SIB alpha should be finite and >= 0.");
        }
      } else if (strcmp(param[index], "gamma") == 0) {
        if (has_gamma) {
          PRINT_INPUT_ERROR("SIB/GLSD gamma cannot be repeated.");
        }
        has_gamma = true;
        if (
          !is_valid_real(param[index + 1], &spin_dynamics_gamma) ||
          !std::isfinite(spin_dynamics_gamma) || spin_dynamics_gamma <= 0.0) {
          PRINT_INPUT_ERROR("SIB/GLSD gamma should be finite and > 0.");
        }
      } else if (strcmp(param[index], "stemp") == 0) {
        if (has_spin_temperature) {
          PRINT_INPUT_ERROR("SIB/GLSD stemp cannot be repeated.");
        }
        has_spin_temperature = true;
        if (
          !is_valid_real(param[index + 1], &spin_dynamics_temperature) ||
          !std::isfinite(spin_dynamics_temperature) ||
          (spin_dynamics_temperature < 0.0 && spin_dynamics_temperature != -1.0)) {
          PRINT_INPUT_ERROR("SIB/GLSD stemp should be -1, 0, or a positive temperature.");
        }
      } else if (strcmp(param[index], "seed") == 0) {
        if (has_seed) {
          PRINT_INPUT_ERROR("SIB/GLSD seed cannot be repeated.");
        }
        has_seed = true;
        if (!is_valid_int(param[index + 1], &spin_dynamics_seed) || spin_dynamics_seed <= 0) {
          PRINT_INPUT_ERROR("SIB/GLSD seed should be a positive integer.");
        }
      } else {
        PRINT_INPUT_ERROR("Unknown SIB/GLSD optional keyword.");
      }
      index += 2;
    }
    if (use_spin_glsd) {
      if (!has_damping)
        PRINT_INPUT_ERROR("GLSD requires explicit dimensionless damping.");
      // gamma = g_L / hbar, eta = hbar * gamma_s_prime, hence lambda = eta * gamma^2 * hbar.
      // Convert after parsing all options so keyword order cannot affect the model.
      const double hbar_ps = HBAR * TIME_UNIT_CONVERSION / 1000.0;
      spin_glsd_mobility =
        spin_glsd_damping * spin_dynamics_gamma * (spin_dynamics_gamma * hbar_ps);
      if (
        !std::isfinite(spin_glsd_mobility) ||
        (spin_glsd_damping > 0.0 && spin_glsd_mobility == 0.0)) {
        PRINT_INPUT_ERROR(
          "GLSD damping/gamma conversion exceeds the representable mobility range.");
      }
    }
    if (
      nve && spin_lattice_enabled &&
      (spin_sib_alpha != 0.0 || spin_glsd_damping != 0.0 || spin_dynamics_temperature != -1.0))
      PRINT_INPUT_ERROR("Coupled NVE requires zero spin damping and stemp -1.");
    if (nve && spin_dynamics_temperature == 0.0) {
      PRINT_INPUT_ERROR("SIB/GLSD stemp 0 requires a temperature-controlled ensemble; use stemp -1 "
                        "or a positive temperature with nve_sib/nve_glsd.");
    }
  }

  std::vector<std::string> lattice(tokens.begin(), tokens.begin() + spin_option_start);
  if (npt) {
    lattice[1] = "npt_mttk";
    auto mttk = std::make_unique<Lattice_MTTK>(lattice, pressure_virial_);
    temperature1 = mttk->t_start;
    temperature2 = mttk->t_stop;
    temperature = temperature1;
    temperature_coupling = mttk->get_temperature_period();
    type = EnsembleType::MTTK;
    lattice_ = std::move(mttk);
  } else if (langevin) {
    type = EnsembleType::NVT_LAN;
    temperature1 = get_double_from_token(tokens[2], __FILE__, __LINE__);
    temperature2 = get_double_from_token(tokens[3], __FILE__, __LINE__);
    temperature_coupling = get_double_from_token(tokens[4], __FILE__, __LINE__);
    if (
      !std::isfinite(temperature1) || temperature1 < 0.0 || !std::isfinite(temperature2) ||
      temperature2 < 0.0 || !std::isfinite(temperature_coupling) || temperature_coupling < 1.0)
      PRINT_INPUT_ERROR("Spin Langevin requires finite temperatures >= 0 and coupling >= 1 step.");
    temperature = temperature1;
    printf(
      "Coupled Langevin lattice: %g to %g K, coupling %g steps.\n",
      temperature1,
      temperature2,
      temperature_coupling);
  } else if (nve) {
    if (spin_lattice_enabled)
      printf("Coupled NVE spin and lattice dynamics.\n");
    temperature = temperature1 = temperature2 = 0.0;
    type = EnsembleType::NVE;
    lattice_.reset();
  } else {
    lattice[1] = "nvt_nhc";
    auto nhc = std::make_unique<Ensemble_NHC>(lattice, group);
    temperature1 = nhc->get_temperature1();
    temperature2 = nhc->get_temperature2();
    temperature = temperature1;
    temperature_coupling = get_double_from_token(tokens[4], __FILE__, __LINE__);
    type = EnsembleType::NVT_NHC;
    if (spin_lattice_enabled)
      lattice_ = std::move(nhc);
    else
      lattice_.reset();
  }
  if (use_spin_tspin) {
    printf("Integrate spins with TSPIN.\n");
    print_spin_mass_factors(atom, spin_mass_factor_by_type);
  } else {
    if (use_spin_glsd) {
      printf("Integrate variable-magnitude spins with Ma-Dudarev GLSD (implicit midpoint).\n");
      printf(
        "    midpoint_tol = %.17g, midpoint_max_iter = %d.\n",
        spin_glsd_midpoint_tol,
        spin_glsd_midpoint_max_iter);
      printf("    damping = %.17g (dimensionless hbar * gamma_s_prime).\n", spin_glsd_damping);
      printf(
        "    converted mobility = %.17g muB^2/(eV ps); Cartesian Boltzmann measure.\n",
        spin_glsd_mobility);
    } else {
      printf("Integrate spins with the semi-implicit B (SIB) method.\n");
      printf("    alpha = %g.\n", spin_sib_alpha);
    }
    printf(
      "    gamma = %g (eV ps)^-1, stemp = %g K, seed = %d.\n",
      spin_dynamics_gamma,
      spin_dynamics_temperature,
      spin_dynamics_seed);
  }
}
