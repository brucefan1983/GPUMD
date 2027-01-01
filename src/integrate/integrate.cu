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
  Wenhao Luo: Selectable grouping methods for fixed and moving atom groups.
  Paul Erhart: Corrected kinetic-energy reporting and single-precision box updates.
------------------------------------------------------------------------------*/

#include "integrate.cuh"
#include "integrate/ensemble/ensemble_bao.cuh"
#include "integrate/ensemble/ensemble_bdp.cuh"
#include "integrate/ensemble/ensemble_ber.cuh"
#include "integrate/ensemble/ensemble_heat_hybrid.cuh"
#include "integrate/ensemble/ensemble_lan.cuh"
#include "integrate/ensemble/ensemble_mttk.cuh"
#include "integrate/ensemble/ensemble_nhc.cuh"
#include "integrate/ensemble/ensemble_npt_scr.cuh"
#include "integrate/ensemble/ensemble_nve.cuh"
#include "integrate/ensemble/ensemble_ttm.cuh"
#include "integrate/pimd/ensemble_pimd.cuh"
#include "integrate/qtb/ensemble_npt_qtb.cuh"
#include "integrate/qtb/ensemble_qtb.cuh"
#include "integrate/shock/ensemble_msst.cuh"
#include "integrate/shock/ensemble_nphug.cuh"
#include "integrate/ti/ensemble_ti.cuh"
#include "integrate/ti/ensemble_ti_as.cuh"
#include "integrate/ti/ensemble_ti_liquid.cuh"
#include "integrate/ti/ensemble_ti_nep.cuh"
#include "integrate/ti/ensemble_ti_rs.cuh"
#include "integrate/ti/ensemble_ti_spring.cuh"
#include "integrate/wall/ensemble_wall.cuh"
#include "model/atom.cuh"
#include "spin/spin_ensemble.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstring>
#include <utility>

bool Integrate::has_ensemble() const { return ensemble_ != nullptr; }

EnsembleType Integrate::get_type() const { return type_; }

int Integrate::get_fixed_group() const { return fixed_group_; }

int Integrate::get_fixed_mask() const { return fixed_mask_; }

Fixed_Components Integrate::fixed_components(const std::vector<Group>& group) const
{
  return ensemble_->fixed_components(group);
}

Fixed_Components Integrate::cpu_fixed_components(const std::vector<Group>& group) const
{
  return ensemble_->cpu_fixed_components(group);
}

int Integrate::get_move_group() const { return move_group_; }

double Integrate::get_move_speed(const std::vector<Group>& group) const
{
  if (move_group_ < 0 || !group[move_grouping_method_].cpu_size[move_group_])
    return 0.0;
  const double* v = move_velocity_;
  return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

int Integrate::get_fixed_grouping_method() const { return fixed_grouping_method_; }

double Integrate::get_temperature1() const { return temperature1_; }

double Integrate::get_temperature2() const { return temperature2_; }

bool Integrate::has_reference_temperature() const { return has_reference_temperature_; }

double Integrate::get_target_temperature_of_step() const { return ensemble_->temperature; }

int Integrate::get_temperature_dof(const int number_of_atoms, const std::vector<Group>& group) const
{
  return ensemble_->get_temperature_dof(number_of_atoms, group);
}

int Integrate::get_num_target_pressure_components() const
{
  return num_target_pressure_components_;
}

int Integrate::get_number_of_beads() const { return number_of_beads_; }

const double* Integrate::read_energy_transferred(Atom& atom)
{
  return ensemble_->read_energy_transferred(atom);
}

const std::vector<double>& Integrate::get_energy_transferred_n() const
{
  return ensemble_->energy_transferred_n;
}

const double* Integrate::read_thermo(GPU_Vector<double>& thermo, int count, int offset)
{
  if (count < 1 || count > 8 || offset < 0 || offset > 8 - count)
    PRINT_INPUT_ERROR("Invalid thermodynamic sample range.");
  return ensemble_->read_thermo(thermo, count, offset);
}

void Integrate::find_thermo(
  const double volume,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<double>& velocity_per_atom,
  const GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& thermo)
{
  ensemble_->find_thermo(
    volume, group, mass, potential_per_atom, velocity_per_atom, virial_per_atom, thermo);
}

void Integrate::set_deform(
  int new_deform_x,
  int new_deform_y,
  int new_deform_z,
  int new_deform_xy,
  int new_deform_xz,
  int new_deform_yz)
{
  deform_x_ = new_deform_x;
  deform_y_ = new_deform_y;
  deform_z_ = new_deform_z;
  deform_xy_ = new_deform_xy;
  deform_xz_ = new_deform_xz;
  deform_yz_ = new_deform_yz;
}

static __global__ void gpu_project_velocity(int n, Fixed_Components fixed, double* v)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int mask = fixed(i);
    if (mask & 1)
      v[i] = 0.0;
    if (mask & 2)
      v[i + n] = 0.0;
    if (mask & 4)
      v[i + 2 * n] = 0.0;
  }
}

void Integrate::project_velocity(Atom& atom, const std::vector<Group>& group) const
{
  if (fixed_group_ < 0)
    return;
  for (auto local_atoms : make_atom_range(atom)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_project_velocity<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      n, fixed_components(local_atoms.groups(group)), local_atoms.atom.velocity_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Integrate::initialize(double time_step, Atom& atom, Box& box, const std::vector<Group>& group)
{
  if (!lattice_enabled()) {
    if (move_group_ >= 0)
      PRINT_INPUT_ERROR("move requires lattice dynamics.");
    fixed_group_ = -1;
  }
  if (is_pimd(type_) && fixed_group_ >= 0) {
    PRINT_INPUT_ERROR("fix is incompatible with PIMD, RPMD, and TRPMD within a run.");
  }
  if (fixed_group_ >= 0 && (type_ == EnsembleType::NVT_LAN || type_ == EnsembleType::NVT_BAO)) {
    PRINT_INPUT_ERROR("fix is incompatible with nvt_lan and nvt_bao within a run.");
  }
  if (fixed_group_ >= 0) {
    if (
      type_ == EnsembleType::WALL_PISTON || type_ == EnsembleType::WALL_MIRROR ||
      type_ == EnsembleType::WALL_HARMONIC || type_ == EnsembleType::MSST ||
      type_ == EnsembleType::NVT_QTB || type_ == EnsembleType::NPT_QTB ||
      type_ == EnsembleType::TI || type_ == EnsembleType::TI_SPRING ||
      type_ == EnsembleType::TI_LIQUID || type_ == EnsembleType::TI_NEP)
      PRINT_INPUT_ERROR("fix is incompatible with this ensemble.");
    if (
      fixed_mask_ != 7 && (type_ == EnsembleType::TI_AS || type_ == EnsembleType::TI_RS ||
                           type_ == EnsembleType::NPHUG))
      PRINT_INPUT_ERROR("This ensemble only supports fixing all three directions.");
  }
  if (move_group_ >= 0) {
    if (fixed_group_ < 0) {
      PRINT_INPUT_ERROR("It is not allowed to have moving group but no fixed group.");
    }
    if (fixed_grouping_method_ != move_grouping_method_) {
      PRINT_INPUT_ERROR("The fixed and moving groups must use the same grouping method.");
    }
    if (move_group_ == fixed_group_) {
      PRINT_INPUT_ERROR("The fixed and moving groups cannot be the same.");
    }
    if (
      type_ != EnsembleType::NVT_BER && type_ != EnsembleType::NVT_NHC &&
      type_ != EnsembleType::NVT_BDP && type_ != EnsembleType::HEAT_LAN) {
      PRINT_INPUT_ERROR(
        "It is only allowed to use nvt_ber, nvt_nhc, nvt_bdp, or heat_lan with a moving group.");
    }
  }

  Ensemble& ensemble = *ensemble_;
  ensemble.fixed_group = fixed_group_;
  ensemble.fixed_mask = fixed_mask_;
  ensemble.fixed_grouping_method = fixed_grouping_method_;
  ensemble.move_group = move_group_;
  if (move_group_ >= 0) {
    for (int i = 0; i < 3; ++i) {
      ensemble.move_velocity[i] = move_velocity_[i];
    }
  }
  ensemble.deform_x = deform_x_;
  ensemble.deform_y = deform_y_;
  ensemble.deform_z = deform_z_;
  ensemble.deform_xy = deform_xy_;
  ensemble.deform_xz = deform_xz_;
  ensemble.deform_yz = deform_yz_;
  if (
    fixed_group_ >= 0 && type_ != EnsembleType::NVE &&
    get_temperature_dof(atom.number_of_atoms, group) <= 0)
    PRINT_INPUT_ERROR("This ensemble requires at least one free degree of freedom.");
  project_velocity(atom, group);
  ensemble.initialize_run(time_step, atom, box, group);
}

void Integrate::finalize(const Atom& atom, const Box& box)
{
  if (has_ensemble()) {
    ensemble_->finalize_run(atom, box);
  }
  ensemble_.reset();
  type_ = EnsembleType::UNKNOWN;
  fixed_group_ = -1;
  fixed_mask_ = 7;
  move_group_ = -1;
  fixed_grouping_method_ = 0;
  move_grouping_method_ = 0;
  deform_x_ = 0;
  deform_y_ = 0;
  deform_z_ = 0;
  deform_xy_ = 0;
  deform_xz_ = 0;
  deform_yz_ = 0;
}

void Integrate::set_target_temperature(int step, int number_of_steps)
{
  const double step_over_number_of_steps = double(step) / number_of_steps;
  if (type_ == EnsembleType::NVE || type_ == EnsembleType::RPMD || type_ == EnsembleType::TRPMD) {
    ensemble_->temperature = temperature2_;
  } else if (is_standard_nvt(type_) || is_standard_npt(type_) || type_ == EnsembleType::PIMD) {
    ensemble_->temperature =
      temperature1_ + (temperature2_ - temperature1_) * step_over_number_of_steps;
  }
}

void Integrate::compute1(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  Ensemble& ensemble = *ensemble_;
  set_target_temperature(step, number_of_steps);

  ensemble.invalidate_thermo();
  ensemble.full_thermo = false;
  if (step == 0) {
    ensemble.initialize_before_first_step(time_step, number_of_steps, group, box, atom, thermo);
  }

  if (atom.partitions)
    atom.partitions->prepare_thermo();
  ensemble.compute1(time_step, step, number_of_steps, group, box, atom, thermo);
}

void Integrate::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force,
  bool sample_thermo)
{
  Ensemble& ensemble = *ensemble_;
  set_target_temperature(step, number_of_steps);

  const bool last_step = step + 1 == number_of_steps;
  if (atom.partitions)
    atom.partitions->prepare_thermo(last_step, sample_thermo);
  ensemble.full_thermo = sample_thermo || last_step;

  ensemble.compute2(time_step, step, number_of_steps, group, box, atom, thermo, force);
  if (thermo_after_step_ && ensemble.full_thermo) {
    ensemble.find_thermo(box.get_volume(), group, atom, thermo);
  }
}

namespace
{
using Mode = MultiGPU::Integration;
struct Ensemble_Entry {
  const char* name;
  EnsembleType type;
  Mode mode = Mode::Single;
  enum Option { Scale = 1, Mirror = 2, ThermoAfterStep = 4, EnsembleTemperature = 8 };
  unsigned options = 0;

  bool has(Option option) const { return (options & option) != 0; }

  template <class T>
  std::unique_ptr<Ensemble>
  with_temperatures(std::unique_ptr<T> ensemble, double& initial, double& final) const
  {
    if (!has(EnsembleTemperature)) {
      initial = ensemble->get_temperature1();
      final = ensemble->get_temperature2();
    }
    return ensemble;
  }
};

Ensemble_Entry find_ensemble(const std::string& name)
{
  using Entry = Ensemble_Entry;
  constexpr unsigned heat = Entry::ThermoAfterStep | Entry::EnsembleTemperature;
  static const Entry entries[] = {
    {"nve", EnsembleType::NVE, Mode::Streams, Entry::ThermoAfterStep},
    {"nvt_ber", EnsembleType::NVT_BER, Mode::ScaleAfterThermo},
    {"nvt_bdp", EnsembleType::NVT_BDP, Mode::ScaleAfterThermo},
    {"nvt_nhc", EnsembleType::NVT_NHC, Mode::ScaleAfterThermo},
    {"nvt_lan", EnsembleType::NVT_LAN, Mode::Streams, Entry::ThermoAfterStep},
    {"nvt_bao", EnsembleType::NVT_BAO, Mode::Streams, Entry::ThermoAfterStep},
    {"npt_ber", EnsembleType::NPT_BER, Mode::ScaleAfterThermo, Entry::Scale},
    {"npt_scr", EnsembleType::NPT_SCR, Mode::ScaleAfterThermo, Entry::Scale},
    {"nvt_mttk", EnsembleType::MTTK, Mode::Streams},
    {"npt_mttk", EnsembleType::MTTK, Mode::Streams},
    {"nph_mttk", EnsembleType::MTTK, Mode::Streams},
    {"heat_lan", EnsembleType::HEAT_LAN, Mode::Streams, heat},
    {"heat_bdp", EnsembleType::HEAT_BDP, Mode::Streams, heat},
    {"heat_nhc", EnsembleType::HEAT_NHC, Mode::Streams, heat},
    {"heat_nhc_power", EnsembleType::HEAT_NHC_POWER, Mode::Streams, heat},
    {"heat_hybrid", EnsembleType::HEAT_HYBRID, Mode::Streams, heat},
    {"msst", EnsembleType::MSST, Mode::Synchronized},
    {"nphug", EnsembleType::NPHUG, Mode::Synchronized},
    {"wall_piston", EnsembleType::WALL_PISTON, Mode::Streams, Entry::ThermoAfterStep},
    {"wall_harmonic", EnsembleType::WALL_HARMONIC, Mode::Streams, Entry::ThermoAfterStep},
    {"wall_mirror",
     EnsembleType::WALL_MIRROR,
     Mode::Streams,
     Entry::ThermoAfterStep | Entry::Mirror},
    {"ti", EnsembleType::TI, Mode::Synchronized, Entry::EnsembleTemperature},
    {"ti_spring", EnsembleType::TI_SPRING, Mode::Synchronized, Entry::EnsembleTemperature},
    {"ti_as", EnsembleType::TI_AS, Mode::Synchronized},
    {"ti_rs", EnsembleType::TI_RS, Mode::Synchronized},
    {"ti_liquid", EnsembleType::TI_LIQUID, Mode::Single, Entry::EnsembleTemperature},
    {"ti_nep", EnsembleType::TI_NEP, Mode::Single, Entry::EnsembleTemperature},
    {"nvt_qtb", EnsembleType::NVT_QTB, Mode::Synchronized},
    {"npt_qtb", EnsembleType::NPT_QTB, Mode::Synchronized},
    {"ttm", EnsembleType::TTM, Mode::Synchronized},
    {"heat_ttm", EnsembleType::HEAT_TTM, Mode::Synchronized, Entry::EnsembleTemperature},
  };
  for (const auto& entry : entries)
    if (name == entry.name)
      return entry;
  return {nullptr, EnsembleType::UNKNOWN};
}
}

EnsembleType parse_ensemble_type(const std::string& name) { return find_ensemble(name).type; }

bool MultiGPU::supports_ensemble(const std::string& name, bool& scale, bool& mirror)
{
  const auto entry = find_ensemble(name);
  scale = entry.has(Ensemble_Entry::Scale);
  mirror = entry.has(Ensemble_Entry::Mirror);
  return entry.type == EnsembleType::UNKNOWN ? Spin_Ensemble::supports(name)
                                             : entry.mode != Integration::Single;
}

void Integrate::parse_ensemble(
  const std::vector<std::string>& tokens,
  const Atom& atom,
  const Box& box,
  const std::vector<Group>& group,
  const RunInput& run_input)
{
  if (tokens.size() < 2) {
    PRINT_INPUT_ERROR("Keyword 'ensemble' requires an ensemble type.");
  }

  if (has_ensemble()) {
    PRINT_INPUT_ERROR("Only one ensemble can be specified before each run.");
  }

  temperature1_ = temperature2_;

  const bool spin = Spin_Ensemble::supports(tokens[1]);
  const auto entry = find_ensemble(tokens[1]);
  const auto method = entry.type;
  type_ = method;
  if (method == EnsembleType::NVE) {
    ensemble_ = std::make_unique<Ensemble_NVE>(tokens);
  } else if (spin) {
    ensemble_ = entry.with_temperatures(
      std::make_unique<Spin_Ensemble>(tokens, atom, group), temperature1_, temperature2_);
    type_ = ensemble_->type;
  } else if (method == EnsembleType::NVT_BER || method == EnsembleType::NPT_BER) {
    auto ber = std::make_unique<Ensemble_BER>(tokens, box);
    type_ = ber->type;
    if (type_ == EnsembleType::NPT_BER)
      num_target_pressure_components_ = ber->get_num_target_pressure_components();
    ensemble_ = entry.with_temperatures(std::move(ber), temperature1_, temperature2_);
  } else if (
    method == EnsembleType::NVT_NHC || method == EnsembleType::HEAT_NHC ||
    method == EnsembleType::HEAT_NHC_POWER) {
    ensemble_ = entry.with_temperatures(
      std::make_unique<Ensemble_NHC>(tokens, group), temperature1_, temperature2_);
    type_ = ensemble_->type;
  } else if (method == EnsembleType::NVT_LAN || method == EnsembleType::HEAT_LAN) {
    ensemble_ = entry.with_temperatures(
      std::make_unique<Ensemble_LAN>(tokens, group), temperature1_, temperature2_);
    type_ = ensemble_->type;
  } else if (method == EnsembleType::NVT_BDP || method == EnsembleType::HEAT_BDP) {
    ensemble_ = entry.with_temperatures(
      std::make_unique<Ensemble_BDP>(tokens, group), temperature1_, temperature2_);
    type_ = ensemble_->type;
  } else if (method == EnsembleType::NVT_BAO) {
    ensemble_ =
      entry.with_temperatures(std::make_unique<Ensemble_BAO>(tokens), temperature1_, temperature2_);
    type_ = ensemble_->type;
  } else if (method == EnsembleType::NVT_QTB) {
    ensemble_ =
      entry.with_temperatures(std::make_unique<Ensemble_QTB>(tokens), temperature1_, temperature2_);
    type_ = ensemble_->type;
  } else if (method == EnsembleType::NPT_SCR) {
    auto scr = std::make_unique<Ensemble_NPT_SCR>(tokens, box);
    type_ = scr->type;
    num_target_pressure_components_ = scr->get_num_target_pressure_components();
    ensemble_ = entry.with_temperatures(std::move(scr), temperature1_, temperature2_);
  } else if (
    method == EnsembleType::MTTK || method == EnsembleType::NPT_QTB ||
    method == EnsembleType::TI_RS || method == EnsembleType::TI_AS) {
    std::unique_ptr<Ensemble_MTTK> mttk;
    if (method == EnsembleType::MTTK)
      mttk = std::make_unique<Ensemble_MTTK>(tokens);
    else if (method == EnsembleType::NPT_QTB)
      mttk = std::make_unique<Ensemble_NPT_QTB>(tokens);
    else if (method == EnsembleType::TI_RS)
      mttk = std::make_unique<Ensemble_TI_RS>(tokens);
    else
      mttk = std::make_unique<Ensemble_TI_AS>(tokens);
    temperature1_ = mttk->t_start;
    temperature2_ = mttk->t_stop;
    ensemble_ = std::move(mttk);
  } else if (method == EnsembleType::HEAT_TTM || method == EnsembleType::TTM) {
    ensemble_ = std::make_unique<Ensemble_TTM>(tokens, atom, box, group);
    type_ = ensemble_->type;
    if (type_ == EnsembleType::TTM)
      temperature1_ = temperature2_ = 0.0;
  } else if (method == EnsembleType::HEAT_HYBRID) {
    ensemble_ = std::make_unique<Ensemble_Heat_Hybrid>(tokens, group);
    type_ = ensemble_->type;
  } else if (
    tokens[1] == "rpmd" || tokens[1] == "trpmd" || tokens[1] == "pimd" || tokens[1] == "pimd_scr") {
    auto ensemble_pimd = std::make_unique<Ensemble_PIMD>(tokens, box);
    type_ = ensemble_pimd->type;
    number_of_beads_ = ensemble_pimd->get_number_of_beads();
    if (type_ == EnsembleType::PIMD) {
      temperature1_ = ensemble_pimd->get_temperature1();
      temperature2_ = ensemble_pimd->get_temperature2();
      num_target_pressure_components_ = ensemble_pimd->get_num_target_pressure_components();
    }
    ensemble_ = std::move(ensemble_pimd);
  } else if (method == EnsembleType::MSST) {
    ensemble_ = std::make_unique<Ensemble_MSST>(tokens);
  } else if (method == EnsembleType::TI_SPRING) {
    ensemble_ = std::make_unique<Ensemble_TI_Spring>(tokens);
  } else if (
    method == EnsembleType::WALL_PISTON || method == EnsembleType::WALL_MIRROR ||
    method == EnsembleType::WALL_HARMONIC) {
    ensemble_ = std::make_unique<Ensemble_Wall>(type_, tokens);
  } else if (method == EnsembleType::NPHUG) {
    ensemble_ = std::make_unique<Ensemble_NPHug>(tokens);
  } else if (method == EnsembleType::TI) {
    ensemble_ = std::make_unique<Ensemble_TI>(tokens);
  } else if (method == EnsembleType::TI_LIQUID) {
    ensemble_ = std::make_unique<Ensemble_TI_Liquid>(tokens);
  } else if (method == EnsembleType::TI_NEP) {
    ensemble_ = std::make_unique<Ensemble_TI_Nep>(tokens, atom, run_input);
  } else {
    PRINT_INPUT_ERROR("Invalid ensemble type.");
  }

  const auto mode = spin ? Mode::Synchronized : entry.mode;
  if (atom.partitions)
    atom.partitions->configure_integration(mode);
  thermo_after_step_ = entry.has(Ensemble_Entry::ThermoAfterStep);
  if (entry.has(Ensemble_Entry::EnsembleTemperature)) {
    temperature1_ = temperature2_ = ensemble_->temperature;
  }
  ensemble_->temperature = temperature1_;

  if (type_ != EnsembleType::NVE && type_ != EnsembleType::RPMD && type_ != EnsembleType::TRPMD) {
    has_reference_temperature_ =
      (is_standard_nvt(type_) || is_standard_npt(type_) || type_ == EnsembleType::NPT_QTB ||
       type_ == EnsembleType::PIMD || tokens[1] == "nvt_mttk" || tokens[1] == "npt_mttk" || spin) &&
      std::isfinite(temperature2_) && temperature2_ > 0.0;
  }
}

void Integrate::parse_fix(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const char* axes[] = {"", "x", "y", "xy", "z", "xz", "yz", "xyz"};
  int num_param = tokens.size();
  fixed_mask_ = 7;
  if (num_param >= 3) {
    int id;
    if (num_param == 4 || !is_valid_int(tokens.back(), &id)) {
      fixed_mask_ = 1;
      while (fixed_mask_ <= 7 && tokens.back() != axes[fixed_mask_])
        ++fixed_mask_;
      if (fixed_mask_ > 7)
        PRINT_INPUT_ERROR("Fixed directions must be x, y, z, xy, xz, yz or xyz.");
      --num_param;
    }
  }
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("Expected fix [grouping_method] group_id [axes].");
  }

  if (group.size() < 1) {
    PRINT_INPUT_ERROR("Cannot use 'fix' without grouping method.");
  }

  if (num_param == 3) {
    if (!is_valid_int(tokens[1], &fixed_grouping_method_)) {
      PRINT_INPUT_ERROR("Grouping method for 'fix' should be an integer.");
    }
    if (fixed_grouping_method_ < 0) {
      PRINT_INPUT_ERROR("Grouping method for 'fix' should >= 0.");
    }
    if (static_cast<size_t>(fixed_grouping_method_) >= group.size()) {
      PRINT_INPUT_ERROR("Grouping method for 'fix' should < number of grouping methods.");
    }
    if (!is_valid_int(tokens[2], &fixed_group_)) {
      PRINT_INPUT_ERROR("Fixed group ID should be an integer.");
    }
  } else {
    fixed_grouping_method_ = 0;
    if (!is_valid_int(tokens[1], &fixed_group_)) {
      PRINT_INPUT_ERROR("Fixed group ID should be an integer.");
    }
  }

  if (fixed_group_ < 0) {
    PRINT_INPUT_ERROR("Fixed group ID should >= 0.");
  }

  if (fixed_group_ >= group[fixed_grouping_method_].number) {
    PRINT_INPUT_ERROR("Fixed group ID should < number of groups.");
  }

  printf("Group %d in grouping method %d will be fixed", fixed_group_, fixed_grouping_method_);
  if (fixed_mask_ != 7)
    printf(" along %s", axes[fixed_mask_]);
  printf(".\n");
}

void Integrate::parse_move(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (num_param != 5 && num_param != 6) {
    PRINT_INPUT_ERROR("Keyword 'move' should have 4 or 5 parameters.");
  }

  if (group.size() < 1) {
    PRINT_INPUT_ERROR("Cannot use 'move' without grouping method.");
  }

  int vid;
  if (num_param == 6) {
    if (!is_valid_int(tokens[1], &move_grouping_method_)) {
      PRINT_INPUT_ERROR("Grouping method for 'move' should be an integer.");
    }
    if (move_grouping_method_ < 0) {
      PRINT_INPUT_ERROR("Grouping method for 'move' should >= 0.");
    }
    if (static_cast<size_t>(move_grouping_method_) >= group.size()) {
      PRINT_INPUT_ERROR("Grouping method for 'move' should < number of grouping methods.");
    }
    if (!is_valid_int(tokens[2], &move_group_)) {
      PRINT_INPUT_ERROR("Moving group ID should be an integer.");
    }
    vid = 3;
  } else {
    move_grouping_method_ = 0;
    if (!is_valid_int(tokens[1], &move_group_)) {
      PRINT_INPUT_ERROR("Moving group ID should be an integer.");
    }
    vid = 2;
  }

  if (move_group_ < 0) {
    PRINT_INPUT_ERROR("Moving group ID should >= 0.");
  }

  if (move_group_ >= group[move_grouping_method_].number) {
    PRINT_INPUT_ERROR("Moving group ID should < number of groups.");
  }

  if (!is_valid_real(tokens[vid], &move_velocity_[0])) {
    PRINT_INPUT_ERROR("Moving velocity in x direction should be a number.");
  }
  if (!is_valid_real(tokens[vid + 1], &move_velocity_[1])) {
    PRINT_INPUT_ERROR("Moving velocity in y direction should be a number.");
  }
  if (!is_valid_real(tokens[vid + 2], &move_velocity_[2])) {
    PRINT_INPUT_ERROR("Moving velocity in z direction should be a number.");
  }

  printf(
    "Group %d in grouping method %d will move with velocity vector (%g, %g, %g) A/fs.\n",
    move_group_,
    move_grouping_method_,
    move_velocity_[0],
    move_velocity_[1],
    move_velocity_[2]);

  for (int d = 0; d < 3; ++d) {
    move_velocity_[d] *= TIME_UNIT_CONVERSION;
  }
}
