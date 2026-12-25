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
The driver class for the various integrators.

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

static bool is_heat_ensemble(const EnsembleType type)
{
  return type == EnsembleType::HEAT_NHC || type == EnsembleType::HEAT_NHC_POWER ||
         type == EnsembleType::HEAT_LAN || type == EnsembleType::HEAT_BDP ||
         type == EnsembleType::HEAT_HYBRID || type == EnsembleType::HEAT_TTM;
}

bool Integrate::has_ensemble() const { return ensemble_ != nullptr; }

EnsembleType Integrate::get_type() const { return type_; }

int Integrate::get_fixed_group() const { return fixed_group_; }

int Integrate::get_move_group() const { return move_group_; }

int Integrate::get_fixed_grouping_method() const { return fixed_grouping_method_; }

double Integrate::get_temperature1() const { return temperature1_; }

double Integrate::get_temperature2() const { return temperature2_; }

bool Integrate::has_reference_temperature() const { return has_reference_temperature_; }

double Integrate::get_temperature() const { return temperature1_; }

double Integrate::get_target_temperature_of_step() const { return ensemble_->temperature; }

int Integrate::get_number_of_atoms_for_temperature(
  const int number_of_atoms, const std::vector<Group>& group) const
{
  return ensemble_->get_number_of_atoms_for_temperature(number_of_atoms, group);
}

int Integrate::get_num_target_pressure_components() const
{
  return num_target_pressure_components_;
}

int Integrate::get_number_of_beads() const { return number_of_beads_; }

const double* Integrate::get_energy_transferred() const { return ensemble_->energy_transferred; }

const std::vector<double>& Integrate::get_energy_transferred_n() const
{
  return ensemble_->energy_transferred_n;
}

const double* Integrate::read_thermo(GPU_Vector<double>& thermo, int count, int offset)
{
  if (count < 1 || count > 8 || offset < 0 || offset > 8 - count)
    PRINT_INPUT_ERROR("Invalid thermodynamic sample range.");
  if (!ensemble_->thermo_sample)
    thermo.copy_to_host(host_thermo_ + offset, count, offset);
  return host_thermo_ + offset;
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

void Integrate::initialize(
  double time_step, Atom& atom, Box& box, const std::vector<Group>& group, MultiGPU& multigpu)
{
  if (is_pimd(type_) && fixed_group_ >= 0) {
    PRINT_INPUT_ERROR("fix is incompatible with PIMD, RPMD, and TRPMD within a run.");
  }
  if (fixed_group_ >= 0 && (type_ == EnsembleType::NVT_LAN || type_ == EnsembleType::NVT_BAO)) {
    PRINT_INPUT_ERROR("fix is incompatible with nvt_lan and nvt_bao within a run.");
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
        "It is only allowed to use nvt_ber, nvt_nhc, or nvt_bdp with a moving group.");
    }
  }

  thermo_after_step_ = (is_heat_ensemble(type_) && type_ != EnsembleType::HEAT_TTM) ||
                       type_ == EnsembleType::WALL_MIRROR || type_ == EnsembleType::WALL_HARMONIC ||
                       type_ == EnsembleType::WALL_PISTON;
  multigpu_ = multigpu.active();
  const bool spin = dynamic_cast<Spin_Ensemble*>(ensemble_.get()) != nullptr;
  const bool standard = multigpu_ && !spin;
  ensemble_->bind(multigpu);
  scales_after_thermo_ =
    !spin && (type_ == EnsembleType::NVT_BER || type_ == EnsembleType::NPT_BER ||
              type_ == EnsembleType::NPT_SCR || type_ == EnsembleType::NVT_BDP ||
              type_ == EnsembleType::NVT_NHC);
  partition_streams_ =
    standard && (scales_after_thermo_ || type_ == EnsembleType::NVE ||
                 type_ == EnsembleType::NVT_LAN || type_ == EnsembleType::NVT_BAO);
  sample_on_host_ =
    partition_streams_ || (standard && (type_ == EnsembleType::MTTK || thermo_after_step_));
  Ensemble& ensemble = *ensemble_;
  ensemble.fixed_group = fixed_group_;
  ensemble.fixed_grouping_method = fixed_grouping_method_;
  ensemble.move_grouping_method = move_grouping_method_;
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
  ensemble.initialize_run(time_step, atom, box, group);
}

void Integrate::finalize(const Atom& atom, const Box& box)
{
  if (has_ensemble()) {
    ensemble_->finalize_run(atom, box);
  }
  ensemble_.reset();
  type_ = EnsembleType::UNKNOWN;
  fixed_group_ = -1; // no group has an index of -1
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

  ensemble.thermo_sample = nullptr;
  if (step == 0) {
    ensemble.initialize_before_first_step(time_step, number_of_steps, group, box, atom, thermo);
  }

  ensemble.publish_thermo = !sample_on_host_;
  ensemble.compute1(time_step, step, number_of_steps, group, box, atom, thermo);
  if (multigpu_ && !partition_streams_)
    multigpu_->synchronize();
}

void Integrate::wait_for_modifiers()
{
  if (multigpu_ && !partition_streams_)
    multigpu_->synchronize();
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
  bool sample_thermo,
  bool read_atoms,
  bool unwrapped)
{
  Ensemble& ensemble = *ensemble_;
  const bool publish = !sample_on_host_ || step + 1 == number_of_steps;
  ensemble.publish_thermo = publish;
  ensemble.thermo_sample = sample_on_host_ && sample_thermo ? host_thermo_ : nullptr;
  set_target_temperature(step, number_of_steps);

  ensemble.compute2(time_step, step, number_of_steps, group, box, atom, thermo, force);
  if (thermo_after_step_) {
    ensemble.find_thermo(box.get_volume(), group, atom, thermo);
  }
  if (!multigpu_)
    return;
  if (!partition_streams_)
    multigpu_->synchronize();
  if (multigpu_->unwrapped_enabled() && (unwrapped || atom.has_spin))
    multigpu_->update_unwrapped_position(box);
  else if (
    partition_streams_ && read_atoms && (scales_after_thermo_ || (!sample_thermo && !publish)))
    multigpu_->synchronize();
}

static EnsembleType parse_ensemble_type(const std::string& name)
{
  struct Entry {
    const char* name;
    EnsembleType type;
  };
  static const Entry entries[] = {
    {"nve", EnsembleType::NVE},
    {"nvt_ber", EnsembleType::NVT_BER},
    {"nvt_bdp", EnsembleType::NVT_BDP},
    {"nvt_nhc", EnsembleType::NVT_NHC},
    {"nvt_lan", EnsembleType::NVT_LAN},
    {"nvt_bao", EnsembleType::NVT_BAO},
    {"npt_ber", EnsembleType::NPT_BER},
    {"npt_scr", EnsembleType::NPT_SCR},
    {"nvt_mttk", EnsembleType::MTTK},
    {"npt_mttk", EnsembleType::MTTK},
    {"nph_mttk", EnsembleType::MTTK},
    {"heat_lan", EnsembleType::HEAT_LAN},
    {"heat_bdp", EnsembleType::HEAT_BDP},
    {"heat_nhc", EnsembleType::HEAT_NHC},
    {"heat_nhc_power", EnsembleType::HEAT_NHC_POWER},
    {"heat_hybrid", EnsembleType::HEAT_HYBRID},
    {"msst", EnsembleType::MSST},
    {"nphug", EnsembleType::NPHUG},
    {"wall_piston", EnsembleType::WALL_PISTON},
    {"wall_harmonic", EnsembleType::WALL_HARMONIC},
    {"wall_mirror", EnsembleType::WALL_MIRROR},
    {"ti", EnsembleType::TI},
    {"ti_spring", EnsembleType::TI_SPRING},
    {"ti_as", EnsembleType::TI_AS},
    {"ti_rs", EnsembleType::TI_RS},
    {"ti_liquid", EnsembleType::TI_LIQUID},
    {"ti_nep", EnsembleType::TI_NEP},
    {"nvt_qtb", EnsembleType::NVT_QTB},
    {"npt_qtb", EnsembleType::NPT_QTB},
    {"ttm", EnsembleType::TTM},
    {"heat_ttm", EnsembleType::HEAT_TTM},
  };
  for (const auto& entry : entries)
    if (name == entry.name)
      return entry.type;
  return EnsembleType::UNKNOWN;
}

bool Integrate::supports_partitions(const std::string& name)
{
  const auto method = parse_ensemble_type(name);
  return method == EnsembleType::UNKNOWN
           ? Spin_Ensemble::supports(name)
           : method != EnsembleType::TI_NEP && method != EnsembleType::TI_LIQUID;
}

void Integrate::parse_ensemble(
  const std::vector<std::string>& tokens,
  const Atom& atom,
  const Box& box,
  const std::vector<Group>& group,
  Force& force,
  const RunInput& run_input)
{
  if (tokens.size() < 2) {
    PRINT_INPUT_ERROR("Keyword 'ensemble' requires an ensemble type.");
  }

  if (has_ensemble()) {
    PRINT_INPUT_ERROR("Only one ensemble can be specified before each run.");
  }

  temperature1_ = temperature2_;

  // 1. Determine the integration method
  const bool spin = Spin_Ensemble::supports(tokens[1]);
  const auto method = parse_ensemble_type(tokens[1]);
  if (method == EnsembleType::NVE) {
    ensemble_ = std::make_unique<Ensemble_NVE>(tokens);
    type_ = method;
  } else if (spin) {
    auto ensemble_spin = std::make_unique<Spin_Ensemble>(tokens, atom, group, force);
    type_ = ensemble_spin->type;
    temperature1_ = ensemble_spin->get_temperature1();
    temperature2_ = ensemble_spin->get_temperature2();
    ensemble_ = std::move(ensemble_spin);
  } else if (method == EnsembleType::NVT_BER || method == EnsembleType::NPT_BER) {
    auto ensemble_ber = std::make_unique<Ensemble_BER>(tokens, box);
    type_ = ensemble_ber->type;
    temperature1_ = ensemble_ber->get_temperature1();
    temperature2_ = ensemble_ber->get_temperature2();
    if (type_ == EnsembleType::NPT_BER) {
      num_target_pressure_components_ = ensemble_ber->get_num_target_pressure_components();
    }
    ensemble_ = std::move(ensemble_ber);
  } else if (
    method == EnsembleType::NVT_NHC || method == EnsembleType::HEAT_NHC ||
    method == EnsembleType::HEAT_NHC_POWER) {
    auto ensemble_nhc = std::make_unique<Ensemble_NHC>(tokens, group);
    type_ = ensemble_nhc->type;
    if (type_ == EnsembleType::NVT_NHC) {
      temperature1_ = ensemble_nhc->get_temperature1();
      temperature2_ = ensemble_nhc->get_temperature2();
    }
    ensemble_ = std::move(ensemble_nhc);
  } else if (method == EnsembleType::NVT_LAN || method == EnsembleType::HEAT_LAN) {
    auto ensemble_lan = std::make_unique<Ensemble_LAN>(tokens, group);
    type_ = ensemble_lan->type;
    if (type_ == EnsembleType::NVT_LAN) {
      temperature1_ = ensemble_lan->get_temperature1();
      temperature2_ = ensemble_lan->get_temperature2();
    }
    ensemble_ = std::move(ensemble_lan);
  } else if (method == EnsembleType::NVT_BDP || method == EnsembleType::HEAT_BDP) {
    auto ensemble_bdp = std::make_unique<Ensemble_BDP>(tokens, group);
    type_ = ensemble_bdp->type;
    if (type_ == EnsembleType::NVT_BDP) {
      temperature1_ = ensemble_bdp->get_temperature1();
      temperature2_ = ensemble_bdp->get_temperature2();
    }
    ensemble_ = std::move(ensemble_bdp);
  } else if (method == EnsembleType::NVT_BAO) {
    auto ensemble_bao = std::make_unique<Ensemble_BAO>(tokens);
    type_ = ensemble_bao->type;
    temperature1_ = ensemble_bao->get_temperature1();
    temperature2_ = ensemble_bao->get_temperature2();
    ensemble_ = std::move(ensemble_bao);
  } else if (method == EnsembleType::NVT_QTB) {
    auto ensemble_qtb = std::make_unique<Ensemble_QTB>(tokens);
    type_ = ensemble_qtb->type;
    temperature1_ = ensemble_qtb->get_temperature1();
    temperature2_ = ensemble_qtb->get_temperature2();
    ensemble_ = std::move(ensemble_qtb);
  } else if (method == EnsembleType::NPT_SCR) {
    auto ensemble_scr = std::make_unique<Ensemble_NPT_SCR>(tokens, box);
    type_ = ensemble_scr->type;
    temperature1_ = ensemble_scr->get_temperature1();
    temperature2_ = ensemble_scr->get_temperature2();
    num_target_pressure_components_ = ensemble_scr->get_num_target_pressure_components();
    ensemble_ = std::move(ensemble_scr);
  } else if (method == EnsembleType::MTTK) {
    type_ = method;
    auto ensemble_mttk = std::make_unique<Ensemble_MTTK>(tokens);
    temperature1_ = ensemble_mttk->t_start;
    temperature2_ = ensemble_mttk->t_stop;
    ensemble_ = std::move(ensemble_mttk);
  } else if (method == EnsembleType::NPT_QTB) {
    type_ = method;
    auto ensemble_npt_qtb = std::make_unique<Ensemble_NPT_QTB>(tokens);
    temperature1_ = ensemble_npt_qtb->t_start;
    temperature2_ = ensemble_npt_qtb->t_stop;
    ensemble_ = std::move(ensemble_npt_qtb);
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
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_MSST>(tokens);
  } else if (method == EnsembleType::TI_SPRING) {
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_TI_Spring>(tokens);
  } else if (
    method == EnsembleType::WALL_PISTON || method == EnsembleType::WALL_MIRROR ||
    method == EnsembleType::WALL_HARMONIC) {
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_Wall>(type_, tokens);
  } else if (method == EnsembleType::NPHUG) {
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_NPHug>(tokens);
  } else if (method == EnsembleType::TI) {
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_TI>(tokens);
  } else if (method == EnsembleType::TI_RS) {
    type_ = method;
    auto ensemble_rs = std::make_unique<Ensemble_TI_RS>(tokens);
    temperature1_ = ensemble_rs->t_start;
    temperature2_ = ensemble_rs->t_stop;
    ensemble_ = std::move(ensemble_rs);
  } else if (method == EnsembleType::TI_AS) {
    type_ = method;
    auto ensemble_as = std::make_unique<Ensemble_TI_AS>(tokens);
    temperature1_ = ensemble_as->t_start;
    temperature2_ = ensemble_as->t_stop;
    ensemble_ = std::move(ensemble_as);
  } else if (method == EnsembleType::TI_LIQUID) {
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_TI_Liquid>(tokens);
  } else if (method == EnsembleType::TI_NEP) {
    type_ = method;
    ensemble_ = std::make_unique<Ensemble_TI_Nep>(tokens, atom, run_input);
  } else {
    PRINT_INPUT_ERROR("Invalid ensemble type.");
  }

  if (
    is_heat_ensemble(type_) || type_ == EnsembleType::TI || type_ == EnsembleType::TI_SPRING ||
    type_ == EnsembleType::TI_LIQUID || type_ == EnsembleType::TI_NEP) {
    temperature1_ = temperature2_ = ensemble_->temperature;
  }
  ensemble_->temperature = temperature1_;

  // NVE and ring-polymer dynamics retain the last established reference temperature.
  if (type_ != EnsembleType::NVE && type_ != EnsembleType::RPMD && type_ != EnsembleType::TRPMD) {
    has_reference_temperature_ =
      (is_standard_nvt(type_) || is_standard_npt(type_) || type_ == EnsembleType::NPT_QTB ||
       type_ == EnsembleType::PIMD || tokens[1] == "nvt_mttk" || tokens[1] == "npt_mttk" || spin) &&
      std::isfinite(temperature2_) && temperature2_ > 0.0;
  }
}

void Integrate::parse_fix(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("Keyword 'fix' should have 1 or 2 parameters.");
  }

  if (group.size() < 1) {
    PRINT_INPUT_ERROR("Cannot use 'fix' without grouping method.");
  }

  if (num_param == 3) {
    // fix grouping_method group_id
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
    // fix group_id (default grouping_method = 0)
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

  printf("Group %d in grouping method %d will be fixed.\n", fixed_group_, fixed_grouping_method_);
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

  int vid; // index where vx starts
  if (num_param == 6) {
    // move grouping_method group_id vx vy vz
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
    // move group_id vx vy vz (default grouping_method = 0)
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
    move_velocity_[d] *= TIME_UNIT_CONVERSION; // natural to A/fs
  }
}
