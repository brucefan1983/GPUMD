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

#include "ensemble_bao.cuh"
#include "ensemble_bdp.cuh"
#include "ensemble_ber.cuh"
#include "ensemble_heat_hybrid.cuh"
#include "ensemble_lan.cuh"
#include "ensemble_mttk.cuh"
#include "ensemble_nhc.cuh"
#include "ensemble_npt_scr.cuh"
#include "ensemble_nve.cuh"
#include "ensemble_ttm.cuh"
#include "integrate.cuh"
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
#include "integrate/wall/ensemble_wall_harmonic.cuh"
#include "integrate/wall/ensemble_wall_mirror.cuh"
#include "integrate/wall/ensemble_wall_piston.cuh"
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

bool Integrate::compute2_ends_with_thermo() const
{
  return (type_ == EnsembleType::NVE || type_ == EnsembleType::NVT_LAN ||
          type_ == EnsembleType::NVT_BAO) &&
         !dynamic_cast<Spin_Ensemble*>(ensemble_.get());
}

bool Integrate::compute1_on_partition_streams() const
{
  if (dynamic_cast<Spin_Ensemble*>(ensemble_.get()))
    return false;
  return type_ == EnsembleType::NVE || type_ == EnsembleType::NVT_LAN ||
         type_ == EnsembleType::NVT_BAO || type_ == EnsembleType::NVT_BER ||
         type_ == EnsembleType::NPT_BER || type_ == EnsembleType::NPT_SCR ||
         type_ == EnsembleType::NVT_BDP || type_ == EnsembleType::NVT_NHC;
}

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

void Integrate::initialize(double time_step, Atom& atom, Box& box, const std::vector<Group>& group)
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
  const double step_over_number_of_steps = double(step) / number_of_steps;
  if (type_ == EnsembleType::NVE || type_ == EnsembleType::RPMD || type_ == EnsembleType::TRPMD) {
    ensemble.temperature = temperature2_;
  } else if (is_standard_nvt(type_) || is_standard_npt(type_) || type_ == EnsembleType::PIMD) {
    ensemble.temperature =
      temperature1_ + (temperature2_ - temperature1_) * step_over_number_of_steps;
  }

  if (step == 0) {
    ensemble.initialize_before_first_step(time_step, number_of_steps, group, box, atom, thermo);
  }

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
  Force& force)
{
  Ensemble& ensemble = *ensemble_;
  const double step_over_number_of_steps = double(step) / number_of_steps;
  if (type_ == EnsembleType::NVE || type_ == EnsembleType::RPMD || type_ == EnsembleType::TRPMD) {
    ensemble.temperature = temperature2_;
  } else if (is_standard_nvt(type_) || is_standard_npt(type_) || type_ == EnsembleType::PIMD) {
    ensemble.temperature =
      temperature1_ + (temperature2_ - temperature1_) * step_over_number_of_steps;
  }

  ensemble.compute2(time_step, step, number_of_steps, group, box, atom, thermo, force);
  if (
    (is_heat_ensemble(type_) && type_ != EnsembleType::HEAT_TTM) ||
    type_ == EnsembleType::WALL_MIRROR || type_ == EnsembleType::WALL_HARMONIC ||
    type_ == EnsembleType::WALL_PISTON) {
    ensemble.find_thermo(box.get_volume(), group, atom, thermo);
  }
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
  if (tokens[1] == "nve") {
    ensemble_ = std::make_unique<Ensemble_NVE>(tokens);
    type_ = EnsembleType::NVE;
  } else if (Spin_Ensemble::supports(tokens[1])) {
    auto ensemble_spin = std::make_unique<Spin_Ensemble>(tokens, atom, group, force);
    type_ = ensemble_spin->type;
    temperature1_ = ensemble_spin->get_temperature1();
    temperature2_ = ensemble_spin->get_temperature2();
    ensemble_ = std::move(ensemble_spin);
  } else if (tokens[1] == "nvt_ber" || tokens[1] == "npt_ber") {
    auto ensemble_ber = std::make_unique<Ensemble_BER>(tokens, box);
    type_ = ensemble_ber->type;
    temperature1_ = ensemble_ber->get_temperature1();
    temperature2_ = ensemble_ber->get_temperature2();
    if (type_ == EnsembleType::NPT_BER) {
      num_target_pressure_components_ = ensemble_ber->get_num_target_pressure_components();
    }
    ensemble_ = std::move(ensemble_ber);
  } else if (tokens[1] == "nvt_nhc" || tokens[1] == "heat_nhc" || tokens[1] == "heat_nhc_power") {
    auto ensemble_nhc = std::make_unique<Ensemble_NHC>(tokens, group);
    type_ = ensemble_nhc->type;
    if (type_ == EnsembleType::NVT_NHC) {
      temperature1_ = ensemble_nhc->get_temperature1();
      temperature2_ = ensemble_nhc->get_temperature2();
    }
    ensemble_ = std::move(ensemble_nhc);
  } else if (tokens[1] == "nvt_lan" || tokens[1] == "heat_lan") {
    auto ensemble_lan = std::make_unique<Ensemble_LAN>(tokens, group);
    type_ = ensemble_lan->type;
    if (type_ == EnsembleType::NVT_LAN) {
      temperature1_ = ensemble_lan->get_temperature1();
      temperature2_ = ensemble_lan->get_temperature2();
    }
    ensemble_ = std::move(ensemble_lan);
  } else if (tokens[1] == "nvt_bdp" || tokens[1] == "heat_bdp") {
    auto ensemble_bdp = std::make_unique<Ensemble_BDP>(tokens, group);
    type_ = ensemble_bdp->type;
    if (type_ == EnsembleType::NVT_BDP) {
      temperature1_ = ensemble_bdp->get_temperature1();
      temperature2_ = ensemble_bdp->get_temperature2();
    }
    ensemble_ = std::move(ensemble_bdp);
  } else if (tokens[1] == "nvt_bao") {
    auto ensemble_bao = std::make_unique<Ensemble_BAO>(tokens);
    type_ = ensemble_bao->type;
    temperature1_ = ensemble_bao->get_temperature1();
    temperature2_ = ensemble_bao->get_temperature2();
    ensemble_ = std::move(ensemble_bao);
  } else if (tokens[1] == "nvt_qtb") {
    auto ensemble_qtb = std::make_unique<Ensemble_QTB>(tokens);
    type_ = ensemble_qtb->type;
    temperature1_ = ensemble_qtb->get_temperature1();
    temperature2_ = ensemble_qtb->get_temperature2();
    ensemble_ = std::move(ensemble_qtb);
  } else if (tokens[1] == "npt_scr") {
    auto ensemble_scr = std::make_unique<Ensemble_NPT_SCR>(tokens, box);
    type_ = ensemble_scr->type;
    temperature1_ = ensemble_scr->get_temperature1();
    temperature2_ = ensemble_scr->get_temperature2();
    num_target_pressure_components_ = ensemble_scr->get_num_target_pressure_components();
    ensemble_ = std::move(ensemble_scr);
  } else if (tokens[1] == "nvt_mttk" || tokens[1] == "npt_mttk" || tokens[1] == "nph_mttk") {
    type_ = EnsembleType::MTTK;
    auto ensemble_mttk = std::make_unique<Ensemble_MTTK>(tokens);
    temperature1_ = ensemble_mttk->t_start;
    temperature2_ = ensemble_mttk->t_stop;
    ensemble_ = std::move(ensemble_mttk);
  } else if (tokens[1] == "npt_qtb") {
    type_ = EnsembleType::NPT_QTB;
    auto ensemble_npt_qtb = std::make_unique<Ensemble_NPT_QTB>(tokens);
    temperature1_ = ensemble_npt_qtb->t_start;
    temperature2_ = ensemble_npt_qtb->t_stop;
    ensemble_ = std::move(ensemble_npt_qtb);
  } else if (tokens[1] == "heat_ttm") {
    auto ensemble_ttm = std::make_unique<Ensemble_TTM>(tokens, atom, box, group);
    type_ = ensemble_ttm->type;
    ensemble_ = std::move(ensemble_ttm);
  } else if (tokens[1] == "ttm") {
    auto ensemble_ttm = std::make_unique<Ensemble_TTM>(tokens, atom, box, group);
    type_ = ensemble_ttm->type;
    temperature1_ = 0.0;
    temperature2_ = 0.0;
    ensemble_ = std::move(ensemble_ttm);
  } else if (tokens[1] == "heat_hybrid") {
    auto ensemble_hybrid = std::make_unique<Ensemble_Heat_Hybrid>(tokens, group);
    type_ = ensemble_hybrid->type;
    ensemble_ = std::move(ensemble_hybrid);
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
  } else if (tokens[1] == "msst") {
    type_ = EnsembleType::MSST;
    ensemble_ = std::make_unique<Ensemble_MSST>(tokens);
  } else if (tokens[1] == "ti_spring") {
    type_ = EnsembleType::TI_SPRING;
    ensemble_ = std::make_unique<Ensemble_TI_Spring>(tokens);
  } else if (tokens[1] == "wall_piston") {
    type_ = EnsembleType::WALL_PISTON;
    ensemble_ = std::make_unique<Ensemble_wall_piston>(tokens);
  } else if (tokens[1] == "nphug") {
    type_ = EnsembleType::NPHUG;
    ensemble_ = std::make_unique<Ensemble_NPHug>(tokens);
  } else if (tokens[1] == "ti") {
    type_ = EnsembleType::TI;
    ensemble_ = std::make_unique<Ensemble_TI>(tokens);
  } else if (tokens[1] == "wall_mirror") {
    type_ = EnsembleType::WALL_MIRROR;
    ensemble_ = std::make_unique<Ensemble_wall_mirror>(tokens);
  } else if (tokens[1] == "ti_rs") {
    type_ = EnsembleType::TI_RS;
    auto ensemble_rs = std::make_unique<Ensemble_TI_RS>(tokens);
    temperature1_ = ensemble_rs->t_start;
    temperature2_ = ensemble_rs->t_stop;
    ensemble_ = std::move(ensemble_rs);
  } else if (tokens[1] == "ti_as") {
    type_ = EnsembleType::TI_AS;
    auto ensemble_as = std::make_unique<Ensemble_TI_AS>(tokens);
    temperature1_ = ensemble_as->t_start;
    temperature2_ = ensemble_as->t_stop;
    ensemble_ = std::move(ensemble_as);
  } else if (tokens[1] == "wall_harmonic") {
    type_ = EnsembleType::WALL_HARMONIC;
    ensemble_ = std::make_unique<Ensemble_wall_harmonic>(tokens);
  } else if (tokens[1] == "ti_liquid") {
    type_ = EnsembleType::TI_LIQUID;
    ensemble_ = std::make_unique<Ensemble_TI_Liquid>(tokens);
  } else if (tokens[1] == "ti_nep") {
    type_ = EnsembleType::TI_NEP;
    ensemble_ = std::make_unique<Ensemble_TI_Nep>(tokens, atom, run_input, force);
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
       type_ == EnsembleType::PIMD || tokens[1] == "nvt_mttk" || tokens[1] == "npt_mttk" ||
       Spin_Ensemble::supports(tokens[1])) &&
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
