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

#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "mc/mc.cuh"
#include "measure.cuh"
#include "measure/compute/compute.cuh"
#include "measure/compute/compute_chunk.cuh"
#include "measure/compute/compute_cmass.cuh"
#include "measure/compute/compute_dpdt.cuh"
#include "measure/compute/compute_es.cuh"
#include "measure/compute/compute_react_count.cuh"
#include "measure/dump/dump_beads.cuh"
#include "measure/dump/dump_cg.cuh"
#include "measure/dump/dump_dipole.cuh"
#include "measure/dump/dump_netcdf.cuh"
#include "measure/dump/dump_polarizability.cuh"
#include "measure/dump/dump_restart.cuh"
#include "measure/dump/dump_shock_nemd.cuh"
#include "measure/dump/dump_thermo.cuh"
#include "measure/dump/dump_xyz.cuh"
#include "measure/enhanced_sampling/enhanced_sampling.cuh"
#include "measure/extrapolation/extrapolation.cuh"
#include "measure/modify/add_efield.cuh"
#include "measure/modify/add_force.cuh"
#include "measure/modify/add_indenter.cuh"
#include "measure/modify/add_mfield.cuh"
#include "measure/modify/add_random_force.cuh"
#include "measure/modify/add_spring.cuh"
#include "measure/modify/deform.cuh"
#include "measure/modify/electron_stop.cuh"
#include "measure/observer/active.cuh"
#include "measure/observer/dump_observer.cuh"
#include "measure/plumed/plumed.cuh"
#include "measure/structure/adf.cuh"
#include "measure/structure/angular_rdf.cuh"
#include "measure/structure/cluster.cuh"
#include "measure/structure/cna.cuh"
#include "measure/structure/orientorder.cuh"
#include "measure/structure/rdf.cuh"
#include "measure/structure/sro.cuh"
#include "measure/structure/xrd.cuh"
#include "measure/transport/dos.cuh"
#include "measure/transport/hac.cuh"
#include "measure/transport/hnemd_kappa.cuh"
#include "measure/transport/hnemdec_kappa.cuh"
#include "measure/transport/ionic_conductivity.cuh"
#include "measure/transport/lsqt.cuh"
#include "measure/transport/modal_analysis.cuh"
#include "measure/transport/msd.cuh"
#include "measure/transport/sdc.cuh"
#include "measure/transport/shc.cuh"
#include "measure/transport/viscosity.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

Potential_Evaluator& Measure::get_potential_evaluator()
{
  if (!potential_evaluator_) {
    potential_evaluator_ = std::make_unique<Potential_Evaluator>();
  }
  return *potential_evaluator_;
}

namespace
{
struct Action_Input {
  const std::vector<std::string>& tokens;
  Integrate& integrate;
  std::vector<Group>& group;
  Atom& atom;
  Box& box;
  const std::string& potential;
  const int number_of_types;
  Measure_Sample& sample;
  std::vector<std::unique_ptr<Action>>& actions;

  template <class T, class... Args>
  bool add(Args&&... args)
  {
    actions.emplace_back(std::make_unique<T>(tokens, std::forward<Args>(args)...));
    return true;
  }
};

double cutoff_value(const std::string& token)
{
  double value;
  return is_valid_real(token, &value) ? value : 0.0;
}

bool partition_action(
  const std::vector<std::string>& tokens, Action_Input* input, double* cutoff = nullptr)
{
  const auto& name = tokens[0];
  if (name == "dump_thermo")
    return !input || input->add<Dump_Thermo>();
  if (name == "dump_netcdf") {
    if (!input)
      return true;
#ifdef USE_NETCDF
    const bool predicted = is_nep_charge_potential(input->potential);
    input->sample.set_predicted_charge(predicted);
    input->add<DUMP_NETCDF>(input->group, input->atom, predicted);
#else
    PRINT_INPUT_ERROR("dump_netcdf is available only when USE_NETCDF flag is set.\n");
#endif
    return true;
  }
  if (name == "dump_restart")
    return !input || input->add<Dump_Restart>();
  if (name == "dump_xyz")
    return !input || input->add<Dump_XYZ>(
                       input->group, input->atom, is_nep_charge_potential(input->potential));
  if (name == "dump_cg")
    return !input || input->add<Dump_CG>(input->group);
  if (name == "dump_shock_nemd")
    return !input || input->add<Dump_Shock_NEMD>();
  if (name == "compute_dos")
    return !input || input->add<DOS>(input->group);
  if (name == "compute_sdc")
    return !input || input->add<SDC>(input->group);
  if (name == "compute_msd")
    return !input || input->add<MSD>(input->group, input->atom);
  if (name == "compute_cmass")
    return !input || input->add<ComputeCmass>(input->group, input->atom);
  if (name == "compute_ic")
    return !input || input->add<IC>(input->atom);
  if (name == "compute_rdf") {
    if (cutoff && tokens.size() > 1)
      *cutoff = std::max(*cutoff, cutoff_value(tokens[1]));
    return !input || input->add<RDF>(input->atom.cpu_type_size);
  }
  if (name == "compute_sro") {
    if (cutoff && tokens.size() > 1)
      *cutoff = std::max(*cutoff, cutoff_value(tokens.back()));
    return !input || input->add<SRO>(input->atom);
  }
  if (name == "compute_cna") {
    if (cutoff && tokens.size() >= 3) {
      double rc = tokens[2] == "cutoff" && tokens.size() > 3 ? cutoff_value(tokens[3]) : 6.0;
      for (size_t i = 3; i + 1 < tokens.size(); ++i)
        if (tokens[i] == "rc_max")
          rc = cutoff_value(tokens[i + 1]);
      if (std::find(tokens.begin(), tokens.end(), "diamond") != tokens.end())
        rc *= 2;
      *cutoff = std::max(*cutoff, rc);
    }
    return !input || input->add<CNA>(input->group);
  }
  if (name == "compute_xrd")
    return !input || input->add<XRD>(input->group);
  if (name == "compute_adf") {
    if (cutoff) {
      if (tokens.size() == 5)
        *cutoff = std::max(*cutoff, cutoff_value(tokens[4]));
      for (size_t i = 9; i < tokens.size(); i += 7)
        *cutoff = std::max({*cutoff, cutoff_value(tokens[i - 2]), cutoff_value(tokens[i])});
    }
    return !input || input->add<ADF>(input->box, input->number_of_types);
  }
  if (name == "compute_orientorder") {
    if (cutoff && tokens.size() >= 5) {
      double rc = tokens[2] == "cutoff" ? cutoff_value(tokens[3]) : 6.0;
      int ndegrees;
      if (is_valid_int(tokens[4], &ndegrees) && ndegrees > 0) {
        const size_t i = 5 + static_cast<size_t>(ndegrees);
        int average;
        if (i < tokens.size() && is_valid_int(tokens[i], &average) && average != 0)
          rc *= 2;
      }
      *cutoff = std::max(*cutoff, rc);
    }
    return !input || input->add<OrientOrder>();
  }
  if (name == "compute_angular_rdf") {
    if (cutoff && tokens.size() > 1)
      *cutoff = std::max(*cutoff, cutoff_value(tokens[1]));
    return !input || input->add<AngularRDF>(input->box, input->number_of_types);
  }
  if (name == "compute_dpdt")
    return !input || input->add<Compute_dpdt>(is_nep_charge_potential(input->potential));
  if (name == "compute_hac")
    return !input || input->add<HAC>();
  if (name == "compute_viscosity")
    return !input || input->add<Viscosity>();
  if (name == "compute_hnemd")
    return !input || input->add<HNEMD>();
  if (name == "compute_hnemdec")
    return !input || input->add<HNEMDEC>();
  if (name == "compute_shc")
    return !input || input->add<SHC>(input->group);
  if (name == "deform") {
    if (!input)
      return true;
    auto deform = std::make_unique<Deform>(input->tokens);
    input->integrate.set_deform(
      deform->get_deform_x(),
      deform->get_deform_y(),
      deform->get_deform_z(),
      deform->get_deform_xy(),
      deform->get_deform_xz(),
      deform->get_deform_yz());
    input->actions.emplace_back(std::move(deform));
    return true;
  }
  if (name == "compute_chunk")
    return !input || input->add<ComputeChunk>(input->box);
  if (name == "compute_react_count")
    return !input || input->add<ComputeReactCount>();
  if (name == "compute")
    return !input || input->add<Compute>(input->group);
  if (name == "electron_stop")
    return !input || input->add<Electron_Stop>(input->atom.number_of_atoms, input->number_of_types);
  if (name == "add_force")
    return !input || input->add<Add_Force>(input->group);
  if (name == "add_indenter") {
    if (!input)
      return true;
    auto indenter = std::make_unique<Add_Indenter>(input->tokens, input->group);
    for (const auto& existing : input->actions) {
      if (
        existing->action_name == "add_indenter" &&
        static_cast<const Add_Indenter&>(*existing).get_filename() == indenter->get_filename()) {
        PRINT_INPUT_ERROR("add_indenter output filenames must be distinct within a run.");
      }
    }
    input->actions.emplace_back(std::move(indenter));
    return true;
  }
  if (name == "add_mfield")
    return !input || input->add<Spin_Magnetic_Field>(input->group);
  if (name == "add_efield")
    return !input ||
           input->add<Add_Efield>(input->group, is_nep_charge_potential(input->potential));
  return false;
}
}

bool Action::supports_partitions(const std::vector<std::string>& tokens, double* cutoff)
{
  return !tokens.empty() && partition_action(tokens, nullptr, cutoff);
}

bool Measure::parse_action(
  const std::vector<std::string>& tokens,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  const std::string& first_potential_filename,
  const RunInput& run_input)
{
  const auto& name = tokens[0];
  std::unique_ptr<Action> action;
  const int number_of_types = static_cast<int>(atom.type_symbols.size());
  Action_Input input{
    tokens,
    integrate,
    group,
    atom,
    box,
    first_potential_filename,
    number_of_types,
    sample_,
    actions_};
  if (partition_action(tokens, &input))
    return true;
  if (name == "dump_position") {
    PRINT_INPUT_ERROR("dump_position has been removed. "
                      "Use dump_xyz <interval> <filename> instead.");
  } else if (name == "plumed") {
#ifdef USE_PLUMED
    action = std::make_unique<PLUMED>(tokens);
#else
    PRINT_INPUT_ERROR("plumed is available only when USE_PLUMED flag is set.\n");
#endif
  } else if (name == "enhanced_sampling") {
    action = std::make_unique<EnhancedSamplingAction>(tokens);
  } else if (name == "dump_velocity") {
    PRINT_INPUT_ERROR("dump_velocity has been removed. "
                      "Use dump_xyz <interval> <filename> velocity instead.");
  } else if (name == "dump_force") {
    PRINT_INPUT_ERROR("dump_force has been removed. "
                      "Use dump_xyz <interval> <filename> force instead.");
  } else if (name == "dump_exyz") {
    PRINT_INPUT_ERROR("dump_exyz has been removed. "
                      "Use dump_xyz <interval> <filename> velocity force potential instead.");
  } else if (name == "dump_beads") {
    action = std::make_unique<Dump_Beads>(tokens);
  } else if (name == "dump_observer") {
    action = std::make_unique<Dump_Observer>(tokens, atom, run_input, get_potential_evaluator());
  } else if (name == "dump_dipole") {
    action = std::make_unique<Dump_Dipole>(tokens);
  } else if (name == "dump_polarizability") {
    action = std::make_unique<Dump_Polarizability>(tokens);
  } else if (name == "active") {
    action = std::make_unique<Active>(tokens, atom, run_input, get_potential_evaluator());
  } else if (name == "compute_extrapolation") {
    action = std::make_unique<Extrapolation>(tokens);
  } else if (name == "compute_cluster") {
    action = std::make_unique<Cluster>(tokens, group, atom);
  } else if (name == "compute_es") {
    action = std::make_unique<Compute_es>(tokens);
  } else if (name == "compute_gkma") {
    action = std::make_unique<MODAL_ANALYSIS>(tokens, number_of_types, 0);
  } else if (name == "compute_hnema") {
    action = std::make_unique<MODAL_ANALYSIS>(tokens, number_of_types, 1);
  } else if (name == "add_random_force") {
    action = std::make_unique<Add_Random_Force>(tokens, atom.number_of_atoms);
  } else if (name == "add_spring") {
    action = std::make_unique<Add_Spring>(tokens, group, atom);
  } else if (name == "mc") {
    action = std::make_unique<MC>(tokens, group, atom, first_potential_filename);
  } else if (name == "compute_lsqt") {
    action = std::make_unique<LSQT>(tokens);
  } else {
    return false;
  }
  actions_.emplace_back(std::move(action));
  return true;
}

void Measure::check_compatibility(
  const bool adaptive_time_step,
  const Integrate& integrate,
  const std::vector<Group>& group,
  const Force& force) const
{
  std::vector<std::string> action_names;
  int number_of_hnemd_methods = 0;
  int number_of_modal_methods = 0;
  bool has_hnemd_force = false;
  bool has_deform = false;
  bool has_enhanced_sampling = false;
  bool has_indenter = false;
  bool has_mc = false;
  bool has_variable_composition = false;
  bool has_rdf = false;
  for (const auto& action : actions_) {
    if (action->action_name == "") {
      printf("Dear developer:\n");
      printf("    Please set the action name you developed.\n");
      exit(1);
    }
    if (
      action->action_name != "dump_xyz" && action->action_name != "dump_netcdf" &&
      action->action_name != "compute_chunk" && action->action_name != "add_force" &&
      action->action_name != "add_spring" && action->action_name != "add_efield" &&
      action->action_name != "add_mfield" && action->action_name != "add_indenter") {
      for (auto& action_name : action_names) {
        if (action_name == action->action_name) {
          std::cout << "There are multiple " << action->action_name
                    << " keywords within one run.\n";
          exit(1);
        }
      }
    }
    if (
      action->action_name == "compute_hnemd" || action->action_name == "compute_hnemdec" ||
      action->action_name == "compute_hnema") {
      ++number_of_hnemd_methods;
    }
    if (action->action_name == "compute_hnemd" || action->action_name == "compute_hnema") {
      has_hnemd_force = true;
    }
    if (action->action_name == "compute_gkma" || action->action_name == "compute_hnema") {
      ++number_of_modal_methods;
    }
    if (action->action_name == "deform") {
      has_deform = true;
    }
    if (action->action_name == "enhanced_sampling") {
      has_enhanced_sampling = true;
    }
    if (action->action_name == "add_indenter") {
      has_indenter = true;
    }
    if (
      action->action_name == "add_force" && (adaptive_time_step || is_pimd(integrate.get_type())) &&
      static_cast<const Add_Force&>(*action).uses_time_table()) {
      PRINT_INPUT_ERROR("add_force table requires classical MD with a fixed time step.");
    }
    if (action->action_name == "mc") {
      has_mc = true;
      const auto& mc = static_cast<const MC&>(*action);
      has_variable_composition = mc.changes_composition();
      if (!has_variable_composition && integrate.get_fixed_group() >= 0) {
        const auto& fixed = group[integrate.get_fixed_grouping_method()];
        int selection = -1;
        for (size_t n = 0; n < fixed.cpu_label.size(); ++n) {
          if (
            mc.get_grouping_method() >= 0 &&
            group[mc.get_grouping_method()].cpu_label[n] != mc.get_group_id()) {
            continue;
          }
          const int label = fixed.cpu_label[n];
          const int state = label == integrate.get_fixed_group()
                              ? 1
                              : (label == integrate.get_move_group() ? 2 : 0);
          if (selection < 0)
            selection = state;
          if (selection != state) {
            PRINT_INPUT_ERROR("mc canonical cannot exchange fixed and mobile atoms within a run.");
          }
        }
      }
    }
    if (action->action_name == "active" || action->action_name == "dump_observer") {
      if (integrate.get_type() == EnsembleType::TI_NEP) {
        PRINT_INPUT_ERROR(
          ("ensemble ti_nep is incompatible with " + action->action_name + ".").c_str());
      }
      if (force.get_number_of_potentials() != 1) {
        PRINT_INPUT_ERROR(
          (action->action_name + " requires exactly one potential command.").c_str());
      }
    }
    if (action->action_name == "compute_rdf" || action->action_name == "compute_angular_rdf") {
      has_rdf = true;
    }
    action_names.emplace_back(action->action_name);
  }
  if (integrate.get_type() == EnsembleType::TI_NEP && force.get_number_of_potentials() != 1) {
    PRINT_INPUT_ERROR("ensemble ti_nep requires exactly one potential command.");
  }
  if (has_variable_composition && has_rdf) {
    PRINT_INPUT_ERROR("compute_rdf and compute_angular_rdf require fixed species populations "
                      "within a run and are incompatible with mc sgc and mc vcsgc.");
  }
  if (has_mc) {
#ifndef GPUMD_WPE_ENABLED
    if (!force.is_short_range_nep()) {
      PRINT_INPUT_ERROR("mc requires a short-range energy NEP without dftd3.");
    }
#endif
    const auto type = integrate.get_type();
    if (has_variable_composition && type == EnsembleType::MSST) {
      PRINT_INPUT_ERROR("SGC and VCSGC are incompatible with MSST.");
    }
    if (is_pimd(type)) {
      PRINT_INPUT_ERROR("mc is incompatible with PIMD, RPMD, and TRPMD within a run.");
    }
    if (
      type == EnsembleType::TI || type == EnsembleType::TI_SPRING || type == EnsembleType::TI_RS ||
      type == EnsembleType::TI_AS || type == EnsembleType::TI_LIQUID ||
      type == EnsembleType::TI_NEP) {
      PRINT_INPUT_ERROR(
        "mc is incompatible with thermodynamic integration ensembles within a run.");
    }
    if (force.get_number_of_potentials() != 1) {
      PRINT_INPUT_ERROR("mc requires exactly one potential command.");
    }
    for (const auto& action : actions_) {
      const auto& action_name = action->action_name;
      if (
        action_name == "dump_dipole" || action_name == "dump_polarizability" ||
        action_name == "compute_extrapolation" || action_name == "compute_dos" ||
        action_name == "compute_ic" || action_name == "compute_gkma" ||
        action_name == "compute_hnema" || action_name == "compute_hnemdec" ||
        action_name == "compute_hnemd" || action_name == "compute_hac" ||
        action_name == "compute_msd" || action_name == "compute_sdc" ||
        action_name == "compute_shc" || action_name == "compute_viscosity" ||
        action_name == "compute_lsqt" || action_name == "plumed" || action_name == "add_spring") {
        PRINT_INPUT_ERROR((action_name + " is incompatible with mc within a run.").c_str());
      }
    }
  }
  if (has_deform && has_enhanced_sampling) {
    PRINT_INPUT_ERROR("Enhanced sampling V1A does not support box deformation.");
  }

  if (has_indenter) {
    for (const auto& action_name : action_names) {
      if (
        action_name == "deform" || action_name == "mc" || action_name == "enhanced_sampling" ||
        action_name == "plumed" || action_name == "compute_hnemd" ||
        action_name == "compute_hnemdec" || action_name == "compute_hnema") {
        PRINT_INPUT_ERROR("add_indenter is incompatible with deform, mc, enhanced_sampling, "
                          "plumed, and HNEMD methods.");
      }
    }
  }

  if (number_of_modal_methods > 1) {
    PRINT_INPUT_ERROR("There are multiple modal_analysis keywords within one run.");
  }
  if (number_of_hnemd_methods > 1) {
    PRINT_INPUT_ERROR("Cannot have more than one HNEMD method within one run.");
  }

  for (const auto& action_name : action_names) {
    if (
      adaptive_time_step && (action_name == "compute_msd" || action_name == "compute_sdc" ||
                             action_name == "compute_dos" || action_name == "compute_ic" ||
                             action_name == "compute_hac" || action_name == "compute_viscosity" ||
                             action_name == "compute_shc" || action_name == "compute_gkma" ||
                             action_name == "compute_hnema" || action_name == "compute_hnemd" ||
                             action_name == "compute_hnemdec" || action_name == "compute_dpdt")) {
      PRINT_INPUT_ERROR((action_name + " requires a fixed time step.").c_str());
    }
    if (
      (action_name == "compute_hac" || action_name == "compute_viscosity" ||
       action_name == "compute_ic" || action_name == "compute_hnemd" ||
       action_name == "compute_hnema" || action_name == "compute_hnemdec") &&
      !integrate.has_reference_temperature()) {
      PRINT_INPUT_ERROR(
        (action_name + " requires a valid reference temperature from a thermostatted ensemble.")
          .c_str());
    }
    if (
      has_hnemd_force &&
      (action_name == "add_force" || action_name == "add_efield" || action_name == "add_spring" ||
       action_name == "add_random_force" || action_name == "electron_stop" ||
       action_name == "plumed" || action_name == "enhanced_sampling")) {
      PRINT_INPUT_ERROR((action_name + " is incompatible with HNEMD/HNEMA within a run.").c_str());
    }
  }
}

Measure::Step Measure::plan(int step)
{
  auto& cutoff = sample_.structure_cutoff();
  cutoff = 0.0;
  Step result;
  samples_.clear();
  for (const auto& action : actions_) {
    if (!action->samples(step))
      continue;
    samples_.push_back(action.get());
    cutoff = std::max(cutoff, action->structure_cutoff());
    result.sync_atoms |= action->needs_atom_sync(step);
    result.thermo |= action->reads_thermo();
    result.unwrapped |= action->needs_unwrapped_position(step);
  }
  return result;
}

void Measure::pre_run(
  const int number_of_steps,
  const double time_step,
  const bool adaptive_time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  sample_.bind(atom.partitions);
  check_compatibility(adaptive_time_step, integrate, group, force);
  samples_.reserve(actions_.size());
  for (auto& action : actions_) {
    action->bind(sample_);
    action->pre_run(number_of_steps, time_step, integrate, group, atom, box, force);
    const auto phase = action->update_phase();
    if (phase == Action::Update::Position)
      positions_.push_back(action.get());
    else if (phase == Action::Update::BeforeForce)
      before_force_.push_back(action.get());
    else if (phase == Action::Update::AfterForce)
      after_force_.push_back(action.get());
    sample_.synchronize();
  }
  integrate.set_force_actions(after_force_);
}

void Measure::setup_force(
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto* action : after_force_) {
    action->setup_force(time_step, integrate, group, atom, box, force);
    sample_.synchronize();
  }
}

void Measure::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box)
{
  for (auto& action : actions_) {
    action->post_run(number_of_steps, time_step, integrate, atom, box);
    sample_.synchronize();
  }
  samples_.clear();
  positions_.clear();
  before_force_.clear();
  after_force_.clear();
  actions_.clear();
  sample_ = Measure_Sample{};
  potential_evaluator_.reset();
}

void Measure::end_of_step(
  const int number_of_steps,
  const int step,
  const double global_time,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if (samples_.empty())
    return;
  sample_.begin();
  const auto type = integrate.get_type();
  if (
    !sample_.multigpu() && sample_.structure_cutoff() > 0 && !has_updates() &&
    force.get_number_of_potentials() == 1 &&
    (type == EnsembleType::NVE || type == EnsembleType::NVT_LAN || type == EnsembleType::TI_LIQUID))
    sample_.use_candidates(force.sampled_neighbors(sample_.structure_cutoff()));
  for (auto* action : samples_) {
    action->end_of_step(
      number_of_steps, step, global_time, integrate, group, atom, box, thermo, force);
    if (action->sync_after_end_of_step())
      sample_.synchronize();
  }
}

void Measure::post_integrate1(
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto* action : positions_) {
    action->post_integrate1(step, time_step, integrate, group, atom, box, force);
  }
}

void Measure::pre_force(
  const int number_of_steps,
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto* action : before_force_) {
    action->pre_force(number_of_steps, step, time_step, integrate, group, atom, box, force);
  }
}

void Measure::post_force(
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto* action : after_force_)
    action->post_force(step, time_step, integrate, group, atom, box, force);
  if (sample_.multigpu())
    sample_.multigpu()->finish_updates(!after_force_.empty());
}
