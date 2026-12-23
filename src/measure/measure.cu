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
The driver class dealing with measurement.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "add_efield.cuh"
#include "add_force.cuh"
#include "add_indenter.cuh"
#include "add_random_force.cuh"
#include "add_spring.cuh"
#include "compute.cuh"
#include "compute_chunk.cuh"
#include "compute_cmass.cuh"
#include "compute_dpdt.cuh"
#include "compute_es.cuh"
#include "compute_react_count.cuh"
#include "deform.cuh"
#include "dos.cuh"
#include "electron_stop.cuh"
#include "force/force.cuh"
#include "force/nep_spin/mfield.cuh"
#include "integrate/integrate.cuh"
#include "mc/mc.cuh"
#include "measure.cuh"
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
#include "measure/observer/active.cuh"
#include "measure/observer/dump_observer.cuh"
#include "measure/structure/adf.cuh"
#include "measure/structure/angular_rdf.cuh"
#include "measure/structure/cluster.cuh"
#include "measure/structure/cna.cuh"
#include "measure/structure/orientorder.cuh"
#include "measure/structure/rdf.cuh"
#include "measure/structure/sro.cuh"
#include "measure/structure/xrd.cuh"
#include "measure/transport/hac.cuh"
#include "measure/transport/hnemd_kappa.cuh"
#include "measure/transport/hnemdec_kappa.cuh"
#include "measure/transport/iron_conductivity.cuh"
#include "measure/transport/lsqt.cuh"
#include "measure/transport/modal_analysis.cuh"
#include "measure/transport/msd.cuh"
#include "measure/transport/sdc.cuh"
#include "measure/transport/shc.cuh"
#include "measure/transport/viscosity.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "plumed.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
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

bool Measure::parse_action(
  const std::vector<std::string>& tokens,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  const std::string& first_potential_filename,
  const RunInput& run_input,
  Force& force)
{
  const int number_of_types = static_cast<int>(atom.type_symbols.size());
  if (tokens[0] == "dump_thermo") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Thermo(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_position") {
    PRINT_INPUT_ERROR("dump_position has been removed. "
                      "Use dump_xyz <interval> <filename> instead.");
  } else if (tokens[0] == "dump_netcdf") {
#ifdef USE_NETCDF
    std::unique_ptr<Action> action;
    action.reset(
      new DUMP_NETCDF(tokens, group, atom, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
#else
    PRINT_INPUT_ERROR("dump_netcdf is available only when USE_NETCDF flag is set.\n");
#endif
  } else if (tokens[0] == "plumed") {
#ifdef USE_PLUMED
    std::unique_ptr<Action> action;
    action.reset(new PLUMED(tokens));
    actions_.emplace_back(std::move(action));
#else
    PRINT_INPUT_ERROR("plumed is available only when USE_PLUMED flag is set.\n");
#endif
  } else if (tokens[0] == "enhanced_sampling") {
    std::unique_ptr<Action> action;
    action.reset(new EnhancedSamplingAction(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_restart") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Restart(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_velocity") {
    PRINT_INPUT_ERROR("dump_velocity has been removed. "
                      "Use dump_xyz <interval> <filename> velocity instead.");
  } else if (tokens[0] == "dump_force") {
    PRINT_INPUT_ERROR("dump_force has been removed. "
                      "Use dump_xyz <interval> <filename> force instead.");
  } else if (tokens[0] == "dump_exyz") {
    PRINT_INPUT_ERROR("dump_exyz has been removed. "
                      "Use dump_xyz <interval> <filename> velocity force potential instead.");
  } else if (tokens[0] == "dump_xyz") {
    std::unique_ptr<Action> action;
    action.reset(
      new Dump_XYZ(tokens, group, atom, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_cg") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_CG(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_beads") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Beads(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_observer") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Observer(tokens, atom, run_input, get_potential_evaluator(), force));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_shock_nemd") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Shock_NEMD(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_dipole") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Dipole(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_polarizability") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Polarizability(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "active") {
    std::unique_ptr<Action> action;
    action.reset(new Active(tokens, atom, run_input, get_potential_evaluator(), force));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_extrapolation") {
    std::unique_ptr<Action> action;
    action.reset(new Extrapolation(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_dos") {
    std::unique_ptr<Action> action;
    action.reset(new DOS(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_sdc") {
    std::unique_ptr<Action> action;
    action.reset(new SDC(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_msd") {
    std::unique_ptr<Action> action;
    action.reset(new MSD(tokens, group, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_cmass") {
    actions_.emplace_back(std::make_unique<ComputeCmass>(tokens, group, atom));
  } else if (tokens[0] == "compute_ic") {
    std::unique_ptr<Action> action;
    action.reset(new IC(tokens, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_rdf") {
    std::unique_ptr<Action> action;
    action.reset(new RDF(tokens, atom.cpu_type_size));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_sro") {
    std::unique_ptr<Action> action;
    action.reset(new SRO(tokens, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_cna") {
    std::unique_ptr<Action> action;
    action.reset(new CNA(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_xrd") {
    actions_.emplace_back(new XRD(tokens, group));
  } else if (tokens[0] == "compute_adf") {
    std::unique_ptr<Action> action;
    action.reset(new ADF(tokens, box, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_orientorder") {
    std::unique_ptr<Action> action;
    action.reset(new OrientOrder(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_cluster") {
    actions_.emplace_back(std::make_unique<Cluster>(tokens, group, atom));
  } else if (tokens[0] == "compute_angular_rdf") {
    std::unique_ptr<Action> action;
    action.reset(new AngularRDF(tokens, box, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_dpdt") {
    std::unique_ptr<Action> action;
    action.reset(new Compute_dpdt(tokens, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_es") {
    std::unique_ptr<Action> action;
    action.reset(new Compute_es(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hac") {
    std::unique_ptr<Action> action;
    action.reset(new HAC(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_viscosity") {
    std::unique_ptr<Action> action;
    action.reset(new Viscosity(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hnemd") {
    std::unique_ptr<Action> action;
    action.reset(new HNEMD(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hnemdec") {
    std::unique_ptr<Action> action;
    action.reset(new HNEMDEC(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_shc") {
    std::unique_ptr<Action> action;
    action.reset(new SHC(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_gkma") {
    std::unique_ptr<Action> action;
    action.reset(new MODAL_ANALYSIS(tokens, number_of_types, 0));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hnema") {
    std::unique_ptr<Action> action;
    action.reset(new MODAL_ANALYSIS(tokens, number_of_types, 1));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "deform") {
    Deform* deform = new Deform(tokens);
    integrate.set_deform(
      deform->get_deform_x(),
      deform->get_deform_y(),
      deform->get_deform_z(),
      deform->get_deform_xy(),
      deform->get_deform_xz(),
      deform->get_deform_yz());
    std::unique_ptr<Action> action;
    action.reset(deform);
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_chunk") {
    std::unique_ptr<Action> action;
    action.reset(new ComputeChunk(tokens, box));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_react_count") {
    std::unique_ptr<Action> action;
    action.reset(new ComputeReactCount(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute") {
    std::unique_ptr<Action> action;
    action.reset(new Compute(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "electron_stop") {
    std::unique_ptr<Action> action;
    action.reset(new Electron_Stop(tokens, atom.number_of_atoms, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_random_force") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Random_Force(tokens, atom.number_of_atoms));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_force") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Force(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_indenter") {
    auto indenter = std::make_unique<Add_Indenter>(tokens, group);
    for (const auto& action : actions_) {
      if (
        action->action_name == "add_indenter" &&
        static_cast<const Add_Indenter&>(*action).get_filename() == indenter->get_filename()) {
        PRINT_INPUT_ERROR("add_indenter output filenames must be distinct within a run.");
      }
    }
    actions_.emplace_back(std::move(indenter));
  } else if (tokens[0] == "add_spring") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Spring(tokens, group, atom));
    unwrapped_after_force_ = true;
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_mfield") {
    std::unique_ptr<Action> action(new Spin_Magnetic_Field(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_efield") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Efield(tokens, group, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "mc") {
    std::unique_ptr<Action> action;
    action.reset(new MC(tokens, group, atom, first_potential_filename));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_lsqt") {
    std::unique_ptr<Action> action;
    action.reset(new LSQT(tokens));
    actions_.emplace_back(std::move(action));
  } else {
    return false;
  }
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
    // These actions may be specified multiple times within a run.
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
    if (action->action_name == "mc") {
      has_mc = true;
      const auto& mc = static_cast<const MC&>(*action);
      has_variable_composition = mc.changes_composition();
      if (!has_variable_composition && integrate.get_fixed_group() >= 0) {
        const auto& fixed = group[integrate.get_fixed_grouping_method()];
        bool has_fixed = false;
        bool has_mobile = false;
        for (size_t n = 0; n < fixed.cpu_label.size(); ++n) {
          if (
            mc.get_grouping_method() >= 0 &&
            group[mc.get_grouping_method()].cpu_label[n] != mc.get_group_id()) {
            continue;
          }
          if (fixed.cpu_label[n] == integrate.get_fixed_group()) {
            has_fixed = true;
          } else {
            has_mobile = true;
          }
          if (has_fixed && has_mobile) {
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
                             action_name == "compute_hnemdec")) {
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
  sample_.structure_cutoff = 0.0;
  Step result;
  for (const auto& action : actions_) {
    if (!action->samples(step))
      continue;
    if (action->structure_cutoff() > sample_.structure_cutoff)
      sample_.structure_cutoff = action->structure_cutoff();
    result.atoms |= action->reads_atoms();
    result.thermo |= action->reads_thermo();
    result.unwrapped |= action->needs_unwrapped_position(step);
  }
  return result;
}

void Measure::bind(MultiGPU& multigpu)
{
  multigpu_ = multigpu.distributed() ? &multigpu : nullptr;
  sample_.bind(multigpu_);
  for (auto& action : actions_)
    action->bind(multigpu, sample_);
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
  check_compatibility(adaptive_time_step, integrate, group, force);
  for (auto& action : actions_) {
    action->pre_run(number_of_steps, time_step, integrate, group, atom, box, force);
    if (multigpu_)
      multigpu_->synchronize();
  }
}

void Measure::setup_force(
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto& action : actions_) {
    action->setup_force(time_step, integrate, group, atom, box, force);
    if (multigpu_)
      multigpu_->synchronize();
  }
}

void Measure::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box)
{
  for (auto& action : actions_) {
    action->post_run(number_of_steps, time_step, integrate, atom, box);
    if (multigpu_)
      multigpu_->synchronize();
  }
  actions_.clear();
  unwrapped_after_force_ = false;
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
  sample_.begin();
  for (auto& action : actions_) {
    if (!action->samples(step))
      continue;
    action->end_of_step(
      number_of_steps, step, global_time, integrate, group, atom, box, thermo, force);
    if (multigpu_ && action->sync_after_end_of_step())
      multigpu_->synchronize();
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
  for (auto& action : actions_) {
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
  for (auto& action : actions_) {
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
  for (auto& action : actions_) {
    action->post_force(step, time_step, integrate, group, atom, box, force);
    if (multigpu_ && action->sync_after_post_force())
      multigpu_->synchronize();
  }
}
