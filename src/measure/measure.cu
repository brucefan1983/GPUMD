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

enum class Action_Kind {
  Other,
  DumpThermo,
  DumpNetcdf,
  Plumed,
  EnhancedSampling,
  DumpRestart,
  DumpXyz,
  DumpCg,
  DumpObserver,
  DumpShockNemd,
  DumpDipole,
  DumpPolarizability,
  Active,
  ComputeExtrapolation,
  ComputeDos,
  ComputeSdc,
  ComputeMsd,
  ComputeCmass,
  ComputeIc,
  ComputeRdf,
  ComputeSro,
  ComputeCna,
  ComputeXrd,
  ComputeAdf,
  ComputeOrientorder,
  ComputeCluster,
  ComputeAngularRdf,
  ComputeDpdt,
  ComputeHac,
  ComputeViscosity,
  ComputeHnemd,
  ComputeHnemdec,
  ComputeShc,
  ComputeGkma,
  ComputeHnema,
  Deform,
  ComputeChunk,
  ComputeReactCount,
  Compute,
  ElectronStop,
  AddRandomForce,
  AddForce,
  AddIndenter,
  AddSpring,
  AddMfield,
  AddEfield,
};

static Action_Kind partition_action(const std::string& name)
{
  struct Entry {
    const char* name;
    Action_Kind kind;
  };
  static const Entry entries[] = {
    {"dump_thermo", Action_Kind::DumpThermo},
    {"dump_netcdf", Action_Kind::DumpNetcdf},
    {"plumed", Action_Kind::Plumed},
    {"enhanced_sampling", Action_Kind::EnhancedSampling},
    {"dump_restart", Action_Kind::DumpRestart},
    {"dump_xyz", Action_Kind::DumpXyz},
    {"dump_cg", Action_Kind::DumpCg},
    {"dump_observer", Action_Kind::DumpObserver},
    {"dump_shock_nemd", Action_Kind::DumpShockNemd},
    {"dump_dipole", Action_Kind::DumpDipole},
    {"dump_polarizability", Action_Kind::DumpPolarizability},
    {"active", Action_Kind::Active},
    {"compute_extrapolation", Action_Kind::ComputeExtrapolation},
    {"compute_dos", Action_Kind::ComputeDos},
    {"compute_sdc", Action_Kind::ComputeSdc},
    {"compute_msd", Action_Kind::ComputeMsd},
    {"compute_cmass", Action_Kind::ComputeCmass},
    {"compute_ic", Action_Kind::ComputeIc},
    {"compute_rdf", Action_Kind::ComputeRdf},
    {"compute_sro", Action_Kind::ComputeSro},
    {"compute_cna", Action_Kind::ComputeCna},
    {"compute_xrd", Action_Kind::ComputeXrd},
    {"compute_adf", Action_Kind::ComputeAdf},
    {"compute_orientorder", Action_Kind::ComputeOrientorder},
    {"compute_cluster", Action_Kind::ComputeCluster},
    {"compute_angular_rdf", Action_Kind::ComputeAngularRdf},
    {"compute_dpdt", Action_Kind::ComputeDpdt},
    {"compute_hac", Action_Kind::ComputeHac},
    {"compute_viscosity", Action_Kind::ComputeViscosity},
    {"compute_hnemd", Action_Kind::ComputeHnemd},
    {"compute_hnemdec", Action_Kind::ComputeHnemdec},
    {"compute_shc", Action_Kind::ComputeShc},
    {"compute_gkma", Action_Kind::ComputeGkma},
    {"compute_hnema", Action_Kind::ComputeHnema},
    {"deform", Action_Kind::Deform},
    {"compute_chunk", Action_Kind::ComputeChunk},
    {"compute_react_count", Action_Kind::ComputeReactCount},
    {"compute", Action_Kind::Compute},
    {"electron_stop", Action_Kind::ElectronStop},
    {"add_random_force", Action_Kind::AddRandomForce},
    {"add_force", Action_Kind::AddForce},
    {"add_indenter", Action_Kind::AddIndenter},
    {"add_spring", Action_Kind::AddSpring},
    {"add_mfield", Action_Kind::AddMfield},
    {"add_efield", Action_Kind::AddEfield},
  };
  for (const auto& entry : entries)
    if (name == entry.name)
      return entry.kind;
  return Action_Kind::Other;
}

bool Measure::supports_partitions(const std::string& name)
{
  return partition_action(name) != Action_Kind::Other;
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
  const auto kind = partition_action(tokens[0]);
  const int number_of_types = static_cast<int>(atom.type_symbols.size());
  if (kind == Action_Kind::DumpThermo) {
    actions_.emplace_back(std::make_unique<Dump_Thermo>(tokens));
  } else if (tokens[0] == "dump_position") {
    PRINT_INPUT_ERROR("dump_position has been removed. "
                      "Use dump_xyz <interval> <filename> instead.");
  } else if (kind == Action_Kind::DumpNetcdf) {
#ifdef USE_NETCDF
    actions_.emplace_back(std::make_unique<DUMP_NETCDF>(
      tokens, group, atom, is_nep_charge_potential(first_potential_filename)));
#else
    PRINT_INPUT_ERROR("dump_netcdf is available only when USE_NETCDF flag is set.\n");
#endif
  } else if (kind == Action_Kind::Plumed) {
#ifdef USE_PLUMED
    actions_.emplace_back(std::make_unique<PLUMED>(tokens));
#else
    PRINT_INPUT_ERROR("plumed is available only when USE_PLUMED flag is set.\n");
#endif
  } else if (kind == Action_Kind::EnhancedSampling) {
    actions_.emplace_back(std::make_unique<EnhancedSamplingAction>(tokens));
  } else if (kind == Action_Kind::DumpRestart) {
    actions_.emplace_back(std::make_unique<Dump_Restart>(tokens));
  } else if (tokens[0] == "dump_velocity") {
    PRINT_INPUT_ERROR("dump_velocity has been removed. "
                      "Use dump_xyz <interval> <filename> velocity instead.");
  } else if (tokens[0] == "dump_force") {
    PRINT_INPUT_ERROR("dump_force has been removed. "
                      "Use dump_xyz <interval> <filename> force instead.");
  } else if (tokens[0] == "dump_exyz") {
    PRINT_INPUT_ERROR("dump_exyz has been removed. "
                      "Use dump_xyz <interval> <filename> velocity force potential instead.");
  } else if (kind == Action_Kind::DumpXyz) {
    actions_.emplace_back(std::make_unique<Dump_XYZ>(
      tokens, group, atom, is_nep_charge_potential(first_potential_filename)));
  } else if (kind == Action_Kind::DumpCg) {
    actions_.emplace_back(std::make_unique<Dump_CG>(tokens, group));
  } else if (tokens[0] == "dump_beads") {
    actions_.emplace_back(std::make_unique<Dump_Beads>(tokens));
  } else if (kind == Action_Kind::DumpObserver) {
    actions_.emplace_back(
      std::make_unique<Dump_Observer>(tokens, atom, run_input, get_potential_evaluator(), force));
  } else if (kind == Action_Kind::DumpShockNemd) {
    actions_.emplace_back(std::make_unique<Dump_Shock_NEMD>(tokens));
  } else if (kind == Action_Kind::DumpDipole) {
    actions_.emplace_back(std::make_unique<Dump_Dipole>(tokens));
  } else if (kind == Action_Kind::DumpPolarizability) {
    actions_.emplace_back(std::make_unique<Dump_Polarizability>(tokens));
  } else if (kind == Action_Kind::Active) {
    actions_.emplace_back(
      std::make_unique<Active>(tokens, atom, run_input, get_potential_evaluator(), force));
  } else if (kind == Action_Kind::ComputeExtrapolation) {
    actions_.emplace_back(std::make_unique<Extrapolation>(tokens));
  } else if (kind == Action_Kind::ComputeDos) {
    actions_.emplace_back(std::make_unique<DOS>(tokens, group));
  } else if (kind == Action_Kind::ComputeSdc) {
    actions_.emplace_back(std::make_unique<SDC>(tokens, group));
  } else if (kind == Action_Kind::ComputeMsd) {
    actions_.emplace_back(std::make_unique<MSD>(tokens, group, atom));
  } else if (kind == Action_Kind::ComputeCmass) {
    actions_.emplace_back(std::make_unique<ComputeCmass>(tokens, group, atom));
  } else if (kind == Action_Kind::ComputeIc) {
    actions_.emplace_back(std::make_unique<IC>(tokens, atom));
  } else if (kind == Action_Kind::ComputeRdf) {
    actions_.emplace_back(std::make_unique<RDF>(tokens, atom.cpu_type_size));
  } else if (kind == Action_Kind::ComputeSro) {
    actions_.emplace_back(std::make_unique<SRO>(tokens, atom));
  } else if (kind == Action_Kind::ComputeCna) {
    actions_.emplace_back(std::make_unique<CNA>(tokens, group));
  } else if (kind == Action_Kind::ComputeXrd) {
    actions_.emplace_back(std::make_unique<XRD>(tokens, group));
  } else if (kind == Action_Kind::ComputeAdf) {
    actions_.emplace_back(std::make_unique<ADF>(tokens, box, number_of_types));
  } else if (kind == Action_Kind::ComputeOrientorder) {
    actions_.emplace_back(std::make_unique<OrientOrder>(tokens));
  } else if (kind == Action_Kind::ComputeCluster) {
    actions_.emplace_back(std::make_unique<Cluster>(tokens, group, atom));
  } else if (kind == Action_Kind::ComputeAngularRdf) {
    actions_.emplace_back(std::make_unique<AngularRDF>(tokens, box, number_of_types));
  } else if (kind == Action_Kind::ComputeDpdt) {
    actions_.emplace_back(
      std::make_unique<Compute_dpdt>(tokens, is_nep_charge_potential(first_potential_filename)));
  } else if (tokens[0] == "compute_es") {
    actions_.emplace_back(std::make_unique<Compute_es>(tokens));
  } else if (kind == Action_Kind::ComputeHac) {
    actions_.emplace_back(std::make_unique<HAC>(tokens));
  } else if (kind == Action_Kind::ComputeViscosity) {
    actions_.emplace_back(std::make_unique<Viscosity>(tokens));
  } else if (kind == Action_Kind::ComputeHnemd) {
    actions_.emplace_back(std::make_unique<HNEMD>(tokens));
  } else if (kind == Action_Kind::ComputeHnemdec) {
    actions_.emplace_back(std::make_unique<HNEMDEC>(tokens));
  } else if (kind == Action_Kind::ComputeShc) {
    actions_.emplace_back(std::make_unique<SHC>(tokens, group));
  } else if (kind == Action_Kind::ComputeGkma) {
    actions_.emplace_back(std::make_unique<MODAL_ANALYSIS>(tokens, number_of_types, 0));
  } else if (kind == Action_Kind::ComputeHnema) {
    actions_.emplace_back(std::make_unique<MODAL_ANALYSIS>(tokens, number_of_types, 1));
  } else if (kind == Action_Kind::Deform) {
    auto deform = std::make_unique<Deform>(tokens);
    integrate.set_deform(
      deform->get_deform_x(),
      deform->get_deform_y(),
      deform->get_deform_z(),
      deform->get_deform_xy(),
      deform->get_deform_xz(),
      deform->get_deform_yz());
    actions_.emplace_back(std::move(deform));
  } else if (kind == Action_Kind::ComputeChunk) {
    actions_.emplace_back(std::make_unique<ComputeChunk>(tokens, box));
  } else if (kind == Action_Kind::ComputeReactCount) {
    actions_.emplace_back(std::make_unique<ComputeReactCount>(tokens));
  } else if (kind == Action_Kind::Compute) {
    actions_.emplace_back(std::make_unique<Compute>(tokens, group));
  } else if (kind == Action_Kind::ElectronStop) {
    actions_.emplace_back(
      std::make_unique<Electron_Stop>(tokens, atom.number_of_atoms, number_of_types));
  } else if (kind == Action_Kind::AddRandomForce) {
    actions_.emplace_back(std::make_unique<Add_Random_Force>(tokens, atom.number_of_atoms));
  } else if (kind == Action_Kind::AddForce) {
    actions_.emplace_back(std::make_unique<Add_Force>(tokens, group));
  } else if (kind == Action_Kind::AddIndenter) {
    auto indenter = std::make_unique<Add_Indenter>(tokens, group);
    for (const auto& action : actions_) {
      if (
        action->action_name == "add_indenter" &&
        static_cast<const Add_Indenter&>(*action).get_filename() == indenter->get_filename()) {
        PRINT_INPUT_ERROR("add_indenter output filenames must be distinct within a run.");
      }
    }
    actions_.emplace_back(std::move(indenter));
  } else if (kind == Action_Kind::AddSpring) {
    actions_.emplace_back(std::make_unique<Add_Spring>(tokens, group, atom));
    unwrapped_after_force_ = true;
  } else if (kind == Action_Kind::AddMfield) {
    actions_.emplace_back(std::make_unique<Spin_Magnetic_Field>(tokens, group));
  } else if (kind == Action_Kind::AddEfield) {
    actions_.emplace_back(std::make_unique<Add_Efield>(
      tokens, group, is_nep_charge_potential(first_potential_filename)));
  } else if (tokens[0] == "mc") {
    actions_.emplace_back(std::make_unique<MC>(tokens, group, atom, first_potential_filename));
  } else if (tokens[0] == "compute_lsqt") {
    actions_.emplace_back(std::make_unique<LSQT>(tokens));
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
