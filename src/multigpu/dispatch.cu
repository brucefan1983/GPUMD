#include "force/force.cuh"
#include "integrate/spin/spin_ensemble.cuh"
#include "multigpu.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"

bool Force::uses_partition_labels(const std::string& model)
{
  return model == "nep_ilp" || model == "sw_ilp" || model == "tersoff_ilp";
}

bool Force::supports_partitions(const std::string& model)
{
  return model == "molecular" || uses_partition_labels(model) ||
         supports_partition_direction(model);
}

bool Force::supports_partition_direction(const std::string& model)
{
  return model == "nep" || model == "nep_temperature" || model == "nep_spin" || model == "qnep1" ||
         model == "qnep2" || model == "qnep3" || model == "nep_vdw" || model == "qnep3_vdw" ||
         model == "lj" || model == "sw" || model == "tersoff_1988" || model == "tersoff_1989" ||
         model == "eam_zhou_2004" || model == "eam_dai_2006" || model == "eam/alloy" ||
         model == "adp" || model == "meam" || model == "fcp" || model == "reaxff";
}

#ifndef GPUMD_WPE_ENABLED
static bool supports_distributed_command(const std::vector<std::string>& tokens)
{
  const auto& key = tokens[0];
  if (key == "ensemble" && tokens.size() >= 2) {
    for (const char* name :
         {"nve",         "nvt_ber",       "nvt_bdp",        "nvt_nhc",     "nvt_lan",   "nvt_bao",
          "npt_ber",     "npt_scr",       "nvt_mttk",       "npt_mttk",    "nph_mttk",  "heat_lan",
          "heat_bdp",    "heat_nhc",      "heat_nhc_power", "heat_hybrid", "msst",      "nphug",
          "wall_piston", "wall_harmonic", "wall_mirror",    "ti",          "ti_spring", "ti_as",
          "ti_rs",       "ti_liquid",     "ti_nep",         "nvt_qtb",     "npt_qtb",   "ttm",
          "heat_ttm"}) {
      if (tokens[1] == name)
        return true;
    }
    return Spin_Ensemble::supports(tokens[1]);
  }
  if (key == "minimize" && tokens.size() >= 2)
    return tokens[1] == "sd" || tokens[1] == "fire" || tokens[1] == "spin_fire";
  for (const char* name :
       {"potential",
        "potential_mode",
        "dftd3",
        "kspace",
        "compute_dpdt",
        "add_mfield",
        "dump_cg",
        "compute_react_count",
        "enhanced_sampling",
        "plumed",
        "active",
        "dump_observer",
        "compute_extrapolation",
        "dump_dipole",
        "dump_polarizability",
        "compute_gkma",
        "compute_hnema",
        "velocity",
        "velocity_ramp",
        "correct_velocity",
        "ensemble",
        "fix",
        "move",
        "minimize",
        "run",
        "time_step",
        "change_box",
        "deform",
        "dump_thermo",
        "dump_restart",
        "dump_xyz",
        "dump_netcdf",
        "dump_shock_nemd",
        "compute",
        "compute_chunk",
        "compute_cmass",
        "compute_ic",
        "compute_dos",
        "compute_sdc",
        "compute_msd",
        "compute_hac",
        "compute_hnemd",
        "compute_hnemdec",
        "compute_shc",
        "compute_viscosity",
        "compute_rdf",
        "compute_adf",
        "compute_angular_rdf",
        "compute_sro",
        "compute_cna",
        "compute_orientorder",
        "compute_cluster",
        "compute_xrd",
        "add_force",
        "add_random_force",
        "add_spring",
        "add_indenter",
        "add_efield",
        "electron_stop"}) {
    if (key == name)
      return true;
  }
  return false;
}

#endif
static std::string single_gpu_reason(const RunInput& run_input, const Box& box)
{
#ifdef GPUMD_WPE_ENABLED
  return "WPE";
#else
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty() || tokens[0] == "replicate")
      continue;
    const auto& key = tokens[0];
    if (!supports_distributed_command(tokens)) {
      if ((key == "ensemble" || key == "minimize") && tokens.size() > 1)
        return key + " " + tokens[1];
      return key;
    }
    if (key == "potential" && tokens.size() >= 2) {
      const auto model = get_potential_model(get_compact_nep_filename(tokens[1]));
      if (!Force::supports_partitions(model))
        return "potential " + model;
    } else if (key == "active" || key == "dump_observer") {
      for (size_t i = key == "active" ? 6 : 5; i < tokens.size(); ++i) {
        const auto model = get_potential_model(tokens[i]);
        if (!Force::supports_partitions(model))
          return key + " model " + model;
      }
    } else if (key == "ensemble" && tokens.size() >= 2 && tokens[1] == "ti_nep") {
      for (size_t i = 2; i + 1 < tokens.size(); i += 2) {
        if (tokens[i] == "nep2") {
          const auto model = get_potential_model(tokens[i + 1]);
          if (!Force::supports_partitions(model))
            return "ti_nep model " + model;
        }
      }
    }
  }
  if (!box.pbc_x && !box.pbc_y && !box.pbc_z)
    return "no periodic direction";
  return {};
#endif
}

int MultiGPU::select_partitions(int partitions, const RunInput& run_input, const Box& box)
{
  if (partitions > 1) {
    const auto reason = single_gpu_reason(run_input, box);
    if (!reason.empty()) {
      printf("Using GPU 0 only: %s.\n", reason.c_str());
      partitions = 1;
    }
  }
  return partitions;
}

void MultiGPU::parse_direction(std::vector<std::string>& tokens)
{
#ifndef GPUMD_WPE_ENABLED
  if (tokens.size() == 3 && Force::supports_partition_direction(get_potential_model(tokens[1]))) {
    set_direction(tokens[2]);
    tokens.resize(2);
  }
#endif
}
