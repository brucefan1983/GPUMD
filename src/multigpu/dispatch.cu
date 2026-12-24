#include "force/single_potential.cuh"
#include "integrate/integrate.cuh"
#include "multigpu.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/run_input.cuh"

#ifndef GPUMD_WPE_ENABLED
static bool supports_distributed_command(const std::vector<std::string>& tokens)
{
  const auto& key = tokens[0];
  if (key == "ensemble" && tokens.size() >= 2)
    return Integrate::supports_partitions(tokens[1]);
  if (key == "minimize" && tokens.size() >= 2)
    return tokens[1] == "sd" || tokens[1] == "fire" || tokens[1] == "spin_fire";
  static const char* const supported[] = {
    "potential",
    "potential_mode",
    "dftd3",
    "kspace",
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
    "dump_thermo",
    "dump_netcdf",
    "plumed",
    "enhanced_sampling",
    "dump_restart",
    "dump_xyz",
    "dump_cg",
    "dump_observer",
    "dump_shock_nemd",
    "dump_dipole",
    "dump_polarizability",
    "active",
    "compute_extrapolation",
    "compute_dos",
    "compute_sdc",
    "compute_msd",
    "compute_cmass",
    "compute_ic",
    "compute_rdf",
    "compute_sro",
    "compute_cna",
    "compute_xrd",
    "compute_adf",
    "compute_orientorder",
    "compute_cluster",
    "compute_angular_rdf",
    "compute_dpdt",
    "compute_hac",
    "compute_viscosity",
    "compute_hnemd",
    "compute_hnemdec",
    "compute_shc",
    "compute_gkma",
    "compute_hnema",
    "deform",
    "compute_chunk",
    "compute_react_count",
    "compute",
    "electron_stop",
    "add_random_force",
    "add_force",
    "add_indenter",
    "add_spring",
    "add_mfield",
    "add_efield"};
  for (const auto* command : supported)
    if (key == command)
      return true;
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
      const auto model = read_potential_model(get_compact_nep_filename(tokens[1]));
      if (model.layout == Potential_Model::Single)
        return "potential " + model.name;
    } else if (key == "active" || key == "dump_observer") {
      const auto primary = read_potential_model(get_first_potential_filename(run_input));
      if (primary.type != Potential_Model::Nep || run_input.contains("dftd3"))
        return key + " primary model";
      for (size_t i = key == "active" ? 6 : 5; i < tokens.size(); ++i) {
        const auto model = read_potential_model(tokens[i]);
        if (model.type != Potential_Model::Nep)
          return key + " auxiliary model";
      }
    } else if (key == "ensemble" && tokens.size() >= 2 && tokens[1] == "ti_nep") {
      for (size_t i = 2; i + 1 < tokens.size(); i += 2) {
        if (tokens[i] == "nep2") {
          const auto model = read_potential_model(tokens[i + 1]);
          if (model.type != Potential_Model::Nep || run_input.contains("dftd3"))
            return "ti_nep auxiliary model";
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
  if (tokens.size() != 3)
    return;
  const auto model = read_potential_model(tokens[1]);
  if (model.layout != Potential_Model::Single && !model.second_file) {
    set_direction(tokens[2]);
    tokens.resize(2);
  }
#endif
}
