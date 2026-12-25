#include "force/force.cuh"
#include "force/molecular/input.cuh"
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
    "dump_restart",
    "dump_xyz",
    "dump_cg",
    "dump_shock_nemd",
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
    "compute_angular_rdf",
    "compute_dpdt",
    "compute_hac",
    "compute_viscosity",
    "compute_hnemd",
    "compute_hnemdec",
    "compute_shc",
    "deform",
    "compute_chunk",
    "compute_react_count",
    "compute",
    "electron_stop",
    "add_random_force",
    "add_force",
    "add_indenter",
    "add_mfield",
    "add_efield"};
  for (const auto* command : supported)
    if (key == command)
      return true;
  return false;
}

#endif
static std::string single_gpu_reason(
  const RunInput& run_input,
  const Box& box,
  const Atom& atom,
  std::unique_ptr<MolecularInput>& molecular)
{
#ifdef GPUMD_WPE_ENABLED
  return "WPE";
#else
  bool ewald = false;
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
    if (key == "kspace" && tokens.size() >= 2)
      ewald = tokens[1] == "ewald";
    if (key == "potential" && tokens.size() >= 2) {
      const auto model = read_potential_model(get_compact_nep_filename(tokens[1]), atom);
      using Model = Potential_Model;
      if (
        model.layout != Model::Domain && model.layout != Model::Topology &&
        !(model.layout == Model::Collective && model.is_nep))
        return "potential " + model.name;
      if (model.type == Potential_Model::Molecular && tokens.size() == 3) {
        molecular = std::make_unique<MolecularInput>(
          read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom));
        if (!molecular->pppm_spacing_)
          for (float charge : molecular->charges_)
            if (charge != 0.0f)
              return "molecular Ewald";
        if (
          MultiGPU::neighbor_cells(box, molecular->cutoff_) >
          std::max(1048576.0, 64.0 * atom.number_of_atoms))
          return "sparse molecular grid";
      }
    }
  }
  if (ewald)
    return "kspace ewald";
  if (!box.pbc_x && !box.pbc_y && !box.pbc_z)
    return "no periodic direction";
  return {};
#endif
}

int Force::select_partitions(
  int partitions, const RunInput& run_input, const Box& box, const Atom& atom)
{
  if (partitions > 1) {
    const auto reason = single_gpu_reason(run_input, box, atom, molecular_input_);
    if (!reason.empty()) {
      printf("Using GPU 0 only: %s.\n", reason.c_str());
      partitions = 1;
    }
  }
  return partitions;
}
