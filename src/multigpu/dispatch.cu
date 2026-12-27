#include "force/force.cuh"
#include "force/molecular/input.cuh"
#include "force/nep_spin/runtime.cuh"
#include "force/single_potential.cuh"
#include "integrate/integrate.cuh"
#include "integrate/spin/spin_ensemble.cuh"
#include "multigpu.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/nep_io/nep_model_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>

void MultiGPU::configure_integration(EnsembleType type, bool spin, bool thermo_after_step)
{
  scales_after_thermo_ = !spin && (type == EnsembleType::NVT_BER || type == EnsembleType::NPT_BER ||
                                   type == EnsembleType::NPT_SCR || type == EnsembleType::NVT_BDP ||
                                   type == EnsembleType::NVT_NHC);
  partition_streams_ = !spin && (scales_after_thermo_ || type == EnsembleType::NVE ||
                                 type == EnsembleType::NVT_LAN || type == EnsembleType::NVT_BAO);
  sample_on_host_ =
    partition_streams_ || (!spin && (type == EnsembleType::MTTK || thermo_after_step));
  publish_thermo_ = true;
  sample_thermo_ = false;
}

void MultiGPU::prepare_thermo(bool last_step, bool sample)
{
  publish_thermo_ = !sample_on_host_ || last_step;
  sample_thermo_ = sample_on_host_ && sample;
}

void MultiGPU::synchronize_mixed_streams()
{
  if (!partition_streams_)
    synchronize();
}

void MultiGPU::finish_integration(const Box& box, bool read_atoms, bool unwrapped)
{
  synchronize_mixed_streams();
  if (unwrapped_enabled_ && (unwrapped || atom_->has_spin))
    update_unwrapped_position(box);
  else if (
    partition_streams_ && read_atoms &&
    (scales_after_thermo_ || (!sample_thermo_ && !publish_thermo_)))
    synchronize();
  check_box(box);
}

bool MultiGPU::scale_ghosts_for_sampling(int components, const double* factors) const
{
  if (!(structure_cutoff > 0))
    return false;
  double minimum = factors[0];
  if (components == 3)
    minimum = std::min({factors[0], factors[1], factors[2]});
  if (components == 6) {
    double distortion = 0;
    for (int i = 0; i < 9; ++i) {
      double change = factors[i] - (i % 4 == 0);
      distortion += change * change;
    }
    minimum = 1.0 - sqrt(distortion);
  }
  if (!(minimum * cutoff() >= structure_cutoff))
    PRINT_INPUT_ERROR("NPT deformation exceeds the structure neighbor margin. Reduce the time "
                      "step or analysis cutoff, or use one GPU.");
  return true;
}

#ifndef GPUMD_WPE_ENABLED
static bool supports_ensemble(const std::string& name)
{
  const auto method = parse_ensemble_type(name);
  return method == EnsembleType::UNKNOWN
           ? Spin_Ensemble::supports(name)
           : method != EnsembleType::TI_NEP && method != EnsembleType::TI_LIQUID;
}

static double required_cutoff(const RunInput& input)
{
  double required = 0.0, cutoff = 0.0;
  bool scale = false, mirror = false;
  for (const auto& line : input.lines()) {
    const auto& t = line.tokens;
    if (t.empty())
      continue;
    const auto& key = t[0];
    if (key == "run") {
      if (mirror && cutoff > 0)
        return -1;
      required = std::max(required, scale ? cutoff / 0.95 : cutoff);
      cutoff = 0.0;
      scale = mirror = false;
    } else if (t.size() > 1) {
      if (key == "ensemble") {
        scale = t[1] == "npt_ber" || t[1] == "npt_scr";
        mirror = t[1] == "wall_mirror";
      } else if (key == "compute_rdf" || key == "compute_angular_rdf")
        cutoff = std::max(cutoff, std::atof(t[1].c_str()));
      else if (key == "compute_sro")
        cutoff = std::max(cutoff, std::atof(t.back().c_str()));
      else if (key == "compute_adf") {
        if (t.size() == 5)
          cutoff = std::max(cutoff, std::atof(t[4].c_str()));
        for (size_t i = 9; i < t.size(); i += 7)
          cutoff = std::max({cutoff, std::atof(t[i - 2].c_str()), std::atof(t[i].c_str())});
      } else if (key == "compute_cna" && t.size() >= 3) {
        double rc = t[2] == "cutoff" && t.size() > 3 ? std::atof(t[3].c_str()) : 6.0;
        for (size_t i = 3; i + 1 < t.size(); ++i)
          if (t[i] == "rc_max")
            rc = std::atof(t[i + 1].c_str());
        cutoff =
          std::max(cutoff, std::find(t.begin(), t.end(), "diamond") == t.end() ? rc : 2 * rc);
      } else if (key == "compute_orientorder" && t.size() >= 5) {
        double rc = t[2] == "cutoff" ? std::atof(t[3].c_str()) : 6.0;
        size_t i = 5 + std::strtoul(t[4].c_str(), nullptr, 10);
        if (i < t.size() && std::atoi(t[i].c_str()))
          rc *= 2;
        cutoff = std::max(cutoff, rc);
      }
    }
  }
  return required;
}

static bool supports_command(const std::string& key)
{
  static const char* const supported[] = {
    "replicate",
    "potential",
    "potential_mode",
    "kspace",
    "velocity",
    "fix",
    "move",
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
  const RunInput& run_input, const Box& box, Atom& atom, std::unique_ptr<MolecularInput>& molecular)
{
#ifdef GPUMD_WPE_ENABLED
  return "WPE";
#else
  const double required = required_cutoff(run_input);
  if (required < 0)
    return "structure analysis with a moving mirror";
  double cutoff = 0;
  bool ewald = false;
  for (const auto& line : run_input.lines()) {
    const auto& tokens = line.tokens;
    if (tokens.empty())
      continue;
    const auto& key = tokens[0];
    if (key == "ensemble") {
      if (tokens.size() > 1 && !supports_ensemble(tokens[1]))
        return "ensemble " + tokens[1];
      continue;
    }
    if (key == "minimize") {
      if (tokens.size() > 1 && tokens[1] != "sd" && tokens[1] != "fire" && tokens[1] != "spin_fire")
        return "minimize " + tokens[1];
      continue;
    }
    if (!supports_command(key))
      return key;
    if (key == "kspace" && tokens.size() >= 2)
      ewald = tokens[1] == "ewald";
    if (key != "potential" || tokens.size() < 2)
      continue;
    const auto filename = get_compact_nep_filename(tokens[1]);
    const auto model = read_potential_model(filename, atom);
    using Model = Potential_Model;
    if (model.layout == Model::Domain || (model.layout == Model::Collective && model.is_nep)) {
      if (required > cutoff) {
        if (model.type == Model::Spin) {
          const auto file = Spin_Runtime::read_model(filename);
          cutoff = std::max<double>(
            cutoff,
            std::max(
              {file.rc_radial,
               file.rc_angular,
               *std::max_element(file.spin_cutoff.begin(), file.spin_cutoff.end())}));
        } else if (model.is_nep) {
          NEP_Model_File file;
          std::ifstream input(filename);
          std::string error;
          if (!file.read(input, error) || !file.validate_md(error))
            PRINT_INPUT_ERROR(error.c_str());
          cutoff = std::max<double>(
            cutoff, *std::max_element(file.rc_radial.begin(), file.rc_radial.end()));
        } else {
          cutoff = std::max<double>(
            cutoff, create_non_nep_potential(model, tokens, box, atom, run_input, 1)->rc);
        }
      }
      continue;
    }
    if (model.type != Model::Molecular)
      return "potential " + model.name;
    if (tokens.size() != 3)
      continue;
    molecular = std::make_unique<MolecularInput>(
      read_molecular_input(tokens[1].c_str(), tokens[2].c_str(), atom));
    cutoff = std::max<double>(cutoff, molecular->cutoff_);
    if (!molecular->pppm_spacing_)
      for (float charge : molecular->charges_)
        if (charge != 0.0f)
          return "molecular Ewald";
    if (
      MultiGPU::neighbor_cells(box, molecular->cutoff_) >
      std::max(1048576.0, 64.0 * atom.number_of_atoms))
      return "sparse molecular grid";
  }
  if (required > cutoff)
    return "structure cutoff";
  if (ewald)
    return "kspace ewald";
  if (!box.pbc_x && !box.pbc_y && !box.pbc_z)
    return "no periodic direction";
  return {};
#endif
}

int Force::select_partitions(int partitions, const RunInput& run_input, const Box& box, Atom& atom)
{
  if (partitions <= 1)
    return partitions;
  const auto reason = single_gpu_reason(run_input, box, atom, molecular_input_);
  if (reason.empty())
    return partitions;
  printf("Using GPU 0 only: %s.\n", reason.c_str());
  return 1;
}
