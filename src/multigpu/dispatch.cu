#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "measure/measure.cuh"
#include "multigpu.cuh"
#include "utilities/nep_io/compact_nep.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"

#ifndef GPUMD_WPE_ENABLED
static bool supports_distributed_command(const std::vector<std::string>& tokens)
{
  const auto& key = tokens[0];
  if (key == "ensemble" && tokens.size() >= 2)
    return Integrate::supports_partitions(tokens[1]);
  if (key == "minimize" && tokens.size() >= 2)
    return tokens[1] == "sd" || tokens[1] == "fire" || tokens[1] == "spin_fire";
  return key == "potential" || key == "potential_mode" || key == "dftd3" || key == "kspace" ||
         key == "velocity" || key == "velocity_ramp" || key == "correct_velocity" ||
         key == "ensemble" || key == "fix" || key == "move" || key == "minimize" || key == "run" ||
         key == "time_step" || key == "change_box" || Measure::supports_partitions(key);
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
