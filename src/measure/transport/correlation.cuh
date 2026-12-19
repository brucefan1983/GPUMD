#pragma once

#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <vector>

class MultiGPU;

class CorrelationHistory
{
public:
  void initialize(
    MultiGPU& devices,
    int steps,
    const std::vector<Group>& groups,
    int method,
    int group,
    const std::vector<double>* mass = nullptr,
    int direction = -1);
  void initialize(MultiGPU& devices, int steps, const std::vector<int>& ids);
  void sample_position(MultiGPU& devices, int sample);
  void sample_velocity(MultiGPU& devices, int sample);
  void read(int component, GPU_Vector<double>& single, std::vector<double>& output);

private:
  struct Block {
    int device;
    int group;
    std::vector<int> ids;
    GPU_Vector<double> mass;
    GPU_Vector<double> frame[6];
    GPU_Vector<double> sum[4];

    void store(int step, const std::vector<double>& values, int n, int direction);
    void find_msd(int steps, int step);
    void find_vac(int steps, int step);
    void find_mass_vac(int steps, int step);
    void find_k(int steps, int step);
  };

  std::vector<Block> blocks_;
  int steps_ = 0;
  int direction_ = -1;
  int groups_ = 1;
  void
  add_group(MultiGPU& devices, int group, int n, const int* ids, const std::vector<double>* mass);
};
