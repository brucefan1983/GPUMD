#pragma once
#include "multigpu/atom_state.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

class Langevin_State : public Atom_State<gpurandState>
{
public:
  void initialize(MultiGPU* multi, int n, int seed);
  void initialize_group(MultiGPU* multi, const Group& group, int label, int grouping_method = 0);
  void remove_momentum(MultiGPU* multi, Atom& atom);
  void apply(MultiGPU* multi, Atom& atom, double c1, double c2);
  double apply_group(MultiGPU& multi, int label, double c1, double c2);
  void apply_group(
    Atom& atom,
    const Group& group,
    int label,
    double c1,
    double c2,
    int p = 0,
    gpuStream_t stream = nullptr);
  static void measure_groups(
    Atom& atom, const Group& group, double* ke, int label = -1, gpuStream_t stream = nullptr);
  GPU_Vector<double>& workspace(int p, int size);

private:
  void initialize_partitions(
    MultiGPU& multi, int seed, const Group* group, int label, int grouping_method);
  std::vector<GPU_Vector<double>> workspace_;
  GPU_Pinned_Vector<double> partial_;
};
