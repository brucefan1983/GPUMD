#pragma once
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"

struct Force_Domain {
  int num_owned;
  int num_centers;
  int num_local;
  size_t position_stride;
  const Box& box;
  const int* type;
  const double* position;
  double* potential;
  double* force;
  double* virial;
  gpuStream_t stream;
};

struct Candidate_List {
  int num_rows;
  size_t stride;
  const int* NN;
  const int* NL;
  size_t max_neighbors;
};

inline Force_Domain make_force_domain(
  int num_owned,
  int num_centers,
  int num_local,
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial,
  gpuStream_t stream)
{
  return {
    num_owned,
    num_centers,
    num_local,
    position.size() / 3,
    box,
    type.data(),
    position.data(),
    potential.data(),
    force.data(),
    virial.data(),
    stream};
}
