#pragma once

#include "reciprocal.cuh"
#include <memory>

class Distributed_PPPM
{
public:
  Distributed_PPPM();
  ~Distributed_PPPM();
  void compute(
    MultiGPU& devices,
    const Box& box,
    const Reciprocal_Atoms* atoms,
    float alpha,
    bool need_peratom_virial,
    double mesh_spacing,
    bool has_charge,
    bool has_vdw);

private:
  struct Mesh;
  std::unique_ptr<Mesh> mesh_;
};
