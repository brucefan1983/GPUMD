#pragma once
#include "force/neighbor.cuh"
#include "force/potential.cuh"

struct Classical_Domain {
  int owned;
  int centers;
  int stride;
  Box& box;
  const GPU_Vector<int>& type;
  const GPU_Vector<double>& position;
  GPU_Vector<double>& potential;
  GPU_Vector<double>& force;
  GPU_Vector<double>& virial;
  NeighborManager& neighbors;
  gpuStream_t stream;

  size_t slots() const
  {
    return centers * (neighbors.get_candidate_NL().size() / neighbors.get_candidate_stride());
  }
};

class Classical_Potential : public Potential
{
public:
  explicit Classical_Potential(const char* name) : name_(name) {}
  void compute(
    int n,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) final;
  virtual void compute_domain(const Classical_Domain& domain) = 0;

protected:
  NeighborManager neighbor_manager_;

private:
  const char* name_;
};
