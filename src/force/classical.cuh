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
  const std::vector<Group>& group;
  const int* global_id = nullptr;
  bool rebuilt = false;

  size_t slots() const
  {
    return centers * (neighbors.get_candidate_NL().size() / neighbors.get_candidate_stride());
  }
};

class Classical_Potential : public Potential
{
public:
  explicit Classical_Potential(const char* name, bool check_skin = true)
    : name_(name), check_skin_(check_skin)
  {
  }
  void compute(
    int n,
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial,
    const std::vector<Group>&,
    const float) override;
  virtual void compute_domain(const Classical_Domain& domain) = 0;

protected:
  NeighborManager neighbor_manager_;

private:
  const char* name_;
  bool check_skin_;
};
