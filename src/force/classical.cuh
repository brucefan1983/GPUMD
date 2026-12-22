#pragma once
#include "force/neighbor.cuh"
#include "force/potential.cuh"

struct Classical_Context {
  const std::vector<Group>& group;
  const int* global_id = nullptr;
  bool rebuilt = false;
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
  virtual void compute_domain(
    const Force_Domain& domain,
    const Candidate_List& candidates,
    const Classical_Context& context) = 0;

protected:
  NeighborManager neighbor_manager_;

private:
  const char* name_;
  bool check_skin_;
};

class Short_Range_Potential : public Classical_Potential
{
public:
  using Classical_Potential::Classical_Potential;

  void compute_domain(
    const Force_Domain& domain, const Candidate_List& candidates, const Classical_Context&) final
  {
    compute_forces(domain, candidates);
  }

  virtual void compute_forces(const Force_Domain& domain, const Candidate_List& candidates) = 0;
};

struct Angular_Workspace {
  GPU_Vector<int> NN, NL;
  GPU_Vector<double> f12x, f12y, f12z;
  GPU_Vector<double> b, bp;

  void
  prepare(const Force_Domain& domain, const Candidate_List& candidates, double rc, bool bond_order)
  {
    const size_t centers = domain.num_centers;
    if (NN.size() != centers) {
      NN.resize_reuse(centers);
    }
    const size_t slots = centers * candidates.max_neighbors;
    if (NL.size() != slots) {
      NL.resize_reuse(slots);
      if (bond_order) {
        b.resize_reuse(slots);
        bp.resize_reuse(slots);
      }
      f12x.resize_reuse(slots);
      f12y.resize_reuse(slots);
      f12z.resize_reuse(slots);
    }
    find_local_neighbor(domain, candidates, rc, NN, NL);
  }

  void sum_forces(const Force_Domain& domain) const
  {
    Potential::find_properties_many_body(
      domain, NN.data(), NL.data(), f12x.data(), f12y.data(), f12z.data());
  }
};
