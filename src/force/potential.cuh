/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once
#include "force/force_domain.cuh"
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>

class Atom;
class NeighborManager;

struct Force_Context {
  const std::vector<Group>& group;
  float temperature = 0.0f;
  const int* global_id = nullptr;
  bool rebuilt = false;
  const GPU_Vector<double>* spin = nullptr;
  GPU_Vector<double>* mforce = nullptr;
};

struct Force_Input {
  int number_of_atoms;
  Box& box;
  const GPU_Vector<int>& type;
  const GPU_Vector<double>& position;
  GPU_Vector<double>& potential;
  GPU_Vector<double>& force;
  GPU_Vector<double>& virial;
  const std::vector<Group>& group;
  float temperature = 0.0f;

  gpuStream_t stream = nullptr;
  int atoms_per_system = 0;
  Neighbor_Error* pending_error = nullptr;

  Neighbor_Request* request = nullptr;
  const GPU_Vector<double>* spin = nullptr;
  GPU_Vector<double>* mforce = nullptr;
  Candidate_List neighbors(NeighborManager& manager) const;

  Force_Context context() const { return {group, temperature, nullptr, false, spin, mforce}; }

  Force_Domain domain() const
  {
    return make_force_domain(
      number_of_atoms,
      number_of_atoms,
      number_of_atoms,
      box,
      type,
      position,
      potential,
      force,
      virial,
      stream,
      pending_error);
  }
};

class Potential
{
public:
  double rc = 0.0;
  virtual ~Potential();

  virtual void initialize_atoms(Atom&) {}
  virtual void compute(const Force_Input& input);
  virtual double domain_cutoff() const { return name_ ? rc : 0.0; }
  void compute_domain(
    const Force_Domain& domain, const Candidate_List& candidates, const Force_Context& context);

  virtual void reset_state();
  virtual bool is_temperature_dependent() const { return false; }

  virtual GPU_Vector<float>& get_charge_reference()
  {
    static GPU_Vector<float> dummy_charge;
    return dummy_charge;
  }

  virtual GPU_Vector<float>& get_bec_reference()
  {
    static GPU_Vector<float> dummy_bec;
    return dummy_bec;
  }

  template <typename T>
  static void find_properties_many_body(
    const Force_Domain& domain,
    const int* NN,
    const int* NL,
    const T* f12x,
    const T* f12y,
    const T* f12z);

protected:
  explicit Potential(const char* name = nullptr, bool check_skin = true);
  virtual void compute_forces(
    const Force_Domain& domain, const Candidate_List& candidates, const Force_Context& context);

private:
  const char* name_;
  bool check_skin_;
  std::unique_ptr<NeighborManager> neighbors_;
};
