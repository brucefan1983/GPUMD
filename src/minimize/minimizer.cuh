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
#include "model/local_atoms.cuh"
#include "utilities/gpu_pinned_vector.cuh"
#include "utilities/gpu_vector.cuh"
#include <initializer_list>
#include <vector>
class Box;
class Group;
class Force;
class Atom;

struct FIRE_Strain {
  double h[9];
};

inline __device__ bool fixed_component(Fixed_Components fixed, int i, int n)
{
  if (!fixed.labels)
    return false;
  const int d = (i >= n) + (i >= 2 * n);
  return fixed(i - d * n) & (1 << d);
}

class Minimizer
{
public:
  Minimizer(const int number_of_atoms, const int number_of_steps, const double force_tolerance)
    : number_of_steps_(number_of_steps),
      number_of_atoms_(number_of_atoms),
      force_tolerance_(force_tolerance)
  {
  }

  virtual ~Minimizer() = default;

  void run(
    Force& force,
    Box& box,
    Atom& atom,
    std::vector<Group>& group,
    int fixed_group,
    int fixed_grouping_method,
    int fixed_mask);

  virtual void compute(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group) = 0;

protected:
  struct Properties {
    double force_max;
    double energy;
    double virial[9];
  };

  Local_Atom_Range get_local_atoms(Atom& atom, gpuStream_t stream = nullptr) const
  {
    return make_atom_range(atom, stream);
  }
  Fixed_Components fixed_components(const Local_Atoms& atoms) const
  {
    if (!fixed_grouping_)
      return {};
    const auto& group = atoms.group(*fixed_grouping_, fixed_grouping_method_);
    return {group.label.data(), fixed_group_, fixed_mask_};
  }
  void initialize_reduction(int width, bool pinned = false);
  Properties evaluate(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group,
    bool cell = false);
  Properties measure(Atom& atom, bool cell = false, gpuStream_t stream = nullptr);
  void collect(int p, int width, gpuStream_t stream);
  void combine(
    Atom& atom,
    int width,
    double* result,
    gpuStream_t stream,
    std::initializer_list<int> maxima = {});
  int output_interval() const { return number_of_steps_ < 10 ? 1 : number_of_steps_ / 10; }

  int number_of_steps_ = 1000;
  int number_of_atoms_ = 0;
  double force_tolerance_ = 1.0e-6;
  std::vector<GPU_Vector<double>> totals_;

private:
  const Group* fixed_grouping_ = nullptr;
  int fixed_group_ = -1;
  int fixed_grouping_method_ = 0;
  int fixed_mask_ = 7;
  GPU_Pinned_Vector<double> partial_;
};
