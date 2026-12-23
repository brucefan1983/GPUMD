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

#include "force/force.cuh"
#include "force/neighbor.cuh"
#include "measure/transport/reduction.cuh"
#include "model/box.cuh"
#include "sample.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <limits>
#include <string>

void Structure_Cells::checked_grid(
  Box& box, double cutoff, int num_atoms, int num_bins[3], const char* name)
{
  constexpr long long MIN_CELL_LIMIT = 1LL << 24;
  constexpr long long CELLS_PER_ATOM_LIMIT = 64;
  if (box.is_small_box(cutoff)) {
    PRINT_INPUT_ERROR((std::string() + "The box has a thickness <= 2 " + name +
                       " radial cutoffs in a periodic direction.\n"
                       "Please increase the box size or reduce the " +
                       name + " cutoff.")
                        .c_str());
  }

  const double cell_width = 0.5 * cutoff;
  if (!std::isfinite(1.0 / cell_width)) {
    PRINT_INPUT_ERROR(
      (std::string() + "The " + name + " search cutoff is too small for cell binning.").c_str());
  }

  constexpr int max_bins = std::numeric_limits<int>::max();
  const long long atom_limit = CELLS_PER_ATOM_LIMIT * (num_atoms > 0 ? num_atoms : 1);
  const long long cell_limit = atom_limit > MIN_CELL_LIMIT ? atom_limit : MIN_CELL_LIMIT;
  const int max_cells = cell_limit < max_bins ? static_cast<int>(cell_limit) : max_bins;
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  int num_cells = 1;
  for (int d = 0; d < 3; ++d) {
    if (!periodic[d]) {
      continue;
    }
    const double bins = std::floor((volume / box.get_area(d)) / cell_width);
    if (!(bins >= 1.0 && bins <= max_bins - 2) || static_cast<int>(bins) > max_cells / num_cells) {
      PRINT_INPUT_ERROR((std::string() + "The " + name +
                         " cell grid exceeds the supported number of bins.\n"
                         "Please increase the " +
                         name + " search cutoff.")
                          .c_str());
    }
    num_cells *= static_cast<int>(bins);
  }

  box.get_num_bins(cell_width, num_bins);
  if (!box.pbc_x) {
    box.thickness_x = 0.0;
  }
  if (!box.pbc_y) {
    box.thickness_y = 0.0;
  }
  if (!box.pbc_z) {
    box.thickness_z = 0.0;
  }
}

void Structure_Cells::build(
  int n,
  double width,
  const int* bins,
  Box& box,
  const GPU_Vector<double>& position,
  gpuStream_t stream)
{
  find_cell_list(n, width, bins, box, position, scan, counts, offsets, contents, nullptr, stream);
}

void Structure_Cells::neighbors(
  int n,
  double cutoff,
  Box& box,
  const GPU_Vector<double>& position,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  find_neighbor(n, cutoff, box, position, scan, counts, offsets, contents, NN, NL);
}

void Measure_Sample::prepare_cells(int n)
{
  if (!cells_) {
    cells_ = std::make_unique<Structure_Cells>();
    cells_->counts.resize(n);
    cells_->offsets.resize(n);
    cells_->contents.resize(n);
  }
}

void Measure_Sample::begin()
{
  invalidate_forces();
  mass.begin();
  invalidate_charge();
  position.begin();
  velocity.begin();
  spin.begin();
  mforce.begin();
  spin_velocity.begin();
  potential.begin();
  unwrapped.begin();
}

void Measure_Sample::invalidate_charge()
{
  charge_ready_ = false;
  bec_ready_ = false;
}

void Measure_Sample::invalidate_forces()
{
  virial_ready_ = 0;
  force.begin();
  atom_virial.begin();
}

void Measure_Sample::prepare_virial(int components)
{
  if (total_.size() < static_cast<size_t>(components)) {
    total_.resize(components);
    partial_.resize(components);
  }
}

const std::vector<double>& Measure_Sample::virial(GPU_Vector<double>& data, size_t components)
{
  if (virial_ready_ < components) {
    const size_t n = data.size() / 9;
    const size_t count = components - virial_ready_;
    sum_components(n, count, data.data() + virial_ready_ * n, partial_.data());
    partial_.copy_to_host(total_.data() + virial_ready_, count);
    virial_ready_ = components;
  }
  return total_;
}

const std::vector<double>& Sample_Field::get(Atom& atom, bool enabled)
{
  auto& host = host_ ? atom.*host_ : data_;
  if (enabled && !valid_) {
    auto& field = source(atom);
    host.resize(field.size());
    field.copy_to_host(host.data());
    valid_ = true;
  }
  return host;
}

const std::vector<double>& Sample_Field::read(Atom& atom, std::vector<double>& scratch)
{
  if (valid_)
    return get(atom);
  auto& field = source(atom);
  if (scratch.size() < field.size())
    scratch.resize(field.size());
  field.copy_to_host(scratch.data());
  return scratch;
}

GPU_Vector<float>& Measure_Sample::charge_source(Atom& atom, Force& force) const
{
  auto& model = force.get_potential(0).get_charge_reference();
  return static_cast<int>(model.size()) == atom.number_of_atoms ? model : atom.charge;
}

GPU_Vector<float>& Measure_Sample::bec_source(Force& force) const
{
  return force.get_potential(0).get_bec_reference();
}

const std::vector<float>& Measure_Sample::charge(Atom& atom, Force& force, bool enabled)
{
  if (enabled && !charge_ready_) {
    charge_source(atom, force).copy_to_host(atom.cpu_charge.data());
    charge_ready_ = true;
  }
  return atom.cpu_charge;
}

const std::vector<float>& Measure_Sample::bec(Force& force, bool enabled)
{
  if (enabled && !bec_ready_) {
    auto& field = bec_source(force);
    bec_.resize(field.size());
    field.copy_to_host(bec_.data());
    bec_ready_ = true;
  }
  return bec_;
}
