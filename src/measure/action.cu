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

/*----------------------------------------------------------------------------80
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "action.cuh"
#include "force/force.cuh"
#include "utilities/read_file.cuh"

Action::Action(void) = default;

Action::~Action(void) = default;

void Action::setup_force(
  double, Integrate&, std::vector<Group>& groups, Atom& atom, Box&, Force& force)
{
  if (force_method_ >= 0)
    apply_groups(0, groups, atom, force);
}

void Action::post_force(
  int step, double, Integrate&, std::vector<Group>& groups, Atom& atom, Box&, Force& force)
{
  if (force_method_ >= 0)
    apply_groups(step + 1, groups, atom, force);
  else
    sync_after_post_force_ = false;
}

void Action::apply_groups(int step, std::vector<Group>& groups, Atom& atom, Force& force)
{
  for (auto local : locals(atom)) {
    const auto& g = local.groups(groups)[force_method_];
    const int count = g.cpu_size[force_group_];
    if (count)
      apply_group_force(
        step, local.atom, count, Local_Atoms::group_ids(g, force_group_), local.stream, force);
  }
}

const GPU_Vector<float>& Action::model_bec(Atom& atom, Force& force) const
{
  return multigpu_ ? atom.model_bec : force.get_potential(0).get_bec_reference();
}

const GPU_Vector<float>& Action::model_charge(Atom& atom, Force& force) const
{
  return multigpu_ ? atom.model_charge : force.get_potential(0).get_charge_reference();
}

void Action::parse_force_group(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  if (!is_valid_int(tokens[1], &force_method_)) {
    PRINT_INPUT_ERROR("grouping method should be an integer.\n");
  }
  if (force_method_ < 0) {
    PRINT_INPUT_ERROR("grouping method should >= 0.\n");
  }
  if (static_cast<size_t>(force_method_) >= group.size()) {
    PRINT_INPUT_ERROR("grouping method should < maximum number of grouping methods.\n");
  }

  if (!is_valid_int(tokens[2], &force_group_)) {
    PRINT_INPUT_ERROR("group id should be an integer.\n");
  }
  if (force_group_ < 0) {
    PRINT_INPUT_ERROR("group id should >= 0.\n");
  }
  if (force_group_ >= group[force_method_].number) {
    PRINT_INPUT_ERROR("group id should < maximum number of groups in the grouping method.\n");
  }

  printf("    for atoms in group %d of grouping method %d.\n", force_group_, force_method_);
}

void Action::share_force_sum(std::vector<GPU_Vector<double>>& partial)
{
  if (!multigpu_)
    return;
  constexpr int width = 3;
  double total[width];
  multigpu_->reduce_sum(partial.data(), total, width);
  for (auto local : local_atoms(multigpu_))
    if (local.atom.number_of_atoms)
      partial[local.index].copy_from_host_async(total, width, local.stream);
  for (auto local : local_atoms(multigpu_))
    if (local.atom.number_of_atoms)
      CHECK(gpuStreamSynchronize(local.stream));
}

void Action::accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width)
{
  const double* values = nullptr;
  if (multigpu_) {
    values = multigpu_->read_partials(partial.data(), width);
  } else {
    host_values_.resize(width);
    partial[0].copy_to_host(host_values_.data(), width);
    values = host_values_.data();
  }
  for (int p = 0; p < local_count(); ++p)
    for (int d = 0; d < width; ++d)
      total[d] += values[p * width + d];
}
