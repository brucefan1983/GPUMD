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

#include <string>

// Room for this many neighbors per atom in the small-box neighbor lists.
constexpr int REPLICA_SMALL_BOX_NEIGHBORS = 2000;

// The atomic number of an element symbol, or 0 if it is unknown.
int atomic_number(const std::string& element);

// Appends the largest of the N neighbor counts to neighbor.out.
void write_neighbor_info(
  int call_index,
  int replicas,
  int MN_radial,
  int MN_angular,
  const int* NN_radial,
  const int* NN_angular,
  int N);
