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
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "replica_nep_common.cuh"
#include "utilities/common.cuh"
#include <algorithm>
#include <fstream>
#include <mutex>

namespace
{
const std::string ELEMENTS[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

std::mutex neighbor_info_mutex;
} // namespace

int atomic_number(const std::string& element)
{
  for (int m = 0; m < NUM_ELEMENTS; ++m) {
    if (element == ELEMENTS[m])
      return m + 1;
  }
  return 0;
}

void write_neighbor_info(
  const int call_index,
  const int replicas,
  const int MN_radial,
  const int MN_angular,
  const int* NN_radial,
  const int* NN_angular,
  const int N)
{
  int radial_actual = 0;
  int angular_actual = 0;
  for (int n = 0; n < N; ++n) {
    radial_actual = std::max(radial_actual, NN_radial[n]);
    angular_actual = std::max(angular_actual, NN_angular[n]);
  }
  std::lock_guard<std::mutex> lock(neighbor_info_mutex);
  std::ofstream output("neighbor.out", std::ios_base::app);
  output << "Neighbor info at step " << call_index;
  if (replicas > 1)
    output << " (batch of " << replicas << " replicas)";
  output << ": radial(max=" << MN_radial << ",actual=" << radial_actual
         << "), angular(max=" << MN_angular << ",actual=" << angular_actual << ")." << std::endl;
}
