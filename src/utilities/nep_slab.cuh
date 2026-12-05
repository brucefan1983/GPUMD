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
  Zheyong Fan: Yeh-Berkowitz slab correction.
------------------------------------------------------------------------------*/

#pragma once
#include "common.cuh"
#include <cmath>

// The first nine box entries are the Cartesian lattice matrix, as in Box and Structure.
template <typename T>
inline double nep_slab_volume(const T* h)
{
  return std::abs(double(h[0]) * h[4] - double(h[1]) * h[3]) * h[8];
}

template <typename T>
inline bool is_nep_slab_cell(const T* h)
{
  for (int d = 0; d < 9; ++d) {
    if (!std::isfinite(h[d])) {
      return false;
    }
  }
  const double volume = nep_slab_volume(h);
  return h[2] == 0 && h[5] == 0 && h[6] == 0 && h[7] == 0 && h[8] > 0 && std::isfinite(volume) &&
         volume > 0.0;
}

inline bool nep_slab_positions_inside(double Lz, double zmin, double zmax)
{
  return std::isfinite(zmin) && std::isfinite(zmax) && zmin >= 0.0 && zmax >= zmin && zmax < Lz;
}

inline bool nep_slab_has_vacuum(double Lz, double zmin, double zmax, double cutoff)
{
  return Lz - (zmax - zmin) > cutoff;
}

template <typename T>
inline double nep_slab_factor(const T* h)
{
  return 2.0 * PI * K_C / nep_slab_volume(h);
}

struct NEP_Slab_Contribution {
  double energy;
  double force_z;
  double charge_derivative;
};

// Both q and z are centered. Sum the site energies to obtain factor * moment^2.
inline __host__ __device__ NEP_Slab_Contribution
nep_slab_contribution(double factor, double moment, double q, double z)
{
  const double field = 2.0 * factor * moment;
  return {0.5 * field * q * z, -field * q, field * z};
}
