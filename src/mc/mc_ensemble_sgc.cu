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
The semi-grand canonical (SGC) and variance-constrained SGC (VCSGC) ensembles
for MCMD.

[1] B. Sadigh, P. Erhart, A. Stukowski, A. Caro, E. Martinez, and L. Zepeda-Ruiz
Scalable parallel Monte Carlo algorithm for atomistic simulations of
precipitation in alloys, Phys. Rev. B 85, 184203 (2012).

[2] B. Sadigh and P. Erhart
Calculations of excess free energies of precipitates via direct thermodynamic
integration across phase boundaries, Phys. Rev. B 86, 134204 (2012).

Major contributors:
  Zheyong Fan: Initial implementation.
  dingxu2016: Corrected the composition bias in VCSGC acceptance probabilities.
------------------------------------------------------------------------------*/

#include "mc_ensemble_sgc.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>

MC_Ensemble_SGC::MC_Ensemble_SGC(
  const std::vector<std::string>& tokens,
  int num_steps_mc_input,
  bool is_vcsgc_input,
  std::vector<int>& types_input,
  std::vector<int>& num_atoms_species_input,
  std::vector<double>& mu_or_phi_input,
  double kappa_input,
  const std::string& potential_file_name)
  : MC_Ensemble(tokens, potential_file_name)
{
  allocate_swap_workspace();
  num_steps_mc_ = num_steps_mc_input;
  is_vcsgc_ = is_vcsgc_input;
  types_ = types_input;
  num_atoms_species_ = num_atoms_species_input;
  mu_or_phi_ = mu_or_phi_input;
  kappa_ = kappa_input;
  NN_ij_.resize(1);
  NL_ij_.resize(1000);
}

MC_Ensemble_SGC::~MC_Ensemble_SGC(void) { mc_output_.close(); }

static __global__ void
get_types(const int N, const int i, const int type_j, const int* g_type, int* g_type_after)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    g_type_after[n] = g_type[n];
    if (n == i) {
      g_type_after[i] = type_j;
    }
  }
}

static __global__ void get_neighbors_of_i(
  const int N,
  const Box box,
  const int i,
  const float rc_radial_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  int* g_NN_i,
  int* g_NL_i)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    double x0 = g_x[n];
    double y0 = g_y[n];
    double z0 = g_z[n];
    double x0i = g_x[i] - x0;
    double y0i = g_y[i] - y0;
    double z0i = g_z[i] - z0;

    apply_mic(box, x0i, y0i, z0i);
    float distance_square_i = float(x0i * x0i + y0i * y0i + z0i * z0i);

    if (distance_square_i < rc_radial_square) {
      g_NL_i[atomicAdd(g_NN_i, 1)] = n;
    }
  }
}

// a kernel with a single thread <<<1, 1>>>
static __global__ void gpu_flip(
  const int i,
  const int type_j,
  const double mass_j,
  const double mass_scaler,
  int* g_type,
  double* g_mass,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  g_type[i] = type_j;
  g_mass[i] = mass_j;
  g_vx[i] *= mass_scaler; // preserve the transmuted atom's kinetic energy
  g_vy[i] *= mass_scaler;
  g_vz[i] *= mass_scaler;
}

void MC_Ensemble_SGC::compute(
  int md_step,
  double temperature,
  Atom& atom,
  Box& box,
  std::vector<Group>& groups,
  int grouping_method,
  int group_id)
{
  prepare_swap(atom, box);

  int group_size =
    grouping_method >= 0 ? groups[grouping_method].cpu_size[group_id] : atom.number_of_atoms;
  std::uniform_int_distribution<int> r1(0, group_size - 1);

  int num_accepted = 0;
  for (int step = 0; step < num_steps_mc_; ++step) {
    int i = -1;
    int type_i = -1;
    int index_old_species;
    do {
      i = grouping_method >= 0
            ? groups[grouping_method]
                .cpu_contents[groups[grouping_method].cpu_size_sum[group_id] + r1(rng_)]
            : r1(rng_);
      type_i = atom.cpu_type[i];
      index_old_species = std::find(types_.begin(), types_.end(), type_i) - types_.begin();
    } while (index_old_species == static_cast<int>(types_.size()));

    int type_j;
    int index_new_species;
    std::uniform_int_distribution<int> rand_int2(0, types_.size() - 1);
    do {
      index_new_species = rand_int2(rng_);
      type_j = types_[index_new_species];
    } while (type_j == type_i);

    CHECK(gpuMemset(NN_ij_.data(), 0, sizeof(int)));
    get_neighbors_of_i<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
      atom.number_of_atoms,
      box,
      i,
      nep_energy_.paramb.rc_radial_max * nep_energy_.paramb.rc_radial_max,
      atom.position_per_atom.data(),
      atom.position_per_atom.data() + atom.number_of_atoms,
      atom.position_per_atom.data() + atom.number_of_atoms * 2,
      NN_ij_.data(),
      NL_ij_.data());
    GPU_CHECK_KERNEL

    int NN_ij_cpu;
    NN_ij_.copy_to_host(&NN_ij_cpu);

    get_types<<<(atom.number_of_atoms - 1) / 64 + 1, 64>>>(
      atom.number_of_atoms, i, type_j, atom.type.data(), type_after_.data());
    GPU_CHECK_KERNEL

    double energy_difference = compute_energy_difference(atom, box, NN_ij_cpu, NL_ij_.data());

    if (!is_vcsgc_) {
      energy_difference += mu_or_phi_[index_new_species] - mu_or_phi_[index_old_species];
    } else {
      energy_difference +=
        kappa_ * K_B * temperature / group_size *
        (group_size * (mu_or_phi_[index_new_species] - mu_or_phi_[index_old_species]) +
         2 * (num_atoms_species_[index_new_species] - num_atoms_species_[index_old_species]) + 2.0);
    }

    std::uniform_real_distribution<float> r2(0, 1);
    float random_number = r2(rng_);
    double energy_change = energy_difference;
    energy_change += nep_energy_.energy_reference[type_j] - nep_energy_.energy_reference[type_i];
    float probability = exp(-energy_change / (K_B * temperature));

    if (random_number < probability) {
      ++num_accepted;

      ++num_atoms_species_[index_new_species];
      --num_atoms_species_[index_old_species];

      --atom.cpu_type_size[type_i];
      ++atom.cpu_type_size[type_j];
      atom.cpu_type[i] = type_j;
      const auto& symbol = atom.type_symbols[type_j];
      double mass_old = atom.cpu_mass[i];
      double mass_new = Atom::default_mass(symbol);
      atom.cpu_mass[i] = mass_new;

      gpu_flip<<<1, 1>>>(
        i,
        type_j,
        mass_new,
        sqrt(mass_old / mass_new),
        atom.type.data(),
        atom.mass.data(),
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + atom.number_of_atoms,
        atom.velocity_per_atom.data() + atom.number_of_atoms * 2);
    }
  }

  mc_output_ << md_step << "  " << num_accepted / double(num_steps_mc_) << " ";
  for (size_t t = 0; t < types_.size(); ++t) {
    mc_output_ << num_atoms_species_[t] / double(group_size) << " ";
  }
  mc_output_ << std::endl;
}
