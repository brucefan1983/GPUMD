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
Two-Temperature Model (TTM) for metals, with an optional heat_lan source/sink
channel for heat transport across metal-nonmetal heterointerfaces.

Major contributors:
  Wenhao Luo: Initial implementation.
------------------------------------------------------------------------------*/

#include "ensemble_ttm.cuh"
#include "langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

static void parse_ttm_active_range(
  const std::string& text,
  const std::string& axis_name,
  const int upper_bound,
  int& lower,
  int& upper)
{
  if (text == "all") {
    lower = 1;
    upper = upper_bound;
    return;
  }

  int value = 0;
  if (is_valid_int(text, &value)) {
    lower = value;
    upper = value;
  } else {
    size_t separator = text.find(':');
    if (separator == std::string::npos) {
      separator = text.find('-');
    }
    if (separator == std::string::npos) {
      PRINT_INPUT_ERROR("TTM active range should be an integer, all, or min:max.");
    }

    const std::string lower_text = text.substr(0, separator);
    const std::string upper_text = text.substr(separator + 1);
    if (!is_valid_int(lower_text, &lower) || !is_valid_int(upper_text, &upper)) {
      PRINT_INPUT_ERROR("TTM active range bounds should be integers.");
    }
  }

  if (lower < 1 || upper < 1 || lower > upper_bound || upper > upper_bound || lower > upper) {
    if (axis_name == "x") {
      PRINT_INPUT_ERROR("ttm_active_x is out of range.");
    } else if (axis_name == "y") {
      PRINT_INPUT_ERROR("ttm_active_y is out of range.");
    } else {
      PRINT_INPUT_ERROR("ttm_active_z is out of range.");
    }
  }
}

static void parse_ttm_parameters(
  const EnsembleType type,
  const std::vector<std::string>& tokens,
  const Atom& atom,
  const Box& box,
  const std::vector<Group>& group,
  const int source,
  const int sink,
  TTM_Parameters& ttm_parameters)
{
  const int num_param = tokens.size();
  ttm_parameters = TTM_Parameters();

  if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
    PRINT_INPUT_ERROR(
      "ensemble ttm/heat_ttm requires periodic boundary conditions in all directions.");
  }
  if (
    box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 || box.cpu_h[5] != 0 ||
    box.cpu_h[6] != 0 || box.cpu_h[7] != 0) {
    PRINT_INPUT_ERROR("ensemble ttm/heat_ttm only supports orthogonal boxes.");
  }
  if (group.empty()) {
    PRINT_INPUT_ERROR("ensemble ttm/heat_ttm requires at least one grouping method.");
  }

  const int ttm_offset = (type == EnsembleType::HEAT_TTM) ? 7 : 2;

  if (!is_valid_int(tokens[ttm_offset], &ttm_parameters.grouping_method)) {
    PRINT_INPUT_ERROR("TTM grouping method should be an integer.");
  }
  if (ttm_parameters.grouping_method < 0 || ttm_parameters.grouping_method >= group.size()) {
    PRINT_INPUT_ERROR("TTM grouping method out of range.");
  }

  if (!is_valid_int(tokens[ttm_offset + 1], &ttm_parameters.group_id)) {
    PRINT_INPUT_ERROR("TTM group ID should be an integer.");
  }
  if (
    ttm_parameters.group_id < 0 ||
    ttm_parameters.group_id >= group[ttm_parameters.grouping_method].number) {
    PRINT_INPUT_ERROR("TTM group ID out of range.");
  }
  if (group[ttm_parameters.grouping_method].cpu_size[ttm_parameters.group_id] <= 0) {
    PRINT_INPUT_ERROR("TTM metal group cannot be empty.");
  }

  if (type == EnsembleType::HEAT_TTM) {
    if (group[0].cpu_size[source] <= 0) {
      PRINT_INPUT_ERROR("Heat source group for ensemble heat_ttm cannot be empty.");
    }
    if (group[0].cpu_size[sink] <= 0) {
      PRINT_INPUT_ERROR("Heat sink group for ensemble heat_ttm cannot be empty.");
    }
    for (int n = 0; n < atom.number_of_atoms; ++n) {
      if (
        group[ttm_parameters.grouping_method].cpu_label[n] == ttm_parameters.group_id &&
        (group[0].cpu_label[n] == source || group[0].cpu_label[n] == sink)) {
        PRINT_INPUT_ERROR("TTM metal group cannot overlap with the heat source or sink group.");
      }
    }
  }

  if (!is_valid_real(tokens[ttm_offset + 2], &ttm_parameters.Ce)) {
    PRINT_INPUT_ERROR("Ce (electronic specific heat) should be a number.");
  }
  if (ttm_parameters.Ce <= 0.0) {
    PRINT_INPUT_ERROR("Ce should > 0.");
  }

  if (!is_valid_real(tokens[ttm_offset + 3], &ttm_parameters.rho_e)) {
    PRINT_INPUT_ERROR("rho_e (electronic density) should be a number.");
  }
  if (ttm_parameters.rho_e <= 0.0) {
    PRINT_INPUT_ERROR("rho_e should > 0.");
  }

  if (!is_valid_real(tokens[ttm_offset + 4], &ttm_parameters.kappa_e)) {
    PRINT_INPUT_ERROR("kappa_e (electronic thermal conductivity) should be a number.");
  }
  if (ttm_parameters.kappa_e < 0.0) {
    PRINT_INPUT_ERROR("kappa_e should >= 0.");
  }

  if (!is_valid_real(tokens[ttm_offset + 5], &ttm_parameters.gamma_p)) {
    PRINT_INPUT_ERROR("gamma_p (e-ph coupling friction) should be a number.");
  }
  if (ttm_parameters.gamma_p <= 0.0) {
    PRINT_INPUT_ERROR("gamma_p should > 0.");
  }

  if (!is_valid_real(tokens[ttm_offset + 6], &ttm_parameters.gamma_s)) {
    PRINT_INPUT_ERROR("gamma_s (stopping power friction) should be a number.");
  }
  if (ttm_parameters.gamma_s < 0.0) {
    PRINT_INPUT_ERROR("gamma_s should >= 0.");
  }

  if (!is_valid_real(tokens[ttm_offset + 7], &ttm_parameters.v_0)) {
    PRINT_INPUT_ERROR("v_0 (velocity threshold) should be a number.");
  }
  if (ttm_parameters.v_0 < 0.0) {
    PRINT_INPUT_ERROR("v_0 should >= 0.");
  }

  if (!is_valid_int(tokens[ttm_offset + 8], &ttm_parameters.nx)) {
    PRINT_INPUT_ERROR("nx (electron grid x) should be an integer.");
  }
  if (!is_valid_int(tokens[ttm_offset + 9], &ttm_parameters.ny)) {
    PRINT_INPUT_ERROR("ny (electron grid y) should be an integer.");
  }
  if (!is_valid_int(tokens[ttm_offset + 10], &ttm_parameters.nz)) {
    PRINT_INPUT_ERROR("nz (electron grid z) should be an integer.");
  }
  if (ttm_parameters.nx <= 0 || ttm_parameters.ny <= 0 || ttm_parameters.nz <= 0) {
    PRINT_INPUT_ERROR("Electron grid sizes must all be > 0.");
  }

  ttm_parameters.active_x_max = ttm_parameters.nx;
  ttm_parameters.active_y_max = ttm_parameters.ny;
  ttm_parameters.active_z_max = ttm_parameters.nz;

  const long long ttm_ngrid_total = 1LL * ttm_parameters.nx * ttm_parameters.ny * ttm_parameters.nz;
  if (ttm_ngrid_total > 2147483647LL) {
    PRINT_INPUT_ERROR("Too many electron grid points for ensemble ttm/heat_ttm.");
  }

  if (!is_valid_real(tokens[ttm_offset + 11], &ttm_parameters.T_e_init)) {
    PRINT_INPUT_ERROR("T_e_init (initial electron temperature) should be a number.");
  }
  if (ttm_parameters.T_e_init <= 0.0) {
    PRINT_INPUT_ERROR("T_e_init should > 0.");
  }

  int i = ttm_offset + 12;
  while (i < num_param) {
    if (tokens[i] == "ttm_out_interval") {
      if (!is_valid_int(tokens[i + 1], &ttm_parameters.out_interval)) {
        PRINT_INPUT_ERROR("ttm_out_interval should be an integer.");
      }
      if (ttm_parameters.out_interval <= 0) {
        PRINT_INPUT_ERROR("ttm_out_interval should > 0.");
      }
    } else if (tokens[i] == "ttm_infile") {
      ttm_parameters.infile = tokens[i + 1];
      if (ttm_parameters.infile.empty()) {
        PRINT_INPUT_ERROR("ttm_infile should be a valid file path.");
      }
    } else if (tokens[i] == "ttm_properties_file") {
      ttm_parameters.properties_file = tokens[i + 1];
      if (ttm_parameters.properties_file.empty()) {
        PRINT_INPUT_ERROR("ttm_properties_file should be a valid file path.");
      }
    } else if (tokens[i] == "ttm_source") {
      if (!is_valid_real(tokens[i + 1], &ttm_parameters.source)) {
        PRINT_INPUT_ERROR("ttm_source should be a number.");
      }
    } else if (tokens[i] == "ttm_active_x") {
      parse_ttm_active_range(
        tokens[i + 1],
        "x",
        ttm_parameters.nx,
        ttm_parameters.active_x_min,
        ttm_parameters.active_x_max);
    } else if (tokens[i] == "ttm_active_y") {
      parse_ttm_active_range(
        tokens[i + 1],
        "y",
        ttm_parameters.ny,
        ttm_parameters.active_y_min,
        ttm_parameters.active_y_max);
    } else if (tokens[i] == "ttm_active_z") {
      parse_ttm_active_range(
        tokens[i + 1],
        "z",
        ttm_parameters.nz,
        ttm_parameters.active_z_min,
        ttm_parameters.active_z_max);
    } else {
      PRINT_INPUT_ERROR("Unknown ensemble ttm/heat_ttm optional keyword.");
    }
    i += 2;
  }
}

static void print_ttm_settings(const TTM_Parameters& ttm_parameters)
{
  printf(
    "    TTM metal group is group %d in grouping method %d.\n",
    ttm_parameters.group_id,
    ttm_parameters.grouping_method);
  printf(
    "    Ce = %g, rho_e = %g, kappa_e = %g.\n",
    ttm_parameters.Ce,
    ttm_parameters.rho_e,
    ttm_parameters.kappa_e);
  printf(
    "    gamma_p = %g, gamma_s = %g, v_0 = %g.\n",
    ttm_parameters.gamma_p,
    ttm_parameters.gamma_s,
    ttm_parameters.v_0);
  printf(
    "    electron grid: %d x %d x %d.\n", ttm_parameters.nx, ttm_parameters.ny, ttm_parameters.nz);
  printf(
    "    active electron cells: x %d:%d, y %d:%d, z %d:%d.\n",
    ttm_parameters.active_x_min,
    ttm_parameters.active_x_max,
    ttm_parameters.active_y_min,
    ttm_parameters.active_y_max,
    ttm_parameters.active_z_min,
    ttm_parameters.active_z_max);
  if (ttm_parameters.infile.empty()) {
    printf("    uniform initial electron temperature is %g K.\n", ttm_parameters.T_e_init);
  } else {
    printf("    initial electron temperature is read from %s.\n", ttm_parameters.infile.c_str());
  }
  if (ttm_parameters.properties_file.empty()) {
    printf("    electron properties are spatially uniform.\n");
  } else {
    printf(
      "    electron cell properties are read from %s.\n", ttm_parameters.properties_file.c_str());
  }
  if (ttm_parameters.source != 0.0) {
    printf("    electron volumetric source is %g.\n", ttm_parameters.source);
  }
  printf(
    "    electron temperature snapshots are written every %d step(s) to "
    "ttm_electron_temperature.out.\n",
    ttm_parameters.out_interval);
}

static __global__ void gpu_map_atoms_to_grid(
  const int N_metal,
  const int offset,
  const int* __restrict__ g_group_contents,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const double dxinv,
  const double dyinv,
  const double dzinv,
  const int nx,
  const int ny,
  const int nz,
  int* __restrict__ g_atom_grid)
{
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < N_metal) {
    int n = g_group_contents[offset + m];
    double x = g_x[n];
    double y = g_y[n];
    double z = g_z[n];
    int ix = static_cast<int>(floor(x * dxinv));
    int iy = static_cast<int>(floor(y * dyinv));
    int iz = static_cast<int>(floor(z * dzinv));

    ix %= nx;
    iy %= ny;
    iz %= nz;
    if (ix < 0)
      ix += nx;
    if (iy < 0)
      iy += ny;
    if (iz < 0)
      iz += nz;

    g_atom_grid[m] = iz * ny * nx + iy * nx + ix;
  }
}

static __global__ void gpu_apply_ttm_force_half(
  const int N_metal,
  const int offset,
  const int* __restrict__ g_group_contents,
  const double* __restrict__ g_mass,
  const double* __restrict__ g_ttm_force,
  const double half_dt,
  double* __restrict__ g_vx,
  double* __restrict__ g_vy,
  double* __restrict__ g_vz)
{
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < N_metal) {
    int n = g_group_contents[offset + m];
    double inv_mass = 1.0 / g_mass[n];
    g_vx[n] += g_ttm_force[m] * half_dt * inv_mass;
    g_vy[n] += g_ttm_force[m + N_metal] * half_dt * inv_mass;
    g_vz[n] += g_ttm_force[m + 2 * N_metal] * half_dt * inv_mass;
  }
}

static __global__ void gpu_update_ttm_force(
  gpurandState* __restrict__ g_state,
  const int N_metal,
  const int offset,
  const int* __restrict__ g_group_contents,
  const double* __restrict__ g_Te,
  const int* __restrict__ g_active,
  const double* __restrict__ g_gamma_p,
  const int* __restrict__ g_atom_grid,
  const double gamma_s,
  const double time_step,
  const double v_0_sq,
  double* __restrict__ g_ttm_force,
  double* __restrict__ g_vx,
  double* __restrict__ g_vy,
  double* __restrict__ g_vz)
{
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < N_metal) {
    int n = g_group_contents[offset + m];
    int grid_idx = g_atom_grid[m];
    double Te = g_Te[grid_idx];
    if (g_active[grid_idx] == 0 || Te <= 0.0) {
      g_ttm_force[m] = 0.0;
      g_ttm_force[m + N_metal] = 0.0;
      g_ttm_force[m + 2 * N_metal] = 0.0;
      return;
    }
    if (Te < 0.0)
      Te = 0.0;
    const double gamma_p = g_gamma_p[grid_idx];
    if (gamma_p <= 0.0) {
      g_ttm_force[m] = 0.0;
      g_ttm_force[m + N_metal] = 0.0;
      g_ttm_force[m + 2 * N_metal] = 0.0;
      return;
    }

    double vx = g_vx[n];
    double vy = g_vy[n];
    double vz = g_vz[n];

    double vsq = vx * vx + vy * vy + vz * vz;
    double gamma = gamma_p;
    if (vsq > v_0_sq)
      gamma = gamma_p + gamma_s;

    double gfactor = sqrt(Te * 24.0 * K_B * gamma_p / time_step);

    gpurandState state = g_state[m];
    double fx = -gamma * vx + gfactor * (gpurand_uniform(&state) - 0.5);
    double fy = -gamma * vy + gfactor * (gpurand_uniform(&state) - 0.5);
    double fz = -gamma * vz + gfactor * (gpurand_uniform(&state) - 0.5);
    g_state[m] = state;

    g_ttm_force[m] = fx;
    g_ttm_force[m + N_metal] = fy;
    g_ttm_force[m + 2 * N_metal] = fz;
  }
}

static __global__ void gpu_accumulate_ttm_power(
  const int N_metal,
  const int offset,
  const int* __restrict__ g_group_contents,
  const int* __restrict__ g_active,
  const int* __restrict__ g_atom_grid,
  const double* __restrict__ g_ttm_force,
  const double* __restrict__ g_vx,
  const double* __restrict__ g_vy,
  const double* __restrict__ g_vz,
  const double time_unit_conversion,
  double* __restrict__ g_net_energy)
{
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < N_metal) {
    int n = g_group_contents[offset + m];
    int grid_idx = g_atom_grid[m];
    if (g_active[grid_idx] == 0) {
      return;
    }
    double vx = g_vx[n];
    double vy = g_vy[n];
    double vz = g_vz[n];
    double fx = g_ttm_force[m];
    double fy = g_ttm_force[m + N_metal];
    double fz = g_ttm_force[m + 2 * N_metal];
    const double power_fs = (fx * vx + fy * vy + fz * vz) / time_unit_conversion;
    atomicAdd(&g_net_energy[grid_idx], power_fs);
  }
}

void Ensemble_TTM::update_box_geometry(const Box& box)
{
  box_length_[0] = box.cpu_h[0];
  box_length_[1] = box.cpu_h[4];
  box_length_[2] = box.cpu_h[8];
  dx_ = box_length_[0] / nx_;
  dy_ = box_length_[1] / ny_;
  dz_ = box_length_[2] / nz_;
}

void Ensemble_TTM::open_electron_temperature_file()
{
  electron_temperature_file_ = my_fopen("ttm_electron_temperature.out", "w");
  fprintf(
    electron_temperature_file_,
    "# electron temperature snapshots for TTM\n"
    "# nx %d ny %d nz %d\n"
    "# active_x %d %d active_y %d %d active_z %d %d\n"
    "# properties_file %s\n"
    "# electron_source %.10e\n"
    "# output_interval %d step(s)\n"
    "# columns: ix iy iz T_e[K]\n",
    nx_,
    ny_,
    nz_,
    active_x_min_,
    active_x_max_,
    active_y_min_,
    active_y_max_,
    active_z_min_,
    active_z_max_,
    use_electron_properties_ ? "yes" : "no",
    electron_source_,
    electron_temperature_output_interval_);
}

void Ensemble_TTM::initialize_active_cells()
{
  electron_cell_active_.resize(ngrid_total_, 0);
  for (int iz = 0; iz < nz_; ++iz) {
    for (int iy = 0; iy < ny_; ++iy) {
      for (int ix = 0; ix < nx_; ++ix) {
        const bool active_x = ix + 1 >= active_x_min_ && ix + 1 <= active_x_max_;
        const bool active_y = iy + 1 >= active_y_min_ && iy + 1 <= active_y_max_;
        const bool active_z = iz + 1 >= active_z_min_ && iz + 1 <= active_z_max_;
        if (active_x && active_y && active_z) {
          electron_cell_active_[iz * ny_ * nx_ + iy * nx_ + ix] = 1;
        }
      }
    }
  }
}

void Ensemble_TTM::apply_active_cell_mask()
{
  for (int i = 0; i < ngrid_total_; ++i) {
    if (electron_cell_active_[i] == 0) {
      T_electron_[i] = 0.0;
      T_electron_old_[i] = 0.0;
      if (i < static_cast<int>(electron_heat_capacity_.size())) {
        electron_heat_capacity_[i] = 0.0;
        electron_thermal_conductivity_[i] = 0.0;
        electron_gamma_p_nat_[i] = 0.0;
        electron_eta_[i] = 0.0;
      }
    }
  }
}

void Ensemble_TTM::load_initial_electron_temperatures(const std::string& filename)
{
  if (filename.empty()) {
    apply_active_cell_mask();
    return;
  }

  std::ifstream input(filename);
  if (!input) {
    std::string error = "Could not open ttm_infile.";
    PRINT_INPUT_ERROR(error.c_str());
  }

  std::vector<int> is_set(ngrid_total_, 0);
  int num_set = 0;
  std::string line;
  while (std::getline(input, line)) {
    const size_t first_nonblank = line.find_first_not_of(" \t\r\n");
    if (first_nonblank == std::string::npos) {
      continue;
    }
    if (line[first_nonblank] == '#') {
      continue;
    }

    std::istringstream iss(line.substr(first_nonblank));
    int ix = 0;
    int iy = 0;
    int iz = 0;
    double Te = 0.0;
    if (!(iss >> ix >> iy >> iz >> Te)) {
      std::string error = "Invalid line in ttm_infile.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (ix < 1 || ix > nx_ || iy < 1 || iy > ny_ || iz < 1 || iz > nz_) {
      std::string error = "Grid index in ttm_infile is out of range.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    const int idx = (iz - 1) * ny_ * nx_ + (iy - 1) * nx_ + (ix - 1);
    if (is_set[idx]) {
      std::string error = "Duplicate grid point found in ttm_infile.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (Te < 0.0) {
      std::string error = "Electron temperatures in ttm_infile should >= 0.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (electron_cell_active_[idx] == 0 && Te != 0.0) {
      std::string error = "Electron temperatures in inactive ttm cells should be 0.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    T_electron_[idx] = Te;
    T_electron_old_[idx] = Te;
    is_set[idx] = 1;
    ++num_set;
  }

  if (num_set != ngrid_total_) {
    std::string error = "ttm_infile did not set all electron grid temperatures.";
    PRINT_INPUT_ERROR(error.c_str());
  }

  apply_active_cell_mask();
}

void Ensemble_TTM::load_electron_properties(const std::string& filename)
{
  if (filename.empty()) {
    return;
  }

  std::ifstream input(filename);
  if (!input) {
    std::string error = "Could not open ttm_properties_file.";
    PRINT_INPUT_ERROR(error.c_str());
  }

  std::vector<int> is_set(ngrid_total_, 0);
  int num_set = 0;
  std::string line;
  while (std::getline(input, line)) {
    const size_t first_nonblank = line.find_first_not_of(" \t\r\n");
    if (first_nonblank == std::string::npos) {
      continue;
    }
    if (line[first_nonblank] == '#') {
      continue;
    }

    std::istringstream iss(line.substr(first_nonblank));
    int ix = 0;
    int iy = 0;
    int iz = 0;
    double c_vol = 0.0;
    double kappa = 0.0;
    double gamma_p_local = 0.0;
    double eta = 0.0;
    if (!(iss >> ix >> iy >> iz >> c_vol >> kappa >> gamma_p_local >> eta)) {
      std::string error = "Invalid line in ttm_properties_file.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (ix < 1 || ix > nx_ || iy < 1 || iy > ny_ || iz < 1 || iz > nz_) {
      std::string error = "Grid index in ttm_properties_file is out of range.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (c_vol < 0.0 || kappa < 0.0 || gamma_p_local < 0.0) {
      std::string error = "Cell properties in ttm_properties_file should be >= 0.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    if (eta < 0.0 || eta > 1.0) {
      std::string error = "eta in ttm_properties_file should be between 0 and 1.";
      PRINT_INPUT_ERROR(error.c_str());
    }

    const int idx = (iz - 1) * ny_ * nx_ + (iy - 1) * nx_ + (ix - 1);
    if (is_set[idx]) {
      std::string error = "Duplicate grid point found in ttm_properties_file.";
      PRINT_INPUT_ERROR(error.c_str());
    }
    electron_heat_capacity_[idx] = c_vol;
    electron_thermal_conductivity_[idx] = kappa / 1000.0;
    electron_gamma_p_nat_[idx] = gamma_p_local * TIME_UNIT_CONVERSION / 1000.0;
    electron_eta_[idx] = eta;
    is_set[idx] = 1;
    ++num_set;
  }

  if (num_set != ngrid_total_) {
    std::string error = "ttm_properties_file did not set all electron grid properties.";
    PRINT_INPUT_ERROR(error.c_str());
  }
}

static inline double safe_effective_kappa(const double a, const double b)
{
  if (a <= 0.0 || b <= 0.0) {
    return 0.0;
  }
  return 2.0 * a * b / (a + b);
}

void Ensemble_TTM::write_electron_temperature_snapshot(const int step)
{
  fprintf(electron_temperature_file_, "# step %d\n", step);
  for (int iz = 0; iz < nz_; ++iz) {
    for (int iy = 0; iy < ny_; ++iy) {
      for (int ix = 0; ix < nx_; ++ix) {
        const int idx = iz * ny_ * nx_ + iy * nx_ + ix;
        fprintf(
          electron_temperature_file_, "%d %d %d %.10e\n", ix + 1, iy + 1, iz + 1, T_electron_[idx]);
      }
    }
  }
  fflush(electron_temperature_file_);
}

void Ensemble_TTM::close_electron_temperature_file()
{
  if (electron_temperature_file_ != nullptr) {
    fclose(electron_temperature_file_);
    electron_temperature_file_ = nullptr;
  }
}

void Ensemble_TTM::initialize_ttm_random_states()
{
  curand_states_metal_.resize(N_metal_);
  int grid_size_metal = (N_metal_ - 1) / 128 + 1;
  initialize_curand_states<<<grid_size_metal, 128>>>(curand_states_metal_.data(), N_metal_, rand());
  GPU_CHECK_KERNEL
}

void Ensemble_TTM::initialize_electron_grid(
  double T_e_init,
  const std::string& electron_temperature_init_file_input,
  const std::string& electron_property_file_input,
  const Box& box)
{
  update_box_geometry(box);
  initialize_active_cells();

  T_electron_.resize(ngrid_total_, T_e_init);
  T_electron_old_.resize(ngrid_total_, T_e_init);
  electron_heat_capacity_.resize(ngrid_total_, Ce_ * rho_e_);
  electron_thermal_conductivity_.resize(ngrid_total_, kappa_e_);
  electron_gamma_p_nat_.resize(ngrid_total_, gamma_p_nat_);
  electron_eta_.resize(ngrid_total_, 0.0);
  if (!use_electron_properties_) {
    for (int i = 0; i < ngrid_total_; ++i) {
      if (electron_cell_active_[i]) {
        electron_eta_[i] = 1.0;
      }
    }
  }
  load_electron_properties(electron_property_file_input);
  load_initial_electron_temperatures(electron_temperature_init_file_input);
}

void Ensemble_TTM::initialize_ttm_gpu_data()
{
  gpu_T_electron_.resize(ngrid_total_);
  gpu_T_electron_.fill(0);
  gpu_electron_cell_active_.resize(ngrid_total_);
  gpu_electron_cell_active_.fill(0);
  gpu_electron_gamma_p_nat_.resize(ngrid_total_);
  gpu_electron_gamma_p_nat_.fill(0);
  gpu_net_energy_.resize(ngrid_total_);
  gpu_net_energy_.fill(0);
  gpu_atom_grid_index_.resize(N_metal_);
  gpu_atom_grid_index_.fill(0);
  gpu_ttm_force_.resize(N_metal_ * 3);
  gpu_ttm_force_.fill(0);

  gpu_T_electron_.copy_from_host(T_electron_.data());
  gpu_electron_cell_active_.copy_from_host(electron_cell_active_.data());
  gpu_electron_gamma_p_nat_.copy_from_host(electron_gamma_p_nat_.data());
  open_electron_temperature_file();
  write_electron_temperature_snapshot(0);
}

void Ensemble_TTM::initialize_ttm_common(
  EnsembleType type_input,
  int ttm_group_size,
  int ttm_group_offset,
  const TTM_Parameters& ttm_parameters,
  const Box& box)
{
  type = type_input;

  ttm_grouping_method_ = ttm_parameters.grouping_method;
  N_metal_ = ttm_group_size;
  offset_metal_ = ttm_group_offset;
  initialize_ttm_random_states();

  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;

  // Input units are converted to internal GPUMD units:
  //   kappa_e : eV / (ps * K * A)
  //   gamma_* : mass / ps
  //   v_0     : A / ps
  Ce_ = ttm_parameters.Ce;
  rho_e_ = ttm_parameters.rho_e;
  kappa_e_ = ttm_parameters.kappa_e / 1000.0;
  gamma_p_ = ttm_parameters.gamma_p;
  gamma_s_ = ttm_parameters.gamma_s;
  gamma_p_nat_ = gamma_p_ * TIME_UNIT_CONVERSION / 1000.0;
  gamma_s_nat_ = gamma_s_ * TIME_UNIT_CONVERSION / 1000.0;
  double v_0_nat = ttm_parameters.v_0 * TIME_UNIT_CONVERSION / 1000.0;
  v_0_sq_ = v_0_nat * v_0_nat;
  electron_source_ = ttm_parameters.source / 1000.0;
  use_electron_properties_ = !ttm_parameters.properties_file.empty();

  nx_ = ttm_parameters.nx;
  ny_ = ttm_parameters.ny;
  nz_ = ttm_parameters.nz;
  ngrid_total_ = nx_ * ny_ * nz_;
  active_x_min_ = ttm_parameters.active_x_min;
  active_x_max_ = ttm_parameters.active_x_max;
  active_y_min_ = ttm_parameters.active_y_min;
  active_y_max_ = ttm_parameters.active_y_max;
  active_z_min_ = ttm_parameters.active_z_min;
  active_z_max_ = ttm_parameters.active_z_max;
  electron_temperature_output_interval_ = ttm_parameters.out_interval;

  initialize_electron_grid(
    ttm_parameters.T_e_init, ttm_parameters.infile, ttm_parameters.properties_file, box);
  initialize_ttm_gpu_data();
}

Ensemble_TTM::Ensemble_TTM(
  const std::vector<std::string>& tokens,
  const Atom& atom,
  const Box& box,
  const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (tokens[1] == "heat_ttm") {
    type = EnsembleType::HEAT_TTM;
    use_heat_lan_ = true;
    if (num_param < 19 || (num_param - 19) % 2 != 0) {
      PRINT_INPUT_ERROR(
        "ensemble heat_ttm should have 17 required parameters plus optional key-value pairs.");
    }

    if (!is_valid_real(tokens[2], &temperature)) {
      PRINT_INPUT_ERROR("Temperature should be a number.");
    }
    if (temperature <= 0.0) {
      PRINT_INPUT_ERROR("Temperature should > 0.");
    }
    if (!is_valid_real(tokens[3], &temperature_coupling)) {
      PRINT_INPUT_ERROR("Temperature coupling should be a number.");
    }
    if (temperature_coupling < 1.0) {
      PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
    }
    if (!is_valid_real(tokens[4], &delta_temperature)) {
      PRINT_INPUT_ERROR("Temperature difference should be a number.");
    }
    if (delta_temperature >= temperature || delta_temperature <= -temperature) {
      PRINT_INPUT_ERROR("|Temperature difference| is too large.");
    }
    if (!is_valid_int(tokens[5], &source)) {
      PRINT_INPUT_ERROR("Group ID for heat source should be an integer.");
    }
    if (!is_valid_int(tokens[6], &sink)) {
      PRINT_INPUT_ERROR("Group ID for heat sink should be an integer.");
    }
    if (group.empty()) {
      PRINT_INPUT_ERROR("Cannot heat/cold without grouping method.");
    }
    if (source == sink) {
      PRINT_INPUT_ERROR("Source and sink cannot be the same group.");
    }
    if (source < 0) {
      PRINT_INPUT_ERROR("Group ID for heat source should >= 0.");
    }
    if (source >= group[0].number) {
      PRINT_INPUT_ERROR("Group ID for heat source should < #groups.");
    }
    if (sink < 0) {
      PRINT_INPUT_ERROR("Group ID for heat sink should >= 0.");
    }
    if (sink >= group[0].number) {
      PRINT_INPUT_ERROR("Group ID for heat sink should < #groups.");
    }
  } else if (tokens[1] == "ttm") {
    type = EnsembleType::TTM;
    use_heat_lan_ = false;
    if (num_param < 14 || (num_param - 14) % 2 != 0) {
      PRINT_INPUT_ERROR(
        "ensemble ttm should have 12 required parameters plus optional key-value pairs.");
    }
    temperature = 0.0;
    temperature_coupling = 0.0;
    delta_temperature = 0.0;
    source = -1;
    sink = -1;
  } else {
    PRINT_INPUT_ERROR("Invalid TTM ensemble type.");
  }

  parse_ttm_parameters(type, tokens, atom, box, group, source, sink, parameters_);

  if (use_heat_lan_) {
    printf("Integrate with heating/cooling and TTM for this run.\n");
    printf("    choose the Two-Temperature Model (TTM) + Langevin method.\n");
    printf("    average temperature is %g K.\n", temperature);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    printf("    delta_T is %g K.\n", delta_temperature);
    printf("    T_hot is %g K.\n", temperature + delta_temperature);
    printf("    T_cold is %g K.\n", temperature - delta_temperature);
    printf("    heat source is group %d in grouping method 0.\n", source);
    printf("    heat sink is group %d in grouping method 0.\n", sink);
  } else {
    printf("Integrate with pure Two-Temperature Model (TTM) for this run.\n");
  }
  print_ttm_settings(parameters_);
}

void Ensemble_TTM::initialize_run(const double, Atom&, Box& box, const std::vector<Group>& group)
{
  if (use_heat_lan_) {
    N_source_ = group[0].cpu_size[source];
    N_sink_ = group[0].cpu_size[sink];
    offset_source_ = group[0].cpu_size_sum[source];
    offset_sink_ = group[0].cpu_size_sum[sink];

    c1_ = exp(-0.5 / temperature_coupling);
    c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
    c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

    curand_states_source_.resize(N_source_);
    curand_states_sink_.resize(N_sink_);
    int grid_size_source = (N_source_ - 1) / 128 + 1;
    int grid_size_sink = (N_sink_ - 1) / 128 + 1;
    initialize_curand_states<<<grid_size_source, 128>>>(
      curand_states_source_.data(), N_source_, rand());
    GPU_CHECK_KERNEL
    initialize_curand_states<<<grid_size_sink, 128>>>(curand_states_sink_.data(), N_sink_, rand());
    GPU_CHECK_KERNEL
    initialize_group_kinetic_energy_workspace(group[0].number);
  } else {
    N_source_ = 0;
    N_sink_ = 0;
    offset_source_ = 0;
    offset_sink_ = 0;
    curand_states_source_.resize(0);
    curand_states_sink_.resize(0);
  }

  const int ttm_grouping_method = parameters_.grouping_method;
  const int ttm_group_id = parameters_.group_id;
  initialize_ttm_common(
    type,
    group[ttm_grouping_method].cpu_size[ttm_group_id],
    group[ttm_grouping_method].cpu_size_sum[ttm_group_id],
    parameters_,
    box);
}

Ensemble_TTM::~Ensemble_TTM(void) { close_electron_temperature_file(); }

void Ensemble_TTM::finalize_run(const Atom&, const Box&) { close_electron_temperature_file(); }

void Ensemble_TTM::integrate_heat_lan_half(
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();
  const int Ng = group[0].number;
  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] += ek2[source] * 0.5;
  energy_transferred[1] += ek2[sink] * 0.5;

  gpu_langevin<<<(N_source_ - 1) / 128 + 1, 128>>>(
    curand_states_source_.data(),
    N_source_,
    offset_source_,
    group[0].contents.data(),
    c1_,
    c2_source_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_langevin<<<(N_sink_ - 1) / 128 + 1, 128>>>(
    curand_states_sink_.data(),
    N_sink_,
    offset_sink_,
    group[0].contents.data(),
    c1_,
    c2_sink_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] -= ek2[source] * 0.5;
  energy_transferred[1] -= ek2[sink] * 0.5;
}

void Ensemble_TTM::apply_ttm_force_half(
  const double half_time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();
  const int gm = ttm_grouping_method_;
  gpu_apply_ttm_force_half<<<(N_metal_ - 1) / 128 + 1, 128>>>(
    N_metal_,
    offset_metal_,
    group[gm].contents.data(),
    mass.data(),
    gpu_ttm_force_.data(),
    half_time_step,
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}

void Ensemble_TTM::update_ttm_force(
  const double time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = position_per_atom.size() / 3;
  const int gm = ttm_grouping_method_;

  gpu_map_atoms_to_grid<<<(N_metal_ - 1) / 128 + 1, 128>>>(
    N_metal_,
    offset_metal_,
    group[gm].contents.data(),
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    nx_ / box_length_[0],
    ny_ / box_length_[1],
    nz_ / box_length_[2],
    nx_,
    ny_,
    nz_,
    gpu_atom_grid_index_.data());
  GPU_CHECK_KERNEL

  gpu_net_energy_.fill(0);

  gpu_update_ttm_force<<<(N_metal_ - 1) / 128 + 1, 128>>>(
    curand_states_metal_.data(),
    N_metal_,
    offset_metal_,
    group[gm].contents.data(),
    gpu_T_electron_.data(),
    gpu_electron_cell_active_.data(),
    gpu_electron_gamma_p_nat_.data(),
    gpu_atom_grid_index_.data(),
    gamma_s_nat_,
    time_step,
    v_0_sq_,
    gpu_ttm_force_.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}

void Ensemble_TTM::accumulate_ttm_power(
  const std::vector<Group>& group, GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = velocity_per_atom.size() / 3;
  const int gm = ttm_grouping_method_;
  gpu_accumulate_ttm_power<<<(N_metal_ - 1) / 128 + 1, 128>>>(
    N_metal_,
    offset_metal_,
    group[gm].contents.data(),
    gpu_electron_cell_active_.data(),
    gpu_atom_grid_index_.data(),
    gpu_ttm_force_.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    TIME_UNIT_CONVERSION,
    gpu_net_energy_.data());
  GPU_CHECK_KERNEL
}

void Ensemble_TTM::update_electron_temperature(const double time_step, const int step)
{
  double dt_fs = time_step * TIME_UNIT_CONVERSION;
  double del_vol = dx_ * dy_ * dz_;

  std::vector<double> net_energy_cpu(ngrid_total_);
  gpu_net_energy_.copy_to_host(net_energy_cpu.data());

  int num_inner_steps = 1;
  double inner_dt = dt_fs;

  const double voxel_coeff = 1.0 / (dx_ * dx_) + 1.0 / (dy_ * dy_) + 1.0 / (dz_ * dz_);
  double fourier_max = 0.0;
  for (int i = 0; i < ngrid_total_; ++i) {
    if (electron_heat_capacity_[i] > 0.0 && electron_thermal_conductivity_[i] > 0.0) {
      const double fourier =
        2.0 * electron_thermal_conductivity_[i] * voxel_coeff / electron_heat_capacity_[i];
      if (fourier > fourier_max) {
        fourier_max = fourier;
      }
    }
  }

  if (fourier_max > 0.0) {
    double stability = 1.0 - fourier_max * inner_dt;
    if (stability < 0.0) {
      inner_dt = 1.0 / fourier_max;
      num_inner_steps = static_cast<int>(dt_fs / inner_dt) + 1;
      inner_dt = dt_fs / static_cast<double>(num_inner_steps);
      if (num_inner_steps > 1000000) {
        printf(
          "Warning: too many inner timesteps (%d) in TTM electron diffusion.\n", num_inner_steps);
      }
    }
  }

  for (int istep = 0; istep < num_inner_steps; istep++) {
    for (int i = 0; i < ngrid_total_; i++) {
      T_electron_old_[i] = T_electron_[i];
    }

    for (int iz = 0; iz < nz_; iz++) {
      for (int iy = 0; iy < ny_; iy++) {
        for (int ix = 0; ix < nx_; ix++) {
          int idx = iz * ny_ * nx_ + iy * nx_ + ix;
          const double T_center = T_electron_old_[idx];
          if (electron_cell_active_[idx] == 0 || T_center <= 0.0) {
            T_electron_[idx] = 0.0;
            continue;
          }

          int xr = (ix + 1 < nx_) ? ix + 1 : 0;
          int xl = (ix - 1 >= 0) ? ix - 1 : nx_ - 1;
          int yr = (iy + 1 < ny_) ? iy + 1 : 0;
          int yl = (iy - 1 >= 0) ? iy - 1 : ny_ - 1;
          int zr = (iz + 1 < nz_) ? iz + 1 : 0;
          int zl = (iz - 1 >= 0) ? iz - 1 : nz_ - 1;

          const int idx_xr = iz * ny_ * nx_ + iy * nx_ + xr;
          const int idx_xl = iz * ny_ * nx_ + iy * nx_ + xl;
          const int idx_yr = iz * ny_ * nx_ + yr * nx_ + ix;
          const int idx_yl = iz * ny_ * nx_ + yl * nx_ + ix;
          const int idx_zr = zr * ny_ * nx_ + iy * nx_ + ix;
          const int idx_zl = zl * ny_ * nx_ + iy * nx_ + ix;
          int left = 1;
          int right = 1;
          int in = 1;
          int out = 1;
          int up = 1;
          int down = 1;
          if (!(electron_cell_active_[idx_xl] && T_electron_old_[idx_xl] > 0.0))
            left = 0;
          if (!(electron_cell_active_[idx_xr] && T_electron_old_[idx_xr] > 0.0))
            right = 0;
          if (!(electron_cell_active_[idx_yr] && T_electron_old_[idx_yr] > 0.0))
            in = 0;
          if (!(electron_cell_active_[idx_yl] && T_electron_old_[idx_yl] > 0.0))
            out = 0;
          if (!(electron_cell_active_[idx_zr] && T_electron_old_[idx_zr] > 0.0))
            up = 0;
          if (!(electron_cell_active_[idx_zl] && T_electron_old_[idx_zl] > 0.0))
            down = 0;

          const double c_vol = electron_heat_capacity_[idx];
          if (c_vol <= 0.0) {
            T_electron_[idx] = 0.0;
            continue;
          }

          const double k_center = electron_thermal_conductivity_[idx];
          const double diffusion =
            safe_effective_kappa(electron_thermal_conductivity_[idx_xl], k_center) *
              (T_electron_old_[idx_xl] - T_center) / (dx_ * dx_) * left +
            safe_effective_kappa(electron_thermal_conductivity_[idx_xr], k_center) *
              (T_electron_old_[idx_xr] - T_center) / (dx_ * dx_) * right +
            safe_effective_kappa(electron_thermal_conductivity_[idx_yl], k_center) *
              (T_electron_old_[idx_yl] - T_center) / (dy_ * dy_) * out +
            safe_effective_kappa(electron_thermal_conductivity_[idx_yr], k_center) *
              (T_electron_old_[idx_yr] - T_center) / (dy_ * dy_) * in +
            safe_effective_kappa(electron_thermal_conductivity_[idx_zl], k_center) *
              (T_electron_old_[idx_zl] - T_center) / (dz_ * dz_) * down +
            safe_effective_kappa(electron_thermal_conductivity_[idx_zr], k_center) *
              (T_electron_old_[idx_zr] - T_center) / (dz_ * dz_) * up;

          T_electron_[idx] = T_center + inner_dt / c_vol *
                                          (diffusion - net_energy_cpu[idx] / del_vol +
                                           electron_source_ * electron_eta_[idx]);
        }
      }
    }
  }

  for (int i = 0; i < ngrid_total_; ++i) {
    if (electron_cell_active_[i] == 0) {
      T_electron_[i] = 0.0;
    } else if (T_electron_[i] < 0.0) {
      PRINT_INPUT_ERROR("Electronic temperature dropped below zero.");
    }
  }

  gpu_T_electron_.copy_from_host(T_electron_.data());
  const int output_step = step + 1;
  if (output_step % electron_temperature_output_interval_ == 0) {
    write_electron_temperature_snapshot(output_step);
  }
}

void Ensemble_TTM::compute1(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  update_box_geometry(box);

  if (use_heat_lan_) {
    integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
  }

  apply_ttm_force_half(0.5 * time_step, group, atom.mass, atom.velocity_per_atom);

  velocity_verlet(
    true,
    time_step,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);
}

void Ensemble_TTM::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force)
{
  update_box_geometry(box);

  update_ttm_force(time_step, group, atom.position_per_atom, atom.velocity_per_atom);

  velocity_verlet(
    false,
    time_step,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);

  if (use_heat_lan_) {
    integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
  }

  apply_ttm_force_half(0.5 * time_step, group, atom.mass, atom.velocity_per_atom);

  accumulate_ttm_power(group, atom.velocity_per_atom);

  update_electron_temperature(time_step, step);

  find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    atom.potential_per_atom,
    atom.velocity_per_atom,
    atom.virial_per_atom,
    thermo);
}
