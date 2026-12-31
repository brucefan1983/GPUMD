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
For elasticity, differentiate the first Piola-Kirchhoff stress
P = -W^T F^(-T) / V0 along the six selected entries of F. The virial W
uses position as its first index. For F = I + d e_k e_l^T, only column
k of W^T needs the correction from F^(-T). Shears use one off-diagonal
entry of F, with no factor of two.

Major contributors:
  Zheyong Fan: Initial implementation.
  Benrui Tang: Full elastic tensor and directional cohesive-energy scans.
------------------------------------------------------------------------------*/

#include "cohesive.cuh"
#include "force/force.cuh"
#include "minimize/minimizer_fire.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>

constexpr int max_relaxation_steps = 1000;
constexpr double force_tolerance = 3.0e-5;

static void __global__ deform_position(
  const int N,
  const double* old_inv,
  const double* new_h,
  const double* old_x,
  const double* old_y,
  const double* old_z,
  double* new_x,
  double* new_y,
  double* new_z)
{
  const int n = blockDim.x * blockIdx.x + threadIdx.x;
  if (n < N) {
    double u = old_inv[0] * old_x[n] + old_inv[1] * old_y[n] + old_inv[2] * old_z[n];
    double v = old_inv[3] * old_x[n] + old_inv[4] * old_y[n] + old_inv[5] * old_z[n];
    double w = old_inv[6] * old_x[n] + old_inv[7] * old_y[n] + old_inv[8] * old_z[n];

    new_x[n] = new_h[0] * u + new_h[1] * v + new_h[2] * w;
    new_y[n] = new_h[3] * u + new_h[4] * v + new_h[5] * w;
    new_z[n] = new_h[6] * u + new_h[7] * v + new_h[8] * w;
  }
}

void Cohesive::deform_box(
  const int N,
  const D& cpu_d,
  Box& old_box,
  Box& new_box,
  GPU_Vector<double>& position_per_atom,
  const GPU_Vector<double>& old_box_inv)
{
  new_box.pbc_x = old_box.pbc_x;
  new_box.pbc_y = old_box.pbc_y;
  new_box.pbc_z = old_box.pbc_z;

  if (deformation_type_ == 0) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        new_box.cpu_h[r + c * 3] = cpu_d.data[r * 3 + c] * old_box.cpu_h[r + c * 3];
      }
    }
  } else {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double tmp = 0.0f;
        for (int k = 0; k < 3; ++k) {
          tmp += cpu_d.data[r * 3 + k] * old_box.cpu_h[k * 3 + c];
        }
        new_box.cpu_h[r * 3 + c] = tmp + old_box.cpu_h[r * 3 + c];
      }
    }
  }

  new_box.get_inverse();
  new_box_h_.copy_from_host(new_box.cpu_h, 9);

  deform_position<<<(N - 1) / 128 + 1, 128>>>(
    N,
    old_box_inv.data(),
    new_box_h_.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    new_position_per_atom_.data(),
    new_position_per_atom_.data() + N,
    new_position_per_atom_.data() + N * 2);
}

void Cohesive::parse(const std::vector<std::string>& tokens, int type)
{
  if (type == 0) {
    parse_cohesive(tokens);
  } else if (type == 1) {
    parse_elastic(tokens);
  }
}

void Cohesive::parse_cohesive(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  printf("Compute cohesive energy.\n");
  if (num_param != 4) {
    PRINT_INPUT_ERROR("compute_cohesive should have 3 parameters.\n");
  }

  if (!is_valid_real(tokens[1], &start_factor_)) {
    PRINT_INPUT_ERROR("start_factor should be a number.\n");
  }
  if (start_factor_ <= 0) {
    PRINT_INPUT_ERROR("start_factor should be positive.\n");
  }
  printf("    start_factor = %g.\n", start_factor_);

  if (!is_valid_real(tokens[2], &end_factor_)) {
    PRINT_INPUT_ERROR("end_factor should be a number.\n");
  }
  if (end_factor_ <= start_factor_) {
    PRINT_INPUT_ERROR("end_factor should > start_factor.\n");
  }
  printf("    end_factor = %g.\n", end_factor_);

  if (!is_valid_int(tokens[3], &deform_d_)) {
    PRINT_INPUT_ERROR("deform direction should be an integer.\n");
  }
  if (deform_d_ < 0 || deform_d_ > 6) {
    PRINT_INPUT_ERROR("deform direction should >=0 and <= 6.\n");
  }
  num_points_ = round((end_factor_ - start_factor_) * 1000) + 1;
  printf("    num_points = %d.\n", num_points_);

  const char* deform_mode[] = {
    "uniaxial", "uniaxial", "uniaxial", "biaxial", "biaxial", "biaxial", "triaxial"};
  const char* deform_dir[] = {"x", "y", "z", "xy", "yz", "xz", "xyz"};
  printf("    deform mode = %s - %s .\n", deform_mode[deform_d_], deform_dir[deform_d_]);

  delta_factor_ = 0.001;
  deformation_type_ = 0;
}

void Cohesive::parse_elastic(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  printf("Compute elastic constants.\n");
  if (num_param != 2) {
    PRINT_INPUT_ERROR("compute_elastic should have 1 parameter.\n");
  }

  if (!is_valid_real(tokens[1], &strain_) || !std::isfinite(strain_)) {
    PRINT_INPUT_ERROR("strain should be a number.\n");
  }
  if (strain_ < 0.005) {
    PRINT_INPUT_ERROR("strain should >= 0.005.\n");
  } else if (strain_ > 0.1) {
    PRINT_INPUT_ERROR("strain should <= 0.1.\n");
  }
  printf("    strain = %g.\n", strain_);

  deformation_type_ = 1;
}

void Cohesive::compute_elastic(Box& box, Atom& atom, std::vector<Group>& group, Force& force)
{
  constexpr int voigt[] = {0, 4, 8, 5, 6, 1};
  const int N = atom.number_of_atoms;
  const double volume = box.get_volume();
  if (!std::isfinite(volume) || volume <= 0.0) {
    PRINT_INPUT_ERROR("compute_elastic requires a positive finite reference volume.");
  }
  const double scale = -PRESSURE_UNIT_CONVERSION / volume;
  Minimizer_FIRE minimizer(N, max_relaxation_steps, force_tolerance);
  GPU_Vector<double> reference(3 * size_t(N));
  reference.copy_from_device(atom.position_per_atom.data());
  double C[6][6] = {};
  for (int n = 0; n <= 12; ++n) {
    const int b = n == 0 ? 0 : (n - 1) / 2;
    const int k = voigt[b] / 3;
    const int l = voigt[b] % 3;
    const double d = n == 0 ? 0.0 : (n % 2 ? -strain_ : strain_);
    D deformation = {};
    deformation.data[voigt[b]] = d;
    Box new_box;
    deform_box(N, deformation, box, new_box, reference, old_box_inv_);
    const auto result =
      minimizer.relax_fixed(force, new_box, atom, new_position_per_atom_, group, true);
    printf("    Elastic point %d: f_max = %.9g eV/A.\n", n, result.force_max);
    if (!(result.force_max < force_tolerance) || !std::isfinite(result.energy)) {
      fprintf(
        stderr,
        "Elastic point %d (F_%c%c increment %g), f_max = %.9g eV/A.\n",
        n,
        'x' + k,
        'x' + l,
        d,
        result.force_max);
      PRINT_INPUT_ERROR("compute_elastic requires a converged fixed-cell FIRE relaxation.");
    }
    double peak = 0.0;
    for (double w : result.virial) {
      if (!std::isfinite(w)) {
        PRINT_INPUT_ERROR("Non-finite virial in compute_elastic.");
      }
      peak = std::fmax(peak, std::abs(w * scale));
    }
    if (n == 0) {
      printf("    Maximum reference stress component = %.9g GPa.\n", peak);
      reference.copy_from_device(new_position_per_atom_.data());
      continue;
    }
    const double factor = k == l ? d / (1.0 + d) : d;
    for (int a = 0; a < 6; ++a) {
      const int i = voigt[a] / 3;
      const int j = voigt[a] % 3;
      double w = result.virial[VIRIAL_ROW_MAJOR[3 * j + i]];
      if (j == k) {
        w -= factor * result.virial[VIRIAL_ROW_MAJOR[3 * l + i]];
      }
      C[a][b] += d < 0.0 ? -w : w;
    }
  }

  double asymmetry = 0.0;
  for (int a = 0; a < 6; ++a) {
    for (int b = a; b < 6; ++b) {
      const double ab = C[a][b] * scale / (2 * strain_);
      const double ba = C[b][a] * scale / (2 * strain_);
      if (!std::isfinite(ab) || !std::isfinite(ba)) {
        PRINT_INPUT_ERROR("Non-finite elastic constant.");
      }
      asymmetry = std::fmax(asymmetry, std::abs(ab - ba));
      C[a][b] = C[b][a] = 0.5 * (ab + ba);
    }
  }
  printf("    Maximum elastic asymmetry = %.9g GPa.\n", asymmetry);
  FILE* fid = my_fopen("elastic.out", "w");
  fprintf(fid, "# Elastic Constants Matrix (GPa):\n");
  printf("\nElastic Constants Matrix (GPa):\n");
  printf("        1         2         3         4         5         6\n");
  for (int i = 0; i < 6; ++i) {
    printf("%d  ", i + 1);
    for (int j = 0; j < 6; ++j) {
      printf("%8.3f  ", C[i][j]);
      fprintf(fid, "%8.3f  ", C[i][j]);
    }
    printf("\n");
    fprintf(fid, "\n");
  }
  fclose(fid);
  printf("Elastic Constants have been computed.\n");
}

void Cohesive::compute(Box& box, Atom& atom, std::vector<Group>& group, Force& force)
{
  const int N = atom.number_of_atoms;
  new_position_per_atom_.resize(3 * size_t(N));
  old_box_inv_.resize(9);
  new_box_h_.resize(9);
  old_box_inv_.copy_from_host(box.cpu_h + 9);
  if (deformation_type_ == 1) {
    compute_elastic(box, atom, group, force);
    return;
  }

  Minimizer_FIRE minimizer(N, max_relaxation_steps, force_tolerance);
  std::vector<double> energies(num_points_);
  for (int n = 0; n < num_points_; ++n) {
    const double factor = start_factor_ + n * delta_factor_;
    D deformation;
    for (double& value : deformation.data) {
      value = 1.0;
    }
    if (deform_d_ < 3) {
      for (int k = 3 * deform_d_; k < 3 * deform_d_ + 3; ++k) {
        deformation.data[k] = factor;
      }
    } else if (deform_d_ > 2 && deform_d_ < 6) {
      for (int k = 3 * (deform_d_ - 3); k < 3 * (deform_d_ - 2) + 3; ++k) {
        int ki = k;
        if (ki > 8) {
          ki -= 9;
        }
        deformation.data[ki] = factor;
      }
    } else {
      for (int k = 0; k < 9; ++k) {
        deformation.data[k] = factor;
      }
    }
    Box new_box;
    deform_box(N, deformation, box, new_box, atom.position_per_atom, old_box_inv_);
    const auto result =
      minimizer.relax_fixed(force, new_box, atom, new_position_per_atom_, group, false);
    if (!(result.force_max < force_tolerance)) {
      fprintf(
        stderr,
        "Cohesive point %d (factor %.10g), f_max = %.9g eV/A.\n",
        n,
        factor,
        result.force_max);
      PRINT_INPUT_ERROR("compute_cohesive requires a converged fixed-cell FIRE relaxation.");
    }
    energies[n] = result.energy;
  }
  FILE* fid = my_fopen("cohesive.out", "w");
  for (int n = 0; n < num_points_; ++n) {
    fprintf(fid, "%15.7e%15.7e\n", start_factor_ + n * delta_factor_, energies[n]);
  }
  fclose(fid);
  printf("Cohesive energies have been computed.\n");
}
