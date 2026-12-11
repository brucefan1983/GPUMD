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

/*
Spin ensemble implementation.
*/

#pragma once
#include "force/nep_spin/nep_spin.cuh"
#include "integrate/ensemble.cuh"
#include "model/box.cuh"
#include <memory>
#include <string>

class Spin_Integrator;

class Spin_Ensemble final : public Ensemble
{
public:
  static bool supports(const std::string& name);
  Spin_Ensemble(
    const std::vector<std::string>&, const Atom&, const Box&, const std::vector<Group>&, Force&);
  ~Spin_Ensemble() override;
  double get_temperature1() const { return temperature1_; }
  double get_temperature2() const { return temperature2_; }
  void initialize_run(double, Atom&, Box&, const std::vector<Group>&) override;
  void initialize_before_first_step(
    double, int, const std::vector<Group>&, Box&, Atom&, GPU_Vector<double>&) override;
  void finalize_run(const Atom&, const Box&) override;
  void
  compute1(double, int, int, const std::vector<Group>&, Box&, Atom&, GPU_Vector<double>&) override;
  void compute2(
    double, int, int, const std::vector<Group>&, Box&, Atom&, GPU_Vector<double>&, Force&) override;

private:
  class Lattice_MTTK;
  Force& force_;
  Spin_Potential* potential_ = nullptr;
  GPU_Vector<double> pressure_virial_;
  std::unique_ptr<Ensemble> lattice_;
  std::unique_ptr<Spin_Integrator> spin_integrator_;
  double temperature1_ = 0.0, temperature2_ = 0.0;
  bool uses_lattice_midpoint() const;
  void verlet_lattice(bool first, double dt, const std::vector<Group>& group, Atom& atom);
  void langevin_half(bool first, int step, const std::vector<Group>& group, Atom& atom);
  void set_step_temperature(int, int);
  double temperature_coupling_ = 100.0;
  std::vector<double> spin_mass_factor_by_type_;
  int spin_seed_ = 12345;
  double spin_sib_alpha_ = 0.0, spin_dynamics_gamma_ = 0.0, spin_dynamics_temperature_ = 0.0;
  int spin_dynamics_seed_ = 12345;
  double spin_glsd_damping_ = 0.0;  // dimensionless hbar * gamma_s_prime
  double spin_glsd_mobility_ = 0.0; // converted muB^2 / (eV ps), internal only
  double spin_glsd_midpoint_tol_ = 1.0e-7;
  int spin_glsd_midpoint_max_iter_ = 4;
  bool use_spin_tspin_ = false, use_spin_sib_ = false, use_spin_glsd_ = false,
       spin_lattice_enabled_ = true;
  Spin_Force_Snapshot modifiers_;
  const GPU_Vector<double>& prepare_pressure_virial(const Atom& atom);
  Box start_box_;
  GPU_Vector<double> start_position_, endpoint_position_;
  GPU_Vector<int> endpoint_images_;
  void
  refresh_endpoint(double, Force&, Box&, Atom&, const std::vector<Group>&, GPU_Vector<double>&);
};
