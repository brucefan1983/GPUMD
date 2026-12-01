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
Templated data structures and math wrappers for LAMMPS-compatible ReaxFF,
supporting runtime selection of single (float) or double precision via
"precision single|double" in reaxff.txt.
------------------------------------------------------------------------------*/

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__)
#define REAXFF_HD __host__ __device__ __attribute__((always_inline)) inline
#elif defined(__CUDACC__)
#define REAXFF_HD __host__ __device__ __forceinline__
#else
#define REAXFF_HD inline
#endif

namespace reaxff
{

// Overloaded native FP32 / FP64 math wrappers (zero implicit double promotion in FP32)
REAXFF_HD float r_sqrt(float x) { return sqrtf(x); }
REAXFF_HD double r_sqrt(double x) { return sqrt(x); }
REAXFF_HD float r_cbrt(float x) { return cbrtf(x); }
REAXFF_HD double r_cbrt(double x) { return cbrt(x); }
REAXFF_HD float r_exp(float x) { return expf(x); }
REAXFF_HD double r_exp(double x) { return exp(x); }
REAXFF_HD float r_log(float x) { return logf(x); }
REAXFF_HD double r_log(double x) { return log(x); }
REAXFF_HD float r_pow(float x, float y) { return powf(x, y); }
REAXFF_HD double r_pow(double x, double y) { return pow(x, y); }
REAXFF_HD float r_acos(float x) { return acosf(x); }
REAXFF_HD double r_acos(double x) { return acos(x); }
REAXFF_HD float r_sin(float x) { return sinf(x); }
REAXFF_HD double r_sin(double x) { return sin(x); }
REAXFF_HD float r_fabs(float x) { return fabsf(x); }
REAXFF_HD double r_fabs(double x) { return fabs(x); }
REAXFF_HD float r_floor(float x) { return floorf(x); }
REAXFF_HD double r_floor(double x) { return floor(x); }
REAXFF_HD float r_trunc(float x) { return truncf(x); }
REAXFF_HD double r_trunc(double x) { return trunc(x); }

// Exact unit conversion constants (LAMMPS real kcal/mol <-> GPUMD eV)
constexpr double EV_TO_KCAL_D = 23.060549;
constexpr double KCAL_TO_EV_D = 1.0 / EV_TO_KCAL_D;
constexpr double C_ELE_EV_D = 332.06371 / EV_TO_KCAL_D;
constexpr double C_QEQ_EV_D = 14.4;
constexpr double QEQ_OVER_ELE_D = C_QEQ_EV_D / C_ELE_EV_D;
constexpr double REAX_PI_D = 3.14159265358979323846;
constexpr double DEG_TO_RAD_D = REAX_PI_D / 180.0;

template <typename real>
REAXFF_HD constexpr real kcal_to_ev()
{
  return static_cast<real>(KCAL_TO_EV_D);
}
template <typename real>
REAXFF_HD constexpr real c_ele_ev()
{
  return static_cast<real>(C_ELE_EV_D);
}
template <typename real>
REAXFF_HD constexpr real c_qeq_ev()
{
  return static_cast<real>(C_QEQ_EV_D);
}
template <typename real>
REAXFF_HD constexpr real qeq_over_ele()
{
  return static_cast<real>(QEQ_OVER_ELE_D);
}
template <typename real>
REAXFF_HD constexpr real reax_pi()
{
  return static_cast<real>(REAX_PI_D);
}
template <typename real>
REAXFF_HD constexpr real deg_to_rad()
{
  return static_cast<real>(DEG_TO_RAD_D);
}

constexpr int MAX_3BODY_PARAM = 5;
constexpr int MAX_GLOBAL_PARAMS = 45;
constexpr int MAX_GPUMD_TYPES = 32;
constexpr int QEQ_HIST_LEN = 5;

// 1D cubic Hermite lookup table entry for long-range nonbonded (vdW + Coulomb/QEq)
template <typename real>
struct LRTableEntryT {
  real e_vdw;   // E_vdW(r) in eV
  real m_vdw;   // (dE_vdW/dr) * dr in eV
  real e_coul;  // E_coul_unit(r) = Tap(r) * C_ELE_EV / (r^3 + gamma)^(1/3) in eV
  real m_coul;  // (dE_coul_unit/dr) * dr in eV
};

template <typename real>
struct ControlParamsT {
  real nonb_low = real(0.0);
  real nonb_cut = real(10.0);
  real bond_cut = real(5.0);
  real hbond_cut = real(7.5);
  real bo_cut = real(0.001);
  real thb_cut = real(0.001);
  real thb_cutsq = real(0.00001);
  int vdw_type = 1;
  int lgflag = 0;
  int qeq_flag = 1;
  int qeq_freq = 1;
  int qeq_maxiter = 200;
  int qeq_check_freq = 4;
  real qeq_tol = real(1.0e-6);
  int max_nbrs = 600;
  int max_bonds = 32;
  int max_hbonds = 128;
  int tab_size = 4096;
  real tab_rmin = real(0.2);
  real tab_dr = real(0.0);
  real tab_inv_dr = real(0.0);
  real tap[8] = {real(0.0)};
};

template <typename real>
struct SingleBodyParamsT {
  char name[4];
  real r_s;
  real valency;
  real mass;
  real r_vdw;
  real epsilon;
  real gamma;
  real r_pi;
  real valency_e;
  real nlp_opt;

  real alpha;
  real gamma_w;
  real valency_boc;
  real p_ovun5;
  real chi;
  real eta; // 2.0 * eta_file (eV)
  int p_hbond;

  real r_pi_pi;
  real p_lp2;
  real b_o_131;
  real b_o_132;
  real b_o_133;
  real bcut_acks2;

  real p_ovun2;
  real p_val3;
  real valency_val;
  real p_val5;
  real rcore2;
  real ecore2;
  real acore2;

  real lgcij;
  real lgre;
};

template <typename real>
struct TwoBodyParamsT {
  real De_s;
  real De_p;
  real De_pp;
  real p_be1;
  real p_bo5;
  real v13cor;
  real p_bo6;
  real p_ovun1;

  real p_be2;
  real p_bo3;
  real p_bo4;
  real p_bo1;
  real p_bo2;
  real ovc;

  real r_s;
  real r_p;
  real r_pp;
  real p_boc3;
  real p_boc4;
  real p_boc5;
  real D;
  real alpha;
  real r_vdW;
  real gamma_w;
  real gamma;
  real rcore;
  real ecore;
  real acore;
  real lgcij;
  real lgre;
};

template <typename real>
struct ThreeBodyParamT {
  real theta_00;
  real p_val1;
  real p_val2;
  real p_coa1;
  real p_val7;
  real p_pen1;
  real p_val4;
};

template <typename real>
struct ThreeBodyHeaderT {
  int cnt;
  ThreeBodyParamT<real> prm[MAX_3BODY_PARAM];
};

template <typename real>
struct FourBodyParamT {
  real V1;
  real V2;
  real V3;
  real p_tor1;
  real p_cot1;
};

template <typename real>
struct FourBodyHeaderT {
  int cnt;
  FourBodyParamT<real> prm[1];
};

template <typename real>
struct HBondParamsT {
  real r0_hb;
  real p_hb1;
  real p_hb2;
  real p_hb3;
};

template <typename real>
struct DeviceParamsT {
  int num_ff_types;
  int num_gpumd_types;
  int type_map[MAX_GPUMD_TYPES];
  real gp[MAX_GLOBAL_PARAMS];
  ControlParamsT<real> ctrl;

  const SingleBodyParamsT<real>* sbp;
  const TwoBodyParamsT<real>* tbp;
  const ThreeBodyHeaderT<real>* thbp;
  const FourBodyHeaderT<real>* fbp;
  const HBondParamsT<real>* hbp;
  const LRTableEntryT<real>* lr_table;

  REAXFF_HD int map_type(int gpumd_type) const { return type_map[gpumd_type]; }
  REAXFF_HD int idx2(int i, int j) const { return i * num_ff_types + j; }
  REAXFF_HD int idx3(int i, int j, int k) const
  {
    return (i * num_ff_types + j) * num_ff_types + k;
  }
  REAXFF_HD int idx4(int i, int j, int k, int l) const
  {
    return ((i * num_ff_types + j) * num_ff_types + k) * num_ff_types + l;
  }
};

template <typename real>
struct BondDataT {
  int nbr;
  int sym_index;
  real d;
  real dx, dy, dz;

  real BO;
  real BO_s;
  real BO_pi;
  real BO_pi2;

  real dBOp_s_dr;
  real dBOp_pi_dr;
  real dBOp_pi2_dr;

  real C1dbo, C2dbo, C3dbo;
  real C1dbopi, C2dbopi, C3dbopi, C4dbopi;
  real C1dbopi2, C2dbopi2, C3dbopi2, C4dbopi2;

  real Cdbo;
  real Cdbopi;
  real Cdbopi2;
  real Cdbo_r[3];
  real Cdbopi_r[3];
  real Cdbopi2_r[3];
};

template <typename real>
struct AtomBondStateT {
  real total_bo_p;
  real Delta_p;
  real Delta_boc;
  real total_bo;
  real Delta;
  real Delta_e;
  real Delta_val;
  real Delta_boc_corr;
  real vlpex;
  real nlp;
  real Delta_lp;
  real dDelta_lp;
  real CdDelta;
  real CdDelta_p;
  real CdDelta_r[3];
  real CdDelta_p_r[3];
};

} // namespace reaxff
