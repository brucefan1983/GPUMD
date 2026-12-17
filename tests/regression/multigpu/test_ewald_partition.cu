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

// Zheyong Fan: Ewald wave-vector partition tests.
#include "force/ewald.cuh"
#include "force/ewald_partition.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

namespace
{
struct Sample {
  int n;
  std::vector<double> r;
  std::vector<float> q;
  explicit Sample(int size) : n(size), r(3 * n), q(n)
  {
    for (int i = 0; i < n; ++i) {
      for (int d = 0; d < 3; ++d)
        r[i + d * n] = 0.1 + std::fmod((i + 1) * (1.23 + d * 1.14) + 0.011 * i * i, 9.7);
      q[i] = (i % 2 ? -1 : 1) * (.125f + .03125f * ((i / 2) % 6));
    }
  }
};
struct Result {
  std::vector<double> e, f, w;
  std::vector<float> d;
  explicit Result(int n) : e(n), f(3 * n), w(9 * n), d(n) {}
  double energy() const { return std::accumulate(e.begin(), e.end(), 0.0); }
};

template <typename Solver>
Result evaluate(Solver& solver, const Sample& a, const double* box)
{
  const int n = a.n;
  GPU_Vector<double> r(3 * n), e(n, 0.25), f(3 * n, -.125), w(9 * n, .0625);
  GPU_Vector<float> q(n), d(n, -91.0f);
  r.copy_from_host(a.r.data());
  q.copy_from_host(a.q.data());
  solver.find_force(n, box, q, r, d, f, w, e);
  int device;
  CHECK(gpuGetDevice(&device));
  if (device != 0)
    PRINT_INPUT_ERROR("Ewald did not restore GPU 0.");
  Result values(n);
  e.copy_to_host(values.e.data());
  f.copy_to_host(values.f.data());
  w.copy_to_host(values.w.data());
  d.copy_to_host(values.d.data());
  return values;
}

template <typename T>
double error(const std::vector<T>& x, const std::vector<T>& y)
{
  double worst = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    double diff = std::abs(double(x[i]) - double(y[i]));
    if (!std::isfinite(diff) || diff > 3e-5 + 2e-5 * std::abs(y[i])) {
      fprintf(stderr, "Ewald mismatch at %zu: %.12g vs %.12g\n", i, double(x[i]), double(y[i]));
      exit(1);
    }
    worst = std::max(worst, diff);
  }
  return worst;
}

void run(int p, bool emulate)
{
  constexpr float alpha = .4f;
  Ewald single;
  single.initialize(alpha);
  EwaldPartition solver(alpha, p, emulate);
  double h[9] = {11.7, 0, 0, 0, 12.1, 0, 0, 0, 13.2};
  Sample a(34);
  double de = 0, df = 0, dw = 0, dd = 0;
  auto compare = [&]() {
    Result ref = evaluate(single, a, h), result = evaluate(solver, a, h);
    de = std::max(de, error(result.e, ref.e));
    df = std::max(df, error(result.f, ref.f));
    dw = std::max(dw, error(result.w, ref.w));
    dd = std::max(dd, error(result.d, ref.d));
    return result;
  };
  auto first = compare();
  if (p == 2) {
    constexpr float step = 1.f / 64;
    a.q[0] += step;
    a.q[1] -= step;
    const double plus = evaluate(solver, a, h).energy();
    a.q[0] -= 2 * step;
    a.q[1] += 2 * step;
    const double minus = evaluate(solver, a, h).energy();
    a.q[0] += step;
    a.q[1] -= step;
    const double diff = std::abs((plus - minus) / (2 * step) - (first.d[0] - first.d[1]));
    if (!std::isfinite(diff) || diff > 5.e-4)
      PRINT_INPUT_ERROR("Incorrect Ewald charge derivative.");
    printf("Ewald neutral finite difference error=%.3g PASS\n", diff);
  }
  a.r[0] += .375;
  std::swap(a.q[2], a.q[5]);
  compare();
  h[1] = 1.7;
  compare();
  a = Sample(70);
  compare();
  h[0] = 21.3;
  compare();
  if (p == 4) {
    h[1] = 0;
    h[0] = 3;
    h[4] = h[8] = 2;
    compare();
    h[0] = 2;
    const auto empty = compare();
    if (empty.energy() != .25 * a.n || empty.d.front() != 0)
      PRINT_INPUT_ERROR("Nonzero Ewald contribution for an empty wave-vector table.");
  }
  printf(
    "Ewald %s P=%d E=%.3g F=%.3g W=%.3g D=%.3g PASS\n",
    emulate ? "logical" : "physical",
    p,
    de,
    df,
    dw,
    dd);
}
void dispersion(bool charged)
{
  using Channels = EwaldPartition::Channels;
  constexpr float alpha = .4f;
  EwaldPartition solver(alpha, 4, true, charged ? Channels::Both : Channels::Dispersion);
  constexpr int n = 6;
  Sample a(n);
  GPU_Vector<double> r(3 * n), e(n), f(3 * n), w(9 * n);
  GPU_Vector<float> q, d, c(n), dc(n);
  if (charged) {
    q.resize(n);
    d.resize(n);
    q.copy_from_host(a.q.data());
  }
  r.copy_from_host(a.r.data());
  std::vector<float> amplitude = {.5f, .75f, 1.f, 1.25f, .125f, .25f};
  double h[9] = {2, 0, 0, 0, 2, 0, 0, 0, 2};
  std::vector<double> energy(n), force(3 * n), virial(9 * n);
  std::vector<float> derivative(n);
  auto solve = [&]() {
    c.copy_from_host(amplitude.data());
    dc.fill(-100.0f);
    if (charged)
      d.fill(-100.0f);
    e.fill(0.);
    f.fill(0.);
    w.fill(0.);
    solver.find_force(n, h, q, r, d, f, w, e, &c, &dc);
    e.copy_to_host(energy.data());
    return std::accumulate(energy.begin(), energy.end(), 0.);
  };
  solve();
  f.copy_to_host(force.data());
  w.copy_to_host(virial.data());
  dc.copy_to_host(derivative.data());
  const double g0 = -std::pow(std::acos(-1.), 1.5) * std::pow(double(alpha), 3) / 48.;
  const double sum = std::accumulate(amplitude.begin(), amplitude.end(), 0.);
  const double self = std::pow(double(alpha), 6) / 12;
  auto check = [](double x, double y) {
    if (!std::isfinite(x) || std::abs(x - y) > 1e-7)
      PRINT_INPUT_ERROR("Ewald dispersion zero mode or self term mismatch.");
  };
  for (int i = 0; i < n; ++i) {
    const double ci = amplitude[i];
    check(energy[i], g0 * sum * ci + self * ci * ci);
    check(derivative[i], 2 * g0 * sum + 2 * self * ci);
    for (int j = 0; j < 3; ++j)
      check(force[j * n + i], 0.);
    for (int j = 0; j < 9; ++j)
      check(virial[j * n + i], j < 3 ? g0 * sum * ci : 0.);
  }
  if (charged) {
    d.copy_to_host(derivative.data());
    for (float value : derivative)
      check(value, 0.);
  }
  h[0] = 10.4;
  h[4] = 11.2;
  h[8] = 13.1;
  h[1] = .7;
  solve();
  dc.copy_to_host(derivative.data());
  constexpr float step = 1.f / 32;
  amplitude[0] += step;
  const double plus = solve();
  amplitude[0] -= 2 * step;
  const double minus = solve();
  const double diff = std::abs((plus - minus) / (2 * step) - derivative.front());
  if (!std::isfinite(diff) || diff > 1.e-5)
    PRINT_INPUT_ERROR("Ewald dispersion derivative mismatch.");
  printf(
    "Ewald %s P=4 zero mode, self, virial and dU/dc error=%.3g PASS\n",
    charged ? "charge+vdW" : "vdW",
    diff);
}

} // namespace

int main()
{
  for (int p : {2, 3, 4})
    run(p, true);
  dispersion(false);
  dispersion(true);
  puts("Ewald charge, nine virials, box changes and empty slices: PASS");
}
