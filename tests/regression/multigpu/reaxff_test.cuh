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

#include "force/partition/partition.cuh"
#include "force/reaxff/reaxff_engine.cuh"
#include "utilities/common.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>

using namespace reaxff;
using Clock = std::chrono::steady_clock;

static void check(bool valid, const char* msg)
{
  if (!valid) {
    fprintf(stderr, "FAIL %s\n", msg);
    exit(1);
  }
}

struct Sample {
  Box box{};
  std::vector<int> type;
  std::vector<double> x, v, m;
  void set_box(double a, double b, double c)
  {
    box.cpu_h[0] = a;
    box.cpu_h[4] = b;
    box.cpu_h[8] = c;
    box.get_inverse();
  }
};

static ForceFieldHost read_field(const std::string& name)
{
  FILE* in = fopen((name + ".txt").c_str(), "r");
  check(in != nullptr, "open wrapper");
  char tag[32];
  int n;
  check(fscanf(in, "%31s%d", tag, &n) == 2 && std::string(tag) == "reaxff" && n == 2, "wrapper");
  ForceFieldHost ff;
  std::string err;
  if (!parse_wrapper_and_ffield(in, n, "", ff, err))
    check(false, err.c_str());
  fclose(in);
  return ff;
}

template <class T>
static void read_array(std::ifstream& in, std::vector<T>& a, int n)
{
  a.resize(n);
  in.read(reinterpret_cast<char*>(a.data()), sizeof(T) * n);
  check(bool(in), "read binary case");
}

static Sample read_case(const std::string& name)
{
  Sample a;
  std::ifstream in(name + ".bin", std::ios::binary);
  int n = 0;
  in.read(reinterpret_cast<char*>(&n), sizeof(n));
  check(n == 41472, "R0 sample count");
  std::vector<double> side;
  read_array(in, a.type, n);
  read_array(in, side, 3);
  a.set_box(side[0], side[1], side[2]);
  read_array(in, a.x, 3 * n);
  read_array(in, a.v, 3 * n);
  read_array(in, a.m, n);
  return a;
}

static Sample cluster()
{
  Sample a;
  a.set_box(138.5, 31., 32.);
  const int n = 216;
  a.x.resize(3 * n);
  for (int i = 0; i < n; ++i) {
    const int j = i / 3, k = i % 3;
    a.type.push_back(k ? 1 : 0);
    a.x[i] = 3.65 * (j % 12) + .15 + .01 * (j % 7) + (k == 1 ? .96 : k == 2 ? -.23 : 0.);
    a.x[i + n] = 4. + 4.0 * ((j / 12) % 3) + (k == 2 ? .93 : 0.);
    a.x[i + 2 * n] = 5. + 5. * (j / 36) + .02 * (j % 11);
  }
  return a;
}

// Water dimers across a slab boundary. Scan O-H distances near total_bo(O) = 2.
static Sample water_dimers(int parts, int k)
{
  Sample a;
  a.set_box(264.5, 48., 48.);
  const double oh[] = {
    .921, .924, .925, .933, .934, .935, .939, .949, .954, .955, .959, .963, .964, .965, .967, .968};
  const double distance[] = {
    1.58768613,
    1.58696158,
    1.58671923,
    1.58475978,
    1.58451290,
    1.58426483,
    1.58326871,
    1.58074303,
    1.57946129,
    1.57920380,
    1.57816703,
    1.57712288,
    1.57686086,
    1.57659788,
    1.57607098,
    1.57580681};
  std::vector<double> y, z;
  const double x0 = 264. / parts + .75;
  for (int i = 0; i < 16; ++i) {
    double d = distance[i] + (k - 16) * 1.e-7;
    const double y0 = 6. + 12. * (i % 4);
    const double z0 = 6. + 12. * (i / 4);
    a.type.insert(a.type.end(), {0, 1, 1, 0, 1, 1});
    a.x.insert(a.x.end(), {x0 - d - .96, x0 - d, x0 - d - 1.21, x0, x0, x0});
    y.insert(y.end(), {y0, y0, y0 + .92, y0, y0 + oh[i], y0 - .24});
    z.insert(z.end(), {z0, z0, z0, z0, z0, z0 + .93});
  }
  a.x.insert(a.x.end(), y.begin(), y.end());
  a.x.insert(a.x.end(), z.begin(), z.end());
  return a;
}

struct Inputs {
  GPU_Vector<int> type;
  GPU_Vector<double> x, e, f, w;
  explicit Inputs(const Sample& a)
    : type(a.type.size()),
      x(3 * type.size()),
      e(type.size()),
      f(3 * type.size()),
      w(9 * type.size())
  {
    type.copy_from_host(a.type.data());
  }
  AtomArrays arrays() { return {type, x, e, f, w}; }
};

static std::vector<double> trajectory(const ForceFieldHost& ff, Sample a, int frames)
{
  const int n = a.type.size();
  Inputs g(a);
  ReaxFFEngine<float> engine(ff, n, ff.ctrl.nonb_cut, {});
  std::vector<double> x(size_t(3 * n) * frames), f(3 * n);
  const double dt = .2 / TIME_UNIT_CONVERSION;
  for (int k = 0; k < frames; k++) {
    std::copy(a.x.begin(), a.x.end(), x.begin() + size_t(k) * 3 * n);
    g.x.copy_from_host(a.x.data());
    g.e.fill(0);
    g.f.fill(0);
    g.w.fill(0);
    engine.compute(n, a.box, g.type, g.x, g.e, g.f, g.w);
    g.f.copy_to_host(f.data());
    for (int j = 0; j < 3 * n; j++) {
      check(std::isfinite(f[j]), "NVE force");
      a.v[j] += (k ? 1. : .5) * dt * f[j] / a.m[j % n];
      a.x[j] += dt * a.v[j];
      const double L = a.box.cpu_h[4 * (j / n)];
      a.x[j] -= L * floor(a.x[j] / L);
    }
  }
  return x;
}
