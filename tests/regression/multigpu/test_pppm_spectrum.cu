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

// Zheyong Fan: PPPM spectrum and single-device plan checks.

#include "force/partition/distributed_fft.cuh"
#include "force/pppm_spectrum.cuh"
#include "utilities/common.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#ifdef NDEBUG
#error "Run the PPPM spectrum test with assertions enabled."
#endif

#ifdef GPUMD_PPPM_REFERENCE
#define PPPM OriginalPPPM
#include "baseline/pppm.cuh"
#undef PPPM
#else
using OriginalPPPM = PPPM;
#endif

namespace
{
using Complex = std::complex<double>;
constexpr float alpha = 0.875f;

Box cell(double x, double y, double z, double tilt)
{
  Box box{};
  box.cpu_h[0] = x;
  box.cpu_h[4] = y;
  box.cpu_h[8] = z;
  box.cpu_h[1] = tilt;
  box.cpu_h[2] = -0.5 * tilt;
  box.cpu_h[5] = 0.75 * tilt;
  box.get_inverse();
  return box;
}

struct Error {
  double field = 0.0;
  double totals = 0.0;
  double reduction = 0.0;
};

struct Reference {
  double sums[7] = {};
  double scale[7] = {};
  double contracted[7] = {};

  void check(
    const Box& box,
    const int* K,
    const int* index,
    gpufftComplex input,
    const gpufftComplex* result,
    int stride,
    int fields,
    Error& error)
  {
    double k[3] = {};
    double shape = 1.0;
    for (int d = 0; d < 3; ++d) {
      const int m = index[d] < K[d] / 2 ? index[d] : index[d] - K[d];
      for (int j = 0; j < 3; ++j)
        k[j] += 2.0 * PI * m * box.cpu_h[9 + 3 * d + j];
      const double u = PI * m / K[d];
      const double t = std::sin(u) * std::sin(u);
      // Use the stored FP32 coefficients but evaluate the polynomial independently in FP64.
      const double den = 1 - 1.6666667f * t + 0.77777778f * t * t - 0.089947090f * t * t * t +
                         7.0546737e-4f * t * t * t * t;
      shape *= std::pow(m ? std::sin(u) / u : 1.0, 10) / (den * den);
    }
    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    if (k2 == 0) {
      for (int f = 0; f < fields; ++f)
        assert(result[f * stride].x == 0 && result[f * stride].y == 0);
      return;
    }
    const double G =
      2.0 * PI * shape * std::exp(-k2 / (4.0 * alpha * alpha)) / (box.get_volume() * k2);
    const Complex s(input.x, input.y);
    const Complex phi = G * s;
    Complex expected[10] = {phi};
    double term[7] = {G * std::norm(s)};
    // Reconstruct the same seven sums from the returned potential to isolate reduction error.
    const double energy = s.real() * result->x + s.imag() * result->y;
    contracted[0] += energy;
    for (int j = 0; j < 3; ++j)
      expected[j + 1] = Complex(0, -k[j]) * phi;
    for (int d = 0; d < 6; ++d) {
      const double B = (d < 3 ? 1.0 : 0.0) -
                       (2.0 / k2 + 0.5 / (alpha * alpha)) * k[d % 3] * k[(d < 3 ? d : d + 1) % 3];
      expected[4 + d] = B * phi;
      term[1 + d] = B * term[0];
      contracted[1 + d] += B * energy;
    }
    for (int d = 0; d < 7; ++d) {
      sums[d] += term[d];
      scale[d] += std::abs(term[d]);
    }
    for (int d = 0; d < fields; ++d) {
      const auto v = result[d * stride];
      const Complex actual(v.x, v.y);
      const double diff = std::abs(actual - expected[d]) / std::max(1.e-3, std::abs(expected[d]));
      assert(std::isfinite(diff));
      error.field = std::max(error.field, diff);
    }
  }
};

__global__ void poison(int n, gpufftComplex* data)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    data[i] = {137.0f, -211.0f};
}

void check_spectrum(
  PPPMSpectrum& solver, int axis, int count, int fields, const int* K, Box box, double spacing)
{
  PPPM pppm;
  pppm.initialize(alpha, fields == 10, spacing);
  DistributedFFT charge, inverse;
  const FFTLayout layout(K, axis, count, 1);
  const FFTLayout output(K, axis, count, fields);
  const int a = (axis + 1) % 3, b = (axis + 2) % 3;
  Error error;
  for (int step = 0; step < 2; ++step) {
    if (step) {
      box.cpu_h[1] += 0.35;
      box.cpu_h[0] -= 0.1;
      box.get_inverse();
    }
    const auto& para = pppm.update_parameters(193, box);
    assert(std::equal(K, K + 3, para.K));
    const bool created = charge.prepare(layout, true);
    const bool created_inverse = inverse.prepare(output, true);
    assert(created == (step == 0) && created_inverse == created);
    std::vector<std::vector<gpufftComplex>> input(count);
    for (int p = 0; p < count; ++p) {
      const int n = layout.output(p).elements;
      input[p].resize(n);
      for (int i = 0; i < n; ++i) {
        input[p][i] = {(i % 43 - 21 + 3 * p) / 16.0f, (i % 59 - 29 - step) / 32.0f};
      }
      CHECK(gpuMemcpyAsync(
        charge.spectrum(p),
        input[p].data(),
        n * sizeof(gpufftComplex),
        gpuMemcpyHostToDevice,
        charge.stream(p)));
      poison<<<(n * fields + 127) / 128, 128, 0, inverse.stream(p)>>>(
        n * fields, inverse.spectrum(p));
      GPU_CHECK_KERNEL
    }
    solver.compute(para, output, true, charge, inverse);
    for (int p = 0; p < count; ++p) {
      const int n = layout.output(p).elements;
      poison<<<(n + 127) / 128, 128, 0, charge.stream(p)>>>(n, charge.spectrum(p));
      GPU_CHECK_KERNEL
    }
    Reference ref;
    int visited = 0;
    for (int p = 0; p < count; ++p) {
      const int first = K[b] * p / count, end = K[b] * (p + 1) / count;
      const int n = (end - first) * K[a] * K[axis];
      std::vector<gpufftComplex> host(fields * n);
      CHECK(gpuMemcpyAsync(
        host.data(),
        inverse.spectrum(p),
        host.size() * sizeof(gpufftComplex),
        gpuMemcpyDeviceToHost,
        inverse.stream(p)));
      CHECK(gpuStreamSynchronize(inverse.stream(p)));
      int xyz[3] = {};
      int i = 0;
      for (xyz[b] = first; xyz[b] < end; ++xyz[b])
        for (xyz[a] = 0; xyz[a] < K[a]; ++xyz[a])
          for (xyz[axis] = 0; xyz[axis] < K[axis]; ++xyz[axis], ++i)
            ref.check(box, K, xyz, input[p][i], host.data() + i, n, fields, error);
      visited += i;
    }
    assert(visited == para.K0K1K2);
    if (fields == 4) {
      for (int p = 0; p < count; ++p) {
        double totals[7];
        CHECK(gpuMemcpy(totals, solver.totals(p), sizeof(totals), gpuMemcpyDeviceToHost));
        for (int d = 0; d < 7; ++d) {
          const double value = totals[d];
          assert(std::isfinite(value));
          const double scale = std::max(1.0, ref.scale[d]);
          error.totals = std::max(error.totals, std::abs(value - ref.sums[d]) / scale);
          error.reduction = std::max(error.reduction, std::abs(value - ref.contracted[d]) / scale);
        }
      }
    }
  }
  std::printf(
    "PPPM spectrum logical P=%d axis=%c fields=%d field=%.3g",
    count,
    "xyz"[axis],
    fields,
    error.field);
  if (fields == 4)
    std::printf(" totals=%.3g reduction=%.3g", error.totals, error.reduction);
  std::fflush(stdout);
  assert(error.field < 2.e-5 && error.totals < 2.e-6 && error.reduction < 5.e-7);
  std::puts(" PASS");
}

template <typename Solver>
std::vector<double> single(Solver& solver, const Box& box)
{
  const int n = 4;
  GPU_Vector<float> q(n), D(n);
  GPU_Vector<double> r(3 * n), force(3 * n, 0.0), virial(9 * n, 0.0), energy(n, 0.0);
  const float charge[n] = {1.0f, -0.75f, 0.25f, -0.5f};
  const double pos[3 * n] = {4.3, 18.1, 33.2, 49.5, 1.3, 4.7, 7.2, 9.3, 5.0, 4.7, 8.2, 18.3};
  q.copy_from_host(charge);
  r.copy_from_host(pos);
  solver.find_force(n, box, q, r, D, force, virial, energy);
  float deriv[n];
  D.copy_to_host(deriv);
  std::vector<double> values(14 * n);
  std::copy(deriv, deriv + n, values.begin());
  energy.copy_to_host(values.data() + n);
  force.copy_to_host(values.data() + 2 * n);
  virial.copy_to_host(values.data() + 5 * n);
  return values;
}

void check_single(bool per_atom)
{
  OriginalPPPM reference;
  PPPM candidate;
  reference.initialize(alpha, per_atom, 1.0);
  candidate.initialize(alpha, per_atom, 1.0);
  const Box boxes[] = {cell(83, 19.5, 23.5, 0), cell(87, 19.5, 23.5, 1.2), cell(58, 13, 23.5, 0)};
  double worst = 0.0;
  for (int i = 0; i < 3; ++i) {
    const auto& p = candidate.update_parameters(4, boxes[i]);
    assert(p.K[0] == (i ? 90 : 84) && p.K[1] == 20 && p.K[2] == 24);
    assert(p.potential_factor == K_C_SP / 4);
    const auto expected = single(reference, boxes[i]);
    const auto actual = single(candidate, boxes[i]);
    for (size_t j = 0; j < expected.size(); ++j) {
      const double err = std::abs(actual[j] - expected[j]);
      assert(std::isfinite(err));
      worst = std::max(worst, err);
    }
  }
  std::printf("PPPM single fields=%d Kx=84,90,90 max_abs=%.3g", per_atom ? 10 : 4, worst);
  std::fflush(stdout);
  assert(worst < 1.e-5);
  std::puts(" PASS");
}
} // namespace

int main()
{
  CHECK(gpuSetDevice(0));
  PPPMSpectrum solver;
  const int x[3] = {96, 60, 48}, y[3] = {20, 32, 28}, z[3] = {18, 30, 42};
  check_spectrum(solver, 0, 2, 4, x, cell(95.3, 59.7, 47.4, 0), 1.0);
  check_spectrum(solver, 1, 3, 10, y, cell(35.6, 58.4, 49.5, 2.1), 1.9);
  check_spectrum(solver, 2, 4, 4, z, cell(34, 56.2, 78.5, 1.5), 1.9);
  check_spectrum(solver, 2, 4, 10, z, cell(34, 56.2, 78.5, 1.5), 1.9);
  check_single(false);
  check_single(true);
  std::puts("PPPM spectra, seven totals and single-device plan reuse: PASS");
}
