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

#include "force/reaxff/reaxff_qeq_partition.cuh"
#include "reaxff_test.cuh"

struct SparseExchange {
  PartitionExchange<float> comm;
  GPU_Vector<float> data{8};
  int outer = 0;

  void operator()(Partition::Step& step)
  {
    float values[] = {10, -1, 11, -1, 20, -2, 21, -2};
    data.copy_from_host(values);
    float* x[] = {data.data(), data.data() + 2};
    float* y[] = {data.data() + 4, data.data() + 6};
    comm.prepare(step);
    comm.exchange(x, y);
    for (int p = 0; p < 2; ++p)
      CHECK(gpuStreamSynchronize(step.stream(p)));
    data.copy_to_host(values);
    for (int p = 0; p < 2; ++p) {
      const auto& l = step.layout(p);
      check(l.num_owned() == 1 && l.num_local() == 2, "sparse layout");
      const bool receive = step.depth() == 1 || p != outer;
      check(comm.field_count(p) == (receive ? 2 : 1), "sparse field count");
      check(values[2 * p + 1] == (receive ? 11 - p : -1), "sparse QEq x");
      check(values[2 * p + 5] == (receive ? 21 - p : -2), "sparse QEq y");
    }
  }
};

static void check_sparse_exchange()
{
  Sample a;
  a.set_box(24.5, 8, 8);
  a.type = {0, 1};
  Inputs g(a);
  Partition partition;
  partition.initialize(2, true, 2);
  int direction = 0;
  SparseExchange test;
  for (int depth : {1, 2, 3})
    for (int outer : {0, 1}) {
      double xyz[6] = {0.25, 12.25};
      xyz[1 - outer] += 2 * depth - 1;
      g.x.copy_from_host(xyz);
      test.outer = outer;
      Partition::Step step(partition, 2, a.box, g.arrays(), direction, {1., depth});
      test(step);
      partition.set_device(0);
    }
  puts("Sparse QEq exchange: PASS");
}

template <typename T>
struct Solve {
  PartitionQEq<T> qeq;
  Box& box;
  QEqResult result{};
  GPU_Vector<float> q;
  size_t generation = 0;
  int rebuilds = 0, empty = 0, moved = 0;
  std::vector<int> owner;
  bool audit = false;
  std::vector<T> reference;
  double max_delta = 0, neutrality = 0;
  Solve(const ForceFieldHost& ff, Box& b, int n) : qeq(ff), box(b), q(n), owner(n, -1), reference(n)
  {
  }
  void operator()(Partition::Step& step)
  {
    result = qeq.solve(step, box);
    step.gather_owned(qeq, q);
    if (step.generation() != generation)
      ++rebuilds;
    generation = step.generation();
    if (!audit)
      return;
    const int n = step.num_atoms();
    std::vector<int> order(n);
    if (step.order())
      CHECK(gpuMemcpy(order.data(), step.order(), sizeof(int) * n, gpuMemcpyDeviceToHost));
    else
      std::iota(order.begin(), order.end(), 0);
    std::vector<float> gathered(n);
    q.copy_to_host(gathered.data());
    std::vector<int> seen(n);
    double sum = 0;
    for (int p = 0; p < step.num_partitions(); ++p) {
      const auto& l = step.layout(p);
      if (!l.num_owned()) {
        ++empty;
        continue;
      }
      CHECK(gpuSetDevice(step.device(p)));
      std::vector<T> values(l.num_local());
      CHECK(gpuMemcpy(
        values.data(), qeq.charge(p).data(), sizeof(T) * values.size(), gpuMemcpyDeviceToHost));
      for (int i = 0; i < l.num_local(); i++) {
        const int id = order[l.source_index(i)];
        const double delta = fabs(double(values[i]) - reference[id]);
        check(std::isfinite(delta), "nonfinite charge");
        max_delta = std::max(max_delta, delta);
        check(float(values[i]) == gathered[id], "ghost or collected charge mismatch");
        if (i < l.num_owned()) {
          sum += values[i];
          if (owner[id] != -1 && owner[id] != p)
            ++moved;
          owner[id] = p;
          ++seen[id];
        }
      }
    }
    CHECK(gpuSetDevice(0));
    for (int c : seen)
      check(c == 1, "atom ownership");
    neutrality = std::max(neutrality, fabs(sum) / n);
    check(max_delta < (sizeof(T) == 4 ? 5.e-5 : 2.e-8), "partition vs serial charge");
    check(neutrality < (sizeof(T) == 4 ? 2.e-7 : 1.e-12), "neutrality");
  }
};

static double elapsed(Clock::time_point t)
{
  return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}

template <typename T>
static void run(const std::string& name, int parts, bool emulate, int warm, int steps, int repeats)
{
  const bool small = (name == "migration");
  Sample sample = small ? cluster() : read_case(name);
  const int n = sample.type.size(), frames = warm + steps;
  auto ff = read_field(small ? "water" : name);
  if (sizeof(T) == 8) {
    ff.ctrl.qeq_tol = 1.e-10;
    ff.ctrl.qeq_check_freq = 3;
  }
  const double rc = ff.ctrl.nonb_cut;
  std::vector<double> sequence;
  if (!small)
    sequence = trajectory(ff, sample, frames);
  else {
    for (int k = 0; k < frames; k++) {
      auto x = sample.x;
      for (int i = 0; i < n; i++) {
        x[i] += 23.0 * (k / 6) + .002 * std::sin(.14 * k + i * .13);
        x[i] -= sample.box.cpu_h[0] * floor(x[i] / sample.box.cpu_h[0]);
      }
      sequence.insert(sequence.end(), x.begin(), x.end());
    }
  }
  Inputs g(sample);
  double one = 0, many = 0;
  for (int rep = 0; rep < repeats; rep++) {
    Partition partition;
    partition.initialize(parts, emulate, n);
    Solve<T> split(ff, sample.box, n);
    int direction = -1;
    ReaxFFEngine<T> serial(ff, n, rc, {});
    int n1 = 0, np = 0, changes = 0, cold = 0, cold_p = 0;
    double us1 = 0, usp = 0, r1 = 0, rp = 0;
    for (int k = 0; k < frames; k++) {
      g.x.copy_from_host(sequence.data() + size_t(k) * 3 * n);
      CHECK(gpuStreamSynchronize(0));
      split.audit = small || rep == 0;
      QEqResult baseline{};
      for (int pass = 0; pass < 2; ++pass) {
        if (pass == (split.audit ? 0 : (rep + k) % 2)) {
          auto t = Clock::now();
          baseline = serial.compute_charges(sample.box, g.type, g.x);
          CHECK(gpuStreamSynchronize(0));
          if (k >= warm)
            us1 += elapsed(t);
          if (split.audit)
            CHECK(gpuMemcpy(
              split.reference.data(),
              serial.charge().data(),
              sizeof(T) * n,
              gpuMemcpyDeviceToHost));
        } else {
          auto t = Clock::now();
          Partition::Step step(partition, n, sample.box, g.arrays(), direction, {rc, 1});
          split(step);
          partition.set_device(0);
          if (k >= warm)
            usp += elapsed(t);
        }
      }
      if (!k) {
        cold = baseline.iterations;
        cold_p = split.result.iterations;
      }
      if (k >= warm) {
        n1 += baseline.iterations;
        np += split.result.iterations;
        changes += baseline.iterations != split.result.iterations;
      }
      r1 = std::max(r1, std::max(baseline.residual_s, baseline.residual_t));
      rp = std::max(rp, std::max(split.result.residual_s, split.result.residual_t));
      check(rp <= 1.0001 * ff.ctrl.qeq_tol && r1 <= 1.0001 * ff.ctrl.qeq_tol, "residual");
      if (small && k >= 6 && k % 6 == 0)
        check(
          split.result.iterations <= baseline.iterations + 2 * ff.ctrl.qeq_check_freq,
          "history migration");
    }
    if (small) {
      check(split.moved && split.rebuilds > 1 && split.rebuilds < frames, "reassignment and reuse");
      if (parts >= 3)
        check(split.empty, "empty partition");
    }
    printf(
      "%s FP%zu P=%d %s %d rebuilds=%d cold=%d/%d meanCG=%.3f/%.3f different=%d "
      "maxResidual=%.3g/%.3g",
      name.c_str(),
      8 * sizeof(T),
      parts,
      emulate ? "emulated" : "devices",
      rep,
      split.rebuilds,
      cold,
      cold_p,
      double(n1) / steps,
      double(np) / steps,
      changes,
      r1,
      rp);
    if (split.audit)
      printf(
        " moved=%d empty=%d max|dq|=%.4g max|sum(q)|/N=%.4g PASS\n",
        split.moved,
        split.empty,
        split.max_delta,
        split.neutrality);
    else {
      one += steps * n / us1;
      many += steps * n / usp;
      printf(" us/call=%.3f/%.3f\n", us1 / steps, usp / steps);
    }
    fflush(stdout);
  }
  if (!small)
    printf(
      "%s QEq incl. neighbors and charge gathering, mean M atom-step/s %.4f vs %.4f, ratio %.4f "
      "(%s)\n",
      name.c_str(),
      one / (repeats - 1),
      many / (repeats - 1),
      many / one,
      emulate ? "single device emulation, no scaling claim" : "hardware");
}

int main(int argc, char** argv)
{
  check(argc == 6, "test_reaxff_qeq emulate|devices P warm steps repeats");
  const bool emulate = std::string(argv[1]) == "emulate";
  check(emulate || std::string(argv[1]) == "devices", "mode");
  int parts = atoi(argv[2]), warm = atoi(argv[3]), steps = atoi(argv[4]), reps = atoi(argv[5]);
  check(
    parts >= 2 && parts <= 3 && warm >= 4 && steps >= 4 && warm + steps <= 1500 && reps >= 1 &&
      reps <= 10,
    "arguments");
  int devices = 0;
  CHECK(gpuGetDeviceCount(&devices));
  check(devices >= (emulate ? 1 : parts), "visible device count");
  CHECK(gpuSetDevice(0));
  check_sparse_exchange();
  for (int p = 2; p <= 4; ++p) {
    run<float>("migration", p, true, 6, 24, 1);
    run<double>("migration", p, true, 6, 24, 1);
  }
  if (!emulate) {
    run<float>("migration", parts, false, 6, 24, 1);
    run<double>("migration", parts, false, 6, 24, 1);
  }
  run<float>("water", parts, emulate, warm, steps, reps + 1);
  run<float>("pe", parts, emulate, warm, steps, reps + 1);
  puts("ReaxFF partition QEq: PASS");
}
