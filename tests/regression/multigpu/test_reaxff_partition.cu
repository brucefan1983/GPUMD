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

#include "force/reaxff/reaxff.cuh"
#include "model/atom.cuh"
#include "reaxff_test.cuh"
#include "utilities/run_input.cuh"

struct Values {
  std::vector<double> e, f, w;
  std::vector<float> q;
  explicit Values(int n) : e(n), f(n * 3), w(n * 9), q(n) {}
  void capture(Inputs& g, GPU_Vector<float>& charge)
  {
    g.e.copy_to_host(e.data());
    g.f.copy_to_host(f.data());
    g.w.copy_to_host(w.data());
    charge.copy_to_host(q.data());
  }
  template <class T>
  void transfer(FILE* file, std::vector<T>& data, bool save)
  {
    size_t n = data.size();
    size_t got =
      save ? fwrite(data.data(), sizeof(T), n, file) : fread(data.data(), sizeof(T), n, file);
    check(got == n, "reference data");
  }
  void transfer(FILE* file, bool save)
  {
    transfer(file, e, save);
    transfer(file, f, save);
    transfer(file, w, save);
    transfer(file, q, save);
  }
};

static bool checkpoint(int k, int warm, int frames)
{
  return k == 0 || k == warm - 1 || k == warm || k == frames / 2 || k % 64 == 0 || k == frames - 1;
}

static void clear_outputs(Inputs& g, double offset)
{
  g.e.fill(offset);
  g.f.fill(2 * offset);
  g.w.fill(4 * offset);
  CHECK(gpuStreamSynchronize(0));
}

#ifdef REAXFF_R2_ORIGINAL

int main(int argc, char** argv)
{
  check(argc == 4, "original name warm steps");
  const std::string name = argv[1];
  const int warm = atoi(argv[2]), frames = warm + atoi(argv[3]);
  auto a = read_case(name);
  const int n = a.type.size();
  auto ff = read_field(name);
  auto x = trajectory(ff, a, frames);
  FILE* file = fopen("sequence.bin", "wb");
  check(file, "write reference");
  check(fwrite(x.data(), sizeof(double), x.size(), file) == x.size(), "write sequence");
  Inputs g(a);
  ReaxFFEngine<float> engine(ff, n, ff.ctrl.nonb_cut, {});
  Values result(n);
  int saved = 0;
  for (int k = 0; k < frames; k++) {
    g.x.copy_from_host(x.data() + size_t(k) * 3 * n);
    clear_outputs(g, 0);
    engine.compute(n, a.box, g.type, g.x, g.e, g.f, g.w);
    if (checkpoint(k, warm, frames)) {
      result.capture(g, engine.get_charge_reference());
      result.transfer(file, true);
      saved++;
    }
  }
  check(!fclose(file), "close reference");
  printf(
    "%s original FP32 NVE %d frames, %d independent force checkpoints\n",
    name.c_str(),
    frames,
    saved);
}

#else

struct Deviation {
  double max = 0, squares = 0;
  size_t count = 0, peak = 0;
  template <class T>
  void compare(const std::vector<T>& a, const std::vector<T>& b)
  {
    for (size_t i = 0; i < a.size(); i++) {
      double delta = fabs(double(a[i]) - double(b[i]));
      check(std::isfinite(delta), "finite results");
      if (delta > max) {
        max = delta;
        peak = count + i;
      }
      squares += delta * delta;
    }
    count += a.size();
  }
  double rms() const { return std::sqrt(squares / count); }
};

struct Audit {
  Deviation e, f, w, q;
  double neutral = 0;
  int frames = 0;
  void add(const Values& a, const Values& b)
  {
    e.compare(a.e, b.e);
    f.compare(a.f, b.f);
    w.compare(a.w, b.w);
    q.compare(a.q, b.q);
    const double mean = std::accumulate(b.q.begin(), b.q.end(), 0.) / b.q.size();
    neutral = std::max(neutral, fabs(mean));
    ++frames;
  }
  void peaks(const std::string& tag, int n) const
  {
    printf(
      "%s peaks (zero-based) E frame=%zu atom=%zu, F frame=%zu atom=%zu component=%zu, "
      "W9 frame=%zu atom=%zu component=%zu, q frame=%zu atom=%zu\n",
      tag.c_str(),
      e.peak / n,
      e.peak % n,
      f.peak / (3 * n),
      f.peak % n,
      f.peak / n % 3,
      w.peak / (9 * n),
      w.peak % n,
      w.peak / n % 9,
      q.peak / n,
      q.peak % n);
  }
  void report(const std::string& tag) const
  {
    printf(
      "%s frames=%d max E/F/W9/q=%.5g/%.5g/%.5g/%.5g RMS=%.5g/%.5g/%.5g/%.5g |sum(q)|/N=%.5g\n",
      tag.c_str(),
      frames,
      e.max,
      f.max,
      w.max,
      q.max,
      e.rms(),
      f.rms(),
      w.rms(),
      q.rms(),
      neutral);
    fflush(stdout);
  }
  void finish(const std::string& tag, bool fp64 = false, bool fixed = false)
  {
    report(tag);
    check(frames > 0, "empty audit");
    if (fp64) {
      const double tol = fixed ? 1.e-9 : 1.e-7;
      check(e.max < tol && f.max < tol && w.max < tol, "FP64 E/F/W9");
      check(q.max < 1.5e-7, "exported FP64 charges");
    } else {
      check(e.max < 5.e-4 && f.max < 8.e-4 && w.max < 1.5e-3, "FP32 E/F/W9");
      check(e.rms() < 5.e-5 && f.rms() < 5.e-5 && w.rms() < 8.e-5, "FP32 RMS");
      check(q.max < 5.e-5, "FP32 charges");
    }
    if (fixed)
      check(q.max == 0., "fixed charges preserved");
    else
      check(neutral < 2.e-7, "neutrality");
  }
};

struct Split {
  Partition partition;
  std::unique_ptr<ReaxFF> model;
  Split(
    const std::string& name,
    Sample& a,
    int parts,
    bool emulate,
    const std::vector<float>& q,
    bool request_virial,
    int direction)
  {
    Atom atom;
    atom.number_of_atoms = a.type.size();
    atom.cpu_charge = q;
    partition.initialize(parts, emulate, atom.number_of_atoms);
    std::string path = name + ".txt";
    FILE* in = fopen(path.c_str(), "r");
    char tag[32];
    int elements = 0;
    check(
      in && fscanf(in, "%31s%d", tag, &elements) == 2 && std::string(tag) == "reaxff", "wrapper");
    RunInput input(std::vector<std::string>{request_virial ? "compute 1 1 virial" : "run 1"});
    model.reset(new ReaxFF(in, elements, atom, path, input, partition, direction));
    fclose(in);
  }
  double compute(Sample& a, Inputs& g)
  {
    auto t = Clock::now();
    model->compute(a.type.size(), a.box, g.type, g.x, g.e, g.f, g.w, {}, 0);
    CHECK(gpuStreamSynchronize(0));
    return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
  }
  void verify(int n)
  {
    int total = 0;
    for (int p = 0; p < partition.num_partitions(); ++p)
      total += partition.num_owned(p);
    check(total == n, "partition path and ownership");
  }
};

static Sample chain()
{
  Sample a;
  std::ifstream in("chain.txt");
  double x, y, z;
  int t;
  std::vector<double> yy, zz;
  while (in >> t >> x >> y >> z) {
    a.type.push_back(t);
    a.x.push_back(x);
    yy.push_back(y);
    zz.push_back(z);
  }
  check(a.x.size() == 18 && in.eof(), "boundary chain");
  a.type.push_back(1);
  a.x.push_back(a.x[14] + 1.325);
  yy.push_back(yy[14]);
  zz.push_back(zz[14]);
  a.x.insert(a.x.end(), yy.begin(), yy.end());
  a.x.insert(a.x.end(), zz.begin(), zz.end());
  return a;
}

static void small(const std::string& name, int parts, bool emulate, bool fixed)
{
  const bool pe = name == "pe";
  Sample a = pe ? chain() : cluster();
  a.set_box(264.5, 30., 32.);
  const int n = a.type.size();
  const std::string path = name + (fixed ? "_double_0" : "_double_1");
  auto ff = read_field(path);
  std::vector<float> q(n);
  if (fixed && !pe)
    for (int i = 0; i < n; ++i)
      q[i] = a.type[i] ? .25f : -.5f;
  ReaxFFEngine<double> one(ff, n, ff.ctrl.nonb_cut, q);
  Split many(path, a, parts, emulate, q, true, 0);
  Audit compare;
  Inputs g(a);
  Values v1(n), vp(n);
  double df = 0;
  int empty = 0;
  for (int k = 0; k < 30; k++) {
    auto x = a.x;
    if (pe) {
      if (k % 6 == 0) {
        for (int i = 0; i < 18; i++) {
          if (x[i] < 133)
            x[i] -= .496;
          else if (x[i] > 142)
            x[i] += .496;
        }
      } else
        x[18] = a.x[14] + (k % 2 ? 1.10 : 1.55);
    }
    for (int i = 0; i < n; i++) {
      double shift =
        pe ? double((k / 6) * 66 - (parts == 3 ? 44 : 0)) : 107.5 + double((k / 6) * 44);
      if (!pe)
        x[i] += .009 * std::sin(.3 * k + .1 * i);
      x[i] += shift;
      x[i] -= 264.5 * floor(x[i] / 264.5);
    }
    g.x.copy_from_host(x.data());
    clear_outputs(g, .125);
    one.compute(n, a.box, g.type, g.x, g.e, g.f, g.w);
    v1.capture(g, one.get_charge_reference());
    clear_outputs(g, .125);
    many.compute(a, g);
    many.verify(n);
    if (k <= 2 && pe)
      check(
        many.partition.num_owned(0) == 1,
        "six-bond chain must straddle the slab on the reused list");
    for (int p = 0; p < parts; p++)
      if (many.partition.num_owned(p) == 0)
        empty++;
    vp.capture(g, many.model->get_charge_reference());
    compare.add(v1, vp);
    if (k == 1 || k == 2)
      df += (k == 1 ? -1 : 1) * vp.f[0];
  }
  compare.finish(
    path + " migration P=" + std::to_string(parts) + " empty=" + std::to_string(empty),
    true,
    fixed);
  if (pe && fixed) {
    printf("Six-bond response dFx0=%.12g eV/A\n", df);
    check(fabs(df + .00088295970545) < 1.e-9, "six bond response");
  }
  if (pe)
    check(empty > 0, "empty partitions");
}

static void check_dimer_order(int parts, bool emulate)
{
  auto a = water_dimers(parts, 0);
  const int n = a.type.size();
  auto ff = read_field("water_fixed");
  std::vector<float> q(n);
  for (int i = 0; i < n; ++i)
    q[i] = a.type[i] ? .25f : -.5f;
  ReaxFFEngine<float> one(ff, n, ff.ctrl.nonb_cut, q);
  Split many("water_fixed", a, parts, emulate, q, false, 0);
  Inputs g(a);
  Values v1(n), vp(n);
  Audit compare;
  for (int k = 0; k <= 32; ++k) {
    a = water_dimers(parts, k);
    g.x.copy_from_host(a.x.data());
    clear_outputs(g, 0);
    one.compute(n, a.box, g.type, g.x, g.e, g.f, g.w);
    v1.capture(g, one.get_charge_reference());
    clear_outputs(g, 0);
    many.compute(a, g);
    many.verify(n);
    check(many.partition.num_owned(0) == n / 2, "water dimers must straddle the slab");
    vp.capture(g, many.model->get_charge_reference());
    compare.add(v1, vp);
  }
  compare.peaks("water fixed FP32 dimers", n);
  compare.finish("water fixed FP32 dimers", false, true);
}

static void check_single_path(bool emulate, bool nonperiodic)
{
  Sample a = cluster();
  a.set_box(64, 31, 32);
  if (nonperiodic)
    a.box.pbc_x = a.box.pbc_y = a.box.pbc_z = 0;
  const int n = a.type.size();
  for (int i = 0; i < n; ++i)
    a.x[i] += 3;
  const std::string name = "water_double_1";
  auto ff = read_field(name);
  ReaxFFEngine<double> one(ff, n, ff.ctrl.nonb_cut, {});
  Split single(name, a, 1, emulate, {}, nonperiodic, -1);
  Inputs g(a);
  Values v1(n), vp(n);
  g.x.copy_from_host(a.x.data());
  clear_outputs(g, 0);
  one.compute(n, a.box, g.type, g.x, g.e, g.f, g.w);
  v1.capture(g, one.get_charge_reference());
  clear_outputs(g, 0);
  single.compute(a, g);
  vp.capture(g, single.model->get_charge_reference());
  Audit compare;
  compare.add(v1, vp);
  compare.finish(nonperiodic ? "single nonperiodic virial" : "single periodic", true);
}

static void replay(const std::string& name, int parts, bool emulate, int warm, int steps, int reps)
{
  auto a = read_case(name);
  auto ff = read_field(name);
  const int n = a.type.size(), frames = warm + steps;
  FILE* file = fopen("sequence.bin", "rb");
  check(file, "open reference");
  std::vector<double> x(size_t(3 * n) * frames);
  check(fread(x.data(), sizeof(double), x.size(), file) == x.size(), "read sequence");
  Inputs g(a);
  Values base(n), v1(n), vp(n);
  double mean1 = 0, meanp = 0;
  for (int rep = 0; rep <= reps; rep++) {
    ReaxFFEngine<float> one(ff, n, ff.ctrl.nonb_cut, {});
    Split many(name, a, parts, emulate, {}, false, -1);
    Audit serial, split, full;
    double us1 = 0, usp = 0;
    for (int k = 0; k < frames; k++) {
      g.x.copy_from_host(x.data() + size_t(k) * 3 * n);
      for (int pass = 0; pass < 2; pass++) {
        clear_outputs(g, 0);
        if (pass == ((k + rep) % 2)) {
          auto t = Clock::now();
          one.compute(n, a.box, g.type, g.x, g.e, g.f, g.w);
          CHECK(gpuStreamSynchronize(0));
          if (k >= warm)
            us1 += std::chrono::duration<double, std::micro>(Clock::now() - t).count();
          if (!rep)
            v1.capture(g, one.get_charge_reference());
        } else {
          double dt = many.compute(a, g);
          if (k >= warm)
            usp += dt;
          if (!rep)
            vp.capture(g, many.model->get_charge_reference());
        }
      }
      if (!rep) {
        many.verify(n);
        split.add(v1, vp);
        if (checkpoint(k, warm, frames)) {
          base.transfer(file, false);
          serial.add(base, v1);
          full.add(base, vp);
        }
      }
    }
    if (!rep) {
      check(fgetc(file) == EOF && !ferror(file), "reference file length");
      fclose(file);
      split.peaks(name + " R2a single vs split", n);
      serial.finish(name + " original vs R2a single");
      full.finish(name + " original vs R2a split");
      split.finish(name + " R2a single vs split");
    } else {
      mean1 += steps * n / us1;
      meanp += steps * n / usp;
      printf(
        "%s full FP32 %s P=%d repeat=%d us/call=%.3f/%.3f\n",
        name.c_str(),
        emulate ? "emulated" : "devices",
        parts,
        rep,
        us1 / steps,
        usp / steps);
    }
    fflush(stdout);
  }
  printf(
    "%s full force, mean M atom-step/s %.4f vs %.4f ratio %.4f (%s)\n",
    name.c_str(),
    mean1 / reps,
    meanp / reps,
    meanp / mean1,
    emulate ? "emulation only" : "hardware");
}

int main(int argc, char** argv)
{
  check(argc == 7, "test_reaxff_partition name backend parts warm steps repeats");
  const bool emulate = std::string(argv[2]) == "emulate";
  const int parts = atoi(argv[3]), warm = atoi(argv[4]), steps = atoi(argv[5]),
            reps = atoi(argv[6]);
  check(
    parts >= 2 && parts <= 3 && warm >= 4 && steps >= 4 && warm + steps <= 1500 && reps >= 1 &&
      reps <= 10,
    "arguments");
  int count = 0;
  CHECK(gpuGetDeviceCount(&count));
  check(count >= (emulate ? 1 : parts), "device count");
  CHECK(gpuSetDevice(0));
  const std::string name = argv[1];
  check(name == "water" || name == "pe", "case");
  if (name == "water") {
    check_dimer_order(parts, emulate);
    check_single_path(emulate, false);
    check_single_path(emulate, true);
  }
  small(name, parts, emulate, true);
  small(name, parts, emulate, false);
  if (emulate)
    small(name, parts == 2 ? 3 : 2, true, true);
  replay(name, parts, emulate, warm, steps, reps);
  printf("%s ReaxFF R2a PASS\n", name.c_str());
}
#endif
