#include "force/neighbor.cuh"
#include "force/neighbor_skin.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

static Box make_box(double shear)
{
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = 16.0;
  box.cpu_h[1] = shear;
  box.get_inverse();
  return box;
}

static void check_bounds()
{
  assert(grow_neighbor_capacity(11, 16) == 12);
  assert(grow_neighbor_capacity(20, 21) == 21);
  assert(grow_neighbor_capacity(20, 20) == 20);
  assert(get_buffered_cell_size(4.0) == std::nextafter(2.0f, INFINITY));
  assert(get_buffered_cutoff_square(4.0) == std::nextafter(16.0f, INFINITY));

  const Box reference = make_box(0.0);
  BoxDeformation change{};
  assert(change.displacement_limit(reference, reference, 4.0, 1.0) == 0.5);
  assert(change.displacement_limit(make_box(2.0), reference, 4.0, 1.0) == 0.25);
  assert(change.displacement_limit(make_box(4.0), reference, 4.0, 1.0) == 0.0);
}

static constexpr int n = 12;

static void check_candidates(const NeighborManager& manager, bool include_endpoints)
{
  int counts[n], neighbors[n * n];
  assert(manager.get_candidate_NL().size() == n * n);
  CHECK(
    gpuMemcpy(counts, manager.get_candidate_NN().data(), sizeof(counts), gpuMemcpyDeviceToHost));
  CHECK(gpuMemcpy(
    neighbors, manager.get_candidate_NL().data(), sizeof(neighbors), gpuMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) {
    int count = 0;
    for (int j = 0; j < n; ++j) {
      if (i == j || (!include_endpoints && std::abs(i - j) == n - 1))
        continue;
      assert(neighbors[count * n + i] == j);
      ++count;
    }
    assert(counts[i] == count);
  }
}

static void check_rebuild()
{
  NeighborManager manager;
  manager.initialize_auto(3.0, n);
  Box box = make_box(0.0);
  double xyz[3 * n] = {};
  for (int i = 0; i < n; ++i) {
    xyz[i] = 4.0 + 0.25 * i;
    xyz[n + i] = 8.0;
  }
  xyz[n - 1] = 8.0;
  GPU_Vector<double> position(3 * n);
  position.copy_from_host(xyz);
  manager.update(n, box, position);
  check_candidates(manager, true);

  box = make_box(2.0);
  for (int i = 0; i < n; ++i)
    xyz[i] += 1.0;
  xyz[n - 1] += 0.125;
  position.copy_from_host(xyz);
  manager.update(n, box, position);
  check_candidates(manager, true);

  xyz[n - 1] += 0.125;
  position.copy_from_host(xyz);
  manager.update(n, box, position);
  check_candidates(manager, false);
}

int main(int argc, char** argv)
{
  if (argc == 2 && std::strcmp(argv[1], "--overflow") == 0) {
    grow_neighbor_capacity(21, 20);
    return 0;
  }
  check_bounds();
  if (argc == 2 && std::strcmp(argv[1], "--host") == 0) {
    std::puts("Neighbor bounds PASS");
    return 0;
  }
  if (argc != 1)
    return 2;
  check_rebuild();
  std::puts("Neighbor bounds, growth, reuse and rebuild PASS");
}
