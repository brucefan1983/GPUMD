// Exercise the host core with GPUMD's actual Box, including its stale caches.
#include <cmath>
#include <fstream>
#include <sstream>
#ifndef __CUDACC__
#define __host__
#define __device__
#include "../../../src/model/box.cuh"
#undef __host__
#undef __device__
#define REACT_COUNT_CORE_ONLY
#define REACT_COUNT_TEST_GPUMD_BOX
#endif
#include "../../../src/measure/compute_react_count.cu"
#ifdef __CUDACC__
#include "../../../src/utilities/run_input.cuh"
#endif
#ifndef __CUDACC__
using namespace react_count;
#endif

static void set_length(Box& box, double length)
{
  for (double& value : box.cpu_h)
    value = 0.0;
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = length;
  box.cpu_h[9] = box.cpu_h[13] = box.cpu_h[17] = 1.0 / length;
  box.is_orthogonal = true;
}

static void set_lattice(Box& box, const double lattice[9])
{
  for (double& value : box.cpu_h)
    value = 0.0;
  box.cpu_h[0] = lattice[0];
  box.cpu_h[3] = lattice[1];
  box.cpu_h[6] = lattice[2];
  box.cpu_h[1] = lattice[3];
  box.cpu_h[4] = lattice[4];
  box.cpu_h[7] = lattice[5];
  box.cpu_h[2] = lattice[6];
  box.cpu_h[5] = lattice[7];
  box.cpu_h[8] = lattice[8];

  const double* h = box.cpu_h;
  const double determinant = h[0] * (h[4] * h[8] - h[5] * h[7]) +
                             h[1] * (h[5] * h[6] - h[3] * h[8]) +
                             h[2] * (h[3] * h[7] - h[4] * h[6]);
  box.cpu_h[9] = (h[4] * h[8] - h[5] * h[7]) / determinant;
  box.cpu_h[10] = (h[2] * h[7] - h[1] * h[8]) / determinant;
  box.cpu_h[11] = (h[1] * h[5] - h[2] * h[4]) / determinant;
  box.cpu_h[12] = (h[5] * h[6] - h[3] * h[8]) / determinant;
  box.cpu_h[13] = (h[0] * h[8] - h[2] * h[6]) / determinant;
  box.cpu_h[14] = (h[2] * h[3] - h[0] * h[5]) / determinant;
  box.cpu_h[15] = (h[3] * h[7] - h[4] * h[6]) / determinant;
  box.cpu_h[16] = (h[1] * h[6] - h[0] * h[7]) / determinant;
  box.cpu_h[17] = (h[0] * h[4] - h[1] * h[3]) / determinant;
  box.is_orthogonal = false;
}

static void run_triclinic(const std::string& output_base)
{
  std::ifstream input("triclinic.xyz");
  int number_of_atoms = 0;
  std::string comment;
  if (!(input >> number_of_atoms) || !std::getline(input, comment) || !std::getline(input, comment))
    throw std::runtime_error("cannot read triclinic.xyz header");

  const std::string key = "Lattice=\"";
  const size_t start = comment.find(key);
  if (start == std::string::npos)
    throw std::runtime_error("triclinic.xyz has no lattice");
  const size_t end = comment.find('"', start + key.size());
  std::istringstream lattice_stream(comment.substr(start + key.size(), end - start - key.size()));
  double lattice[9];
  for (double& value : lattice) {
    if (!(lattice_stream >> value))
      throw std::runtime_error("invalid triclinic lattice");
  }

  std::vector<int> types(number_of_atoms, 0);
  std::vector<double> positions(static_cast<size_t>(number_of_atoms) * 3);
  for (int i = 0; i < number_of_atoms; ++i) {
    std::string atom_line;
    std::string symbol;
    if (!std::getline(input, atom_line))
      throw std::runtime_error("truncated triclinic.xyz");
    std::istringstream atom_stream(atom_line);
    if (
      !(atom_stream >> symbol >> positions[3 * i] >> positions[3 * i + 1] >>
        positions[3 * i + 2]) ||
      symbol != "C")
      throw std::runtime_error("triclinic geometry must contain carbon atoms");
  }

  Config cfg;
  cfg.output_base = output_base;
  cfg.events = true;
  cfg.make_elements({"C"}, {}, {});
  Engine engine(cfg);
  engine.open(number_of_atoms);
  Box box;
  set_lattice(box, lattice);
  engine.step(1, number_of_atoms, types.data(), positions.data(), box);
  engine.close();
}

int main(int argc, char** argv)
{
#ifdef __CUDACC__
  if (argc > 2 && std::string(argv[1]) == "parse") {
    std::vector<std::string> tokens{"compute_react_count"};
    for (int i = 2; i < argc; ++i)
      tokens.push_back(argv[i]);
    auto action = create_compute_react_count(tokens);
    return action->action_name == "compute_react_count" ? 0 : 1;
  }
#endif
  if (argc != 3)
    return 1;
  const std::string mode = argv[1];
  if (mode == "triclinic") {
    run_triclinic(argv[2]);
    return 0;
  }
  Config cfg;
  cfg.output_base = argv[2];
  cfg.events = true;
  cfg.make_elements({mode == "unknown" ? "Xe" : "C"}, {}, {});
  if (mode == "duplicate")
    cfg.make_elements({"C", "C"}, {}, {});
  if (mode == "introduced") {
#ifdef __CUDACC__
    const std::string potential = cfg.output_base + ".potential";
    {
      std::ofstream file(potential);
      file << "nep 2 C O\n";
    }
    RunInput input(
      std::vector<std::string>{"potential " + potential, "mc sgc 1 1 300 300 2 C 0 O 0"});
    prepare_compact_nep_files({"C"}, input);
    cfg.make_elements(infer_elements(2, {0, 0}, {"C", "C"}, get_compact_nep_species()), {}, {});
    std::remove(potential.c_str());
#else
    cfg.make_elements(infer_elements(2, {0, 0}, {"C", "C"}, {"C", "O"}), {}, {});
#endif
  }
  if (mode == "unmapped")
    infer_elements(2, {0, 0}, {"C", "C"}, {});
  if (mode == "zero")
    cfg.radius[0] = 0.0;
  Engine engine(cfg);
  engine.open(2);
  Box box;
  set_length(box, 20.0);
  int types[] = {0, mode == "duplicate" ? 1 : 0};
  const double positions[] = {1, 1, 1, mode == "duplicate" ? 5.0 : 2.5, 1, 1};
  // The first frame sees the default zero thickness caches.
  engine.step(1, 2, types, positions, box);
  // Simulate a box change without a neighbor-list cache update.
  box.thickness_x = box.thickness_y = box.thickness_z = 20.0;
  set_length(box, mode == "thin" ? 3.0 : 10.0);
  if (mode == "introduced")
    types[1] = 1;
  engine.step(2, 2, types, positions, box);
  // A tilted lattice also derives thickness from the inverse lattice.
  box.cpu_h[1] = 3.0;
  box.cpu_h[10] = -0.03;
  box.is_orthogonal = false;
  engine.step(3, 2, types, positions, box);
  return 0;
}
