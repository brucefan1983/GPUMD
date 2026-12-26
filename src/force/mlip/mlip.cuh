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
#include "force/potential.cuh"
#include "mlip_neighbor.cuh"
#include "mlip_utils.cuh"
#include <memory>
#include <string>
#include <vector>

// External potentials implement one constructor and evaluate(). The model owns
// its resources; Config paths and Frame data are borrowed for the call only.
class MLIP : public Potential
{
public:
  struct Config {
    std::string settings;
    std::string model; // Optional for self-contained settings files.
    int num_atoms;
    int device_id;
    std::vector<std::string> elements;

    const char* require_model() const;
  };

  struct Frame {
    int N;
    Box& box;
    const GPU_Vector<int>& type;
    const GPU_Vector<double>& position; // x[N], y[N], z[N]
    GPU_Vector<double>& energy;         // per atom
    GPU_Vector<double>& force;          // fx[N], fy[N], fz[N]
    GPU_Vector<double>& virial;         // xx yy zz xy xz yz yx zx zy, each [N]
    const std::vector<Group>& group;
    float temperature;
  };

  // Use REGISTER_MLIP("my_model", MyModel) in one translation unit.
  template <class Model>
  struct Register {
    explicit Register(const char* name)
    {
      add(name, [](const Config& config) -> std::unique_ptr<MLIP> {
        return std::make_unique<Model>(config);
      });
    }
  };

  static bool registered(const std::string& name);
  static std::unique_ptr<MLIP> create(const std::string& name, const Config& config);

  void compute(const Force_Input& input) final;
  void reset_state() override
  {
    Potential::reset_state();
    invalidate_neighbors();
  }

protected:
  virtual void evaluate(const Frame& frame) = 0;

  // Device views are valid until the next list/graph request or end of evaluate().
  mlip::List neighbors(const Frame& f) { return lists_.get(f.N, rc, f.box, f.position, true); }
  mlip::List candidates(const Frame& f, int capacity = 0)
  {
    return lists_.get(f.N, rc, f.box, f.position, false, capacity);
  }
  void invalidate_neighbors() { lists_.invalidate(); }

  template <class T>
  mlip::Graph<T> edges(const Frame& f)
  {
    return lists_.graph<T>(f.N, f.box, f.position, neighbors(f));
  }

  template <class T>
  void add_results(
    const Frame& f,
    const T* energy,
    const T* force,
    const T* virial,
    mlip::Virial layout = mlip::Virial::RowMajor,
    mlip::Units units = {})
  {
    mlip::accumulate(
      f.N, energy, force, virial, f.energy.data(), f.force.data(), f.virial.data(), layout, units);
  }

private:
  using Factory = std::unique_ptr<MLIP> (*)(const Config&);
  static void add(const std::string& name, Factory factory);
  mlip::NeighborLists lists_;
};

#define GPUMD_MLIP_JOIN_(a, b) a##b
#define GPUMD_MLIP_JOIN(a, b) GPUMD_MLIP_JOIN_(a, b)
#define REGISTER_MLIP(NAME, MODEL)                                                                 \
  static MLIP::Register<MODEL> GPUMD_MLIP_JOIN(mlip_register_, __LINE__)(NAME)
