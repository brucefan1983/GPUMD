#pragma once
#include "structure/structure_partition.cuh"
#include <deque>

class Measure_Sample
{
public:
  void begin();
  void prepare_virial(MultiGPU* gpu, int components);
  const std::vector<double>& virial(MultiGPU* gpu, GPU_Vector<double>& data);
  const std::vector<double>&
  get(MultiGPU& gpu, GPU_Vector<double> Atom::* field, int method = -1, int group = -1);
  const std::vector<float>&
  get(MultiGPU& gpu, GPU_Vector<float> Atom::* field, int method, int group);
  Structure_Partition&
  structure(MultiGPU& gpu, const Atom& atom, const Box& box, double cutoff, int p);

private:
  using Number = GPU_Vector<double> Atom::*;
  using Scalar = GPU_Vector<float> Atom::*;
  struct Field {
    Number number = nullptr;
    Scalar scalar = nullptr;
    int method = -1;
    int group = -1;
    bool valid = false;
    std::vector<double> values;
    std::vector<float> floats;
  };
  Field&
  find(GPU_Vector<double> Atom::* number, GPU_Vector<float> Atom::* scalar, int method, int group);
  std::deque<Field> fields_;
  std::vector<GPU_Vector<double>> packed_double_;
  std::vector<GPU_Vector<float>> packed_float_;
  std::vector<int> group_index_;
  int method_ = -1;
  bool virial_ready_ = false, structure_ready_ = false;
  std::vector<double> total_;
  std::vector<GPU_Vector<double>> partial_;
  Structure_Sample structure_;
  std::vector<Structure_Partition> parts_;
};
