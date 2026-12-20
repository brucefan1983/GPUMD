#pragma once

class Box;
class MultiGPU;

struct Reciprocal_Atoms {
  int stride;
  const float* charge;
  const float* C6;
  float* D_real;
  float* D_C6;
  double* potential;
  double* force;
  double* virial;
};
