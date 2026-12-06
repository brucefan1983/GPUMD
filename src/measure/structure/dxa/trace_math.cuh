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

/*----------------------------------------------------------------------------80
Major contributors:
  Alexander Stukowski: OVITO lattice vectors and transformations used for tracing.
  OpenAI Codex: CUDA vector and matrix operations for tracing and mapping.
------------------------------------------------------------------------------*/

#pragma once
#include "network.cuh"
#include <cmath>
#ifdef __CUDACC__
#define TRACE_FN __device__
#else
#define TRACE_FN
#endif

namespace native_trace
{
struct Vector3 {
  double v[3];
  TRACE_FN static Vector3 Zero() { return {}; }
  TRACE_FN static Vector3 Origin() { return {}; }
  TRACE_FN double x() const { return v[0]; }
  TRACE_FN double y() const { return v[1]; }
  TRACE_FN double z() const { return v[2]; }
  TRACE_FN Vector3& operator+=(Vector3 b)
  {
    for (int i = 0; i < 3; ++i)
      v[i] += b.v[i];
    return *this;
  }
  TRACE_FN Vector3& operator-=(Vector3 b)
  {
    for (int i = 0; i < 3; ++i)
      v[i] -= b.v[i];
    return *this;
  }
  TRACE_FN Vector3 operator+(Vector3 b) const
  {
    Vector3 a = *this;
    return a += b;
  }
  TRACE_FN Vector3 operator-(Vector3 b) const
  {
    Vector3 a = *this;
    return a -= b;
  }
  TRACE_FN Vector3 operator-() const { return {{-x(), -y(), -z()}}; }
  TRACE_FN Vector3 operator/(int n) const { return {{x() / n, y() / n, z() / n}}; }
  TRACE_FN bool isZero(double tol) const
  {
    return fabs(x()) <= tol && fabs(y()) <= tol && fabs(z()) <= tol;
  }
  TRACE_FN bool operator!=(Vector3 b) const { return x() != b.x() || y() != b.y() || z() != b.z(); }
};
using Point3 = Vector3;
TRACE_FN inline Vector3 vec(Vec x) { return {{x.a[0], x.a[1], x.a[2]}}; }
TRACE_FN inline Vec wire(Vector3 x) { return {{x.x(), x.y(), x.z()}}; }
struct Matrix3 {
  double a[3][3];
  TRACE_FN static Matrix3 Identity() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }
  TRACE_FN void setIdentity() { *this = Identity(); }
  TRACE_FN Vector3 operator*(Vector3 b) const
  {
    Vector3 x;
    for (int i = 0; i < 3; ++i)
      x.v[i] = a[i][0] * b.x() + a[i][1] * b.y() + a[i][2] * b.z();
    return x;
  }
  TRACE_FN Matrix3 operator*(const Matrix3& b) const
  {
    Matrix3 m;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        m.a[i][j] = a[i][0] * b.a[0][j] + a[i][1] * b.a[1][j] + a[i][2] * b.a[2][j];
    return m;
  }
  TRACE_FN bool equals(const Matrix3& b, double tolerance) const
  {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (fabs(a[i][j] - b.a[i][j]) > tolerance)
          return false;
    return true;
  }
};
TRACE_FN inline Matrix3 mat(const Mat& a)
{
  Matrix3 m;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      m.a[i][j] = a.a[i][j];
  return m;
}
} // namespace native_trace
