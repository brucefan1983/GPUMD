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
#include "utilities/nep_spin/spin_layout.cuh"
#include <iomanip>
#include <sstream>

namespace nep_spin
{
static inline void write_layout_constant(std::ostringstream& out, const char* name, int value)
{
  out << "enum : int { " << name << " = " << value << " };\n";
}

static inline void begin_layout_getter(std::ostringstream& out, const char* type, const char* name)
{
  out << "__device__ __forceinline__ " << type << " " << name << "(int i) const { switch(i) {\n";
}

// Bake the existing layout tables into getters, so unrolled accesses are constants.
// This generates metadata only; all forward and adjoint arithmetic stays in the shared kernel.
inline std::string compile_layout(const Layout& v, int soc, const char* table = "aggregate_terms")
{
  std::ostringstream out;
  out << std::scientific << std::setprecision(17);
  out << "namespace nep_spin { ";
  // Warp lanes read the same term. Tables above 64 KiB use read-only global memory.
  out << "__device__ " << (v.terms.size() * sizeof(Term) <= 64 * 1024 ? "__constant__" : "const")
      << " Term " << table << "[] = {\n";
  for (const auto& p : v.terms) {
    out << '{' << p.geometry << ',' << p.spin << ',' << p.output << ',' << p.path << ','
        << p.neighbor << ',' << p.coefficient << "f},\n";
  }
  out << "};\n";
  out << "struct CompiledLayout {\n";
  write_layout_constant(out, "edge_cached", v.lmax == 2 && v.order == 2 ? 1 : 0);
  out << "const float* edge_radial = nullptr;\n";
  write_layout_constant(out, "tile", training_tile(v.lmax, v.order));
  write_layout_constant(out, "channels", v.channels);
  write_layout_constant(out, "lmax", v.lmax);
  write_layout_constant(out, "order", v.order);
  write_layout_constant(out, "soc", soc);
  write_layout_constant(out, "primitive_count", v.primitives.size());
  write_layout_constant(out, "sector_count", v.sectors.size());
  write_layout_constant(out, "term_count", v.terms.size());
  write_layout_constant(out, "center_count", v.centers.size());
  write_layout_constant(out, "path_count", v.path_count);
  write_layout_constant(out, "components", v.components);
  write_layout_constant(out, "component_capacity", v.components);
  write_layout_constant(out, "spin_capacity", v.spin_components);
  write_layout_constant(out, "spin_components", v.spin_components);
  write_layout_constant(out, "harmonic_capacity", (v.lmax + 1) * (v.lmax + 1));
  const char* end_getter = "default: return {}; } }\n";
  begin_layout_getter(out, "Primitive", "primitive");
  for (size_t i = 0; i < v.primitives.size(); ++i) {
    const auto& p = v.primitives[i];
    out << "case " << i << ": return {" << p.degree << ',' << p.l << ',' << p.offset << "};\n";
  }
  out << end_getter;
  begin_layout_getter(out, "Sector", "sector");
  for (size_t i = 0; i < v.sectors.size(); ++i) {
    const auto& p = v.sectors[i];
    out << "case " << i << ": return {" << p.l << ',' << p.parity << ',' << p.time << ','
        << p.offset << ',' << p.norm_column << ',' << p.scalar_column << ',' << p.size << "};\n";
  }
  out << end_getter;
  out << "__device__ Term term(int i) const { return " << table << "[i]; }\n";
  begin_layout_getter(out, "Center", "center");
  for (size_t i = 0; i < v.centers.size(); ++i) {
    const auto& p = v.centers[i];
    out << "case " << i << ": return {" << p.primitive << ',' << p.output << ',' << p.weight
        << "};\n";
  }
  out << end_getter;
  begin_layout_getter(out, "Harmonic", "harmonic");
  int n = 0;
  for (const auto& p : harmonics) {
    if (p.component >= (v.lmax + 1) * (v.lmax + 1))
      continue;
    out << "case " << n++ << ": return {" << p.component << ',' << p.x << ',' << p.y << ',' << p.z
        << ',' << p.value << "};\n";
  }
  out << end_getter;
  write_layout_constant(out, "harmonic_count", n);
  out << "}; }\n";
  return out.str();
}
} // namespace nep_spin
