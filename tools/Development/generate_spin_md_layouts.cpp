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
#include "main_nep/nep_spin/spin_compile.cuh"
#include <iostream>
int main()
{
  std::cout << R"license(/*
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
#include "spin_layout.cuh"
)license";
  for (int soc = 0; soc <= 1; ++soc) {
    const nep_spin::Layout layout(3, 2, 2, soc);
    std::string text =
      nep_spin::compile_layout(layout, soc, soc ? "md_terms_soc" : "md_terms_no_soc");
    std::ostringstream getter;
    getter << std::scientific << std::setprecision(17)
           << "__device__ __forceinline__ Term quadratic_term(int i) const { switch(i) {\n";
    for (int i = 0; i < layout.terms.size(); ++i) {
      const auto& t = layout.terms[i];
      getter << "case " << i << ": return {" << t.geometry << ',' << t.spin << ',' << t.output
             << ',' << t.path << ',' << t.neighbor << ',' << t.coefficient << "f};\n";
    }
    getter << "default: return {}; } }\n";
    text.insert(text.find("__device__ Term term"), getter.str());
    const std::string name = "CompiledLayout";
    text.replace(text.find(name), name.size(), soc ? "MDLayoutSOC" : "MDLayoutNoSOC");
    for (const std::string key : {"tile", "edge_cached"}) {
      const std::string from = "enum : int { " + key + " = ";
      const auto a = text.find(from) + from.size();
      const auto b = text.find(" }", a);
      text.replace(a, b - a, key == "tile" ? "Tile" : "EdgeCached");
    }
    text.replace(
      text.find("struct MDLayout"), 0, "template<int Tile = 1, bool EdgeCached = false> ");
    std::cout << text;
  }
}
