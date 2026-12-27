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
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace
{
std::string read_file(const std::string& path)
{
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open " + path);
  }
  std::string data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (input.bad() || data.empty() || data.find('\0') != std::string::npos) {
    throw std::runtime_error("Empty or invalid JIT source: " + path);
  }
  return data;
}

std::vector<std::string> read_manifest(const std::string& path)
{
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Cannot open " + path);
  }
  std::vector<std::string> names;
  std::set<std::string> seen;
  std::string name;
  while (std::getline(input, name)) {
    if (!name.empty() && name.back() == '\r') {
      name.pop_back();
    }
    if (
      name.empty() || name.front() == '/' || name.find_first_of("\\:") != std::string::npos ||
      ("/" + name + "/").find("/../") != std::string::npos || !seen.insert(name).second) {
      throw std::runtime_error("Invalid or duplicate JIT source name: " + name);
    }
    for (unsigned char c : name) {
      if (c <= 32 || c >= 127) {
        throw std::runtime_error("Invalid JIT source name: " + name);
      }
    }
    names.push_back(name);
  }
  if (!input.eof() || input.bad() || names.empty()) {
    throw std::runtime_error("Empty or invalid JIT source manifest: " + path);
  }
  return names;
}

void write_literal(std::ostream& out, const std::string& data, size_t begin, size_t end)
{
  out << '"';
  for (size_t i = begin; i < end; ++i) {
    const unsigned char c = data[i];
    switch (c) {
      case '\t':
        out << "\\t";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '"':
        out << "\\\"";
        break;
      case '?':
        out << "\\?";
        break;
      case '\\':
        out << "\\\\";
        break;
      default:
        if (c >= 32 && c < 127) {
          out << static_cast<char>(c);
        } else {
          // Fixed-width octal escapes preserve non-ASCII bytes.
          out << '\\' << (c >> 6) << ((c >> 3) & 7) << (c & 7);
        }
    }
  }
  out << '"';
}

void generate(std::ostream& out, const std::string& source_dir, const std::string& manifest)
{
  const auto names = read_manifest(manifest);
  out << "#pragma once\n\nnamespace nep_jit_sources\n{\n";
  for (size_t i = 0; i < names.size(); ++i) {
    const std::string data = read_file(source_dir + "/" + names[i]);
    out << "static const char source_" << i << "[] =\n";
    for (size_t begin = 0; begin < data.size();) {
      size_t end = data.find_first_of("\r\n", begin);
      if (end == std::string::npos) {
        end = data.size();
      } else {
        if (data[end++] == '\r' && end < data.size() && data[end] == '\n') {
          ++end;
        }
      }
      out << "  ";
      write_literal(out, data, begin, end);
      out << (end == data.size() ? ";\n\n" : "\n");
      begin = end;
    }
  }
  out << "struct Source {\n"
         "  const char* name;\n"
         "  const char* text;\n"
         "  bool is_header;\n"
         "};\n\n"
         "static const Source sources[] = {\n";
  for (size_t i = 0; i < names.size(); ++i) {
    const auto& name = names[i];
    const bool is_header = name.size() < 3 || name.compare(name.size() - 3, 3, ".cu") != 0;
    out << "  {";
    write_literal(out, name, 0, name.size());
    out << ", source_" << i << ", " << (is_header ? "true" : "false") << "},\n";
  }
  out << "};\n}\n";
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 4) {
    std::cerr << "Usage: " << argv[0] << " <source-dir> <manifest> <output>\n";
    return 1;
  }
  const std::string output = argv[3];
  const std::string temporary = output + ".tmp";
  try {
    std::ofstream out(temporary, std::ios::binary);
    if (!out) {
      throw std::runtime_error("Cannot create " + temporary);
    }
    generate(out, argv[1], argv[2]);
    out.close();
    if (!out) {
      throw std::runtime_error("Cannot write " + temporary);
    }
    // Publish the generated header only after it has been completely written.
#ifdef _WIN32
    if (!MoveFileExA(temporary.c_str(), output.c_str(), MOVEFILE_REPLACE_EXISTING)) {
#else
    if (std::rename(temporary.c_str(), output.c_str()) != 0) {
#endif
      throw std::runtime_error("Cannot replace " + output);
    }
  } catch (const std::exception& error) {
    std::remove(temporary.c_str());
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
