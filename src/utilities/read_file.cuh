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
#include <string>
#include <vector>

int is_valid_int(const char*, int*);
int is_valid_int(const std::string&, int*);
int is_valid_real(const char*, double*);
int is_valid_real(const std::string&, double*);
std::vector<std::string> get_potential_header(const std::string& filename_potential);
std::vector<std::string> get_atom_symbols(const std::string& filename_potential);
std::string get_potential_model(const std::string& potential_file_name);
bool is_nep_charge_potential(const std::string& potential_file_name);
