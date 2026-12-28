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

#include "atom.cuh"
#include "box.cuh"
#include "measure/modify/deform.cuh"
#include "measure/sample.cuh"
#include "multigpu.cuh"
#include "read_xyz.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>

const std::map<std::string, double> MASS_TABLE{
  {"H", 1.0080000000},
  {"He", 4.0026020000},
  {"Li", 6.9400000000},
  {"Be", 9.0121831000},
  {"B", 10.8100000000},
  {"C", 12.0110000000},
  {"N", 14.0070000000},
  {"O", 15.9990000000},
  {"F", 18.9984031630},
  {"Ne", 20.1797000000},
  {"Na", 22.9897692800},
  {"Mg", 24.3050000000},
  {"Al", 26.9815385000},
  {"Si", 28.0850000000},
  {"P", 30.9737619980},
  {"S", 32.0600000000},
  {"Cl", 35.4500000000},
  {"Ar", 39.9480000000},
  {"K", 39.0983000000},
  {"Ca", 40.0780000000},
  {"Sc", 44.9559080000},
  {"Ti", 47.8670000000},
  {"V", 50.9415000000},
  {"Cr", 51.9961000000},
  {"Mn", 54.9380440000},
  {"Fe", 55.8450000000},
  {"Co", 58.9331940000},
  {"Ni", 58.6934000000},
  {"Cu", 63.5460000000},
  {"Zn", 65.3800000000},
  {"Ga", 69.7230000000},
  {"Ge", 72.6300000000},
  {"As", 74.9215950000},
  {"Se", 78.9710000000},
  {"Br", 79.9040000000},
  {"Kr", 83.7980000000},
  {"Rb", 85.4678000000},
  {"Sr", 87.6200000000},
  {"Y", 88.9058400000},
  {"Zr", 91.2240000000},
  {"Nb", 92.9063700000},
  {"Mo", 95.9500000000},
  {"Tc", 98},
  {"Ru", 101.0700000000},
  {"Rh", 102.9055000000},
  {"Pd", 106.4200000000},
  {"Ag", 107.8682000000},
  {"Cd", 112.4140000000},
  {"In", 114.8180000000},
  {"Sn", 118.7100000000},
  {"Sb", 121.7600000000},
  {"Te", 127.6000000000},
  {"I", 126.9044700000},
  {"Xe", 131.2930000000},
  {"Cs", 132.9054519600},
  {"Ba", 137.3270000000},
  {"La", 138.9054700000},
  {"Ce", 140.1160000000},
  {"Pr", 140.9076600000},
  {"Nd", 144.2420000000},
  {"Pm", 145},
  {"Sm", 150.3600000000},
  {"Eu", 151.9640000000},
  {"Gd", 157.2500000000},
  {"Tb", 158.9253500000},
  {"Dy", 162.5000000000},
  {"Ho", 164.9303300000},
  {"Er", 167.2590000000},
  {"Tm", 168.9342200000},
  {"Yb", 173.0450000000},
  {"Lu", 174.9668000000},
  {"Hf", 178.4900000000},
  {"Ta", 180.9478800000},
  {"W", 183.8400000000},
  {"Re", 186.2070000000},
  {"Os", 190.2300000000},
  {"Ir", 192.2170000000},
  {"Pt", 195.0840000000},
  {"Au", 196.9665690000},
  {"Hg", 200.5920000000},
  {"Tl", 204.3800000000},
  {"Pb", 207.2000000000},
  {"Bi", 208.9804000000},
  {"Po", 210},
  {"At", 210},
  {"Rn", 222},
  {"Fr", 223},
  {"Ra", 226},
  {"Ac", 227},
  {"Th", 232.0377000000},
  {"Pa", 231.0358800000},
  {"U", 238.0289100000},
  {"Np", 237},
  {"Pu", 244},
  {"Am", 243},
  {"Cm", 247},
  {"Bk", 247},
  {"Cf", 251},
  {"Es", 252},
  {"Fm", 257},
  {"Md", 258},
  {"No", 259},
  {"Lr", 262}};

double Atom::default_mass(const std::string& symbol)
{
  const auto it = MASS_TABLE.find(symbol);
  if (it == MASS_TABLE.end()) {
    const auto message =
      "No default mass for atom symbol " + symbol + ". Specify the atom mass explicitly.";
    PRINT_INPUT_ERROR(message.c_str());
  }
  return it->second;
}

int Atom::get_type(const std::string& symbol) const
{
  for (int t = 0; t < static_cast<int>(type_symbols.size()); ++t) {
    if (type_symbols[t] == symbol) {
      return t;
    }
  }
  return -1;
}

std::vector<int> Atom::map_types(const std::vector<std::string>& symbols) const
{
  std::vector<int> type_map(type_symbols.size(), -1);
  for (size_t t = 0; t < type_symbols.size(); ++t) {
    const auto it = std::find(symbols.begin(), symbols.end(), type_symbols[t]);
    if (it != symbols.end()) {
      type_map[t] = static_cast<int>(it - symbols.begin());
    }
  }
  std::vector<int> mapped_types(cpu_type.size());
  for (size_t n = 0; n < cpu_type.size(); ++n) {
    mapped_types[n] = type_map[cpu_type[n]];
  }
  return mapped_types;
}

int Atom::number_of_type(const std::string& symbol) const
{
  const int type_index = get_type(symbol);
  if (type_index < 0) {
    return 0;
  }
  return cpu_type_size[type_index];
}

void Atom::update_type_size()
{
  cpu_type_size.assign(type_symbols.size(), 0);
  for (const int type : cpu_type) {
    ++cpu_type_size[type];
  }
}

void Atom::print_type_size() const
{
  const int number_of_types = static_cast<int>(type_symbols.size());
  if (number_of_types == 1) {
    printf("There is only one atom type.\n");
  } else {
    printf("There are %d atom types.\n", number_of_types);
  }
  for (int t = 0; t < number_of_types; ++t) {
    printf("    %d atoms of type %d.\n", cpu_type_size[t], t);
  }
}

static __global__ void gpu_update_unwrapped_position(
  const int number_of_atoms,
  const Box box,
  const double* position,
  const int* image,
  double* unwrapped_position)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    const int ix = image[n];
    const int iy = image[n + number_of_atoms];
    const int iz = image[n + number_of_atoms * 2];
    unwrapped_position[n] = position[n] + box.cpu_h[0] * ix + box.cpu_h[1] * iy + box.cpu_h[2] * iz;
    unwrapped_position[n + number_of_atoms] =
      position[n + number_of_atoms] + box.cpu_h[3] * ix + box.cpu_h[4] * iy + box.cpu_h[5] * iz;
    unwrapped_position[n + number_of_atoms * 2] =
      position[n + number_of_atoms * 2] + box.cpu_h[6] * ix + box.cpu_h[7] * iy + box.cpu_h[8] * iz;
  }
}

void Atom::enable_unwrapped_position()
{
  const size_t required_size = 3 * static_cast<size_t>(number_of_atoms);
  if (unwrapped_position.size() < required_size) {
    unwrapped_position.resize(required_size);
    unwrapped_position.copy_from_device(position_per_atom.data());
    position_image.resize(required_size, 0);
  }
}

void Atom::update_unwrapped_position(const Box& box, gpuStream_t stream)
{
  if (unwrapped_position.size() == 0)
    return;

  gpu_update_unwrapped_position<<<(number_of_atoms - 1) / 128 + 1, 128, 0, stream>>>(
    number_of_atoms,
    box,
    position_per_atom.data(),
    position_image.data(),
    unwrapped_position.data());
  GPU_CHECK_KERNEL
}

void MultiGPU::enable_unwrapped_position()
{
  if (unwrapped_enabled_)
    return;
  synchronize();
  for (auto local : make_atom_range(this))
    local.atom.enable_unwrapped_position();
  synchronize();
  unwrapped_enabled_ = true;
}

void MultiGPU::update_unwrapped_position(const Box& box)
{
  if (!unwrapped_enabled_)
    return;
  for (auto local : make_atom_range(this)) {
    auto& atom = local.atom;
    const size_t size = atom.position_per_atom.size();
    if (atom.unwrapped_position.size() != size)
      MultiGPU::resize_field(atom.unwrapped_position, size);
    if (size)
      atom.update_unwrapped_position(box, local.stream);
  }
  synchronize();
}

template <typename T>
void MultiGPU::Partition::select_field(
  const std::vector<T>& source, std::vector<T>& local, size_t width, size_t stride) const
{
  const size_t n = cpu_global_id.size();
  local.resize(n * width);
  for (size_t i = 0; i < n; ++i)
    for (size_t d = 0; d < width; ++d)
      local[i + d * n] = source[cpu_global_id[i] + d * stride];
}

void MultiGPU::Partition::update_groups(const std::vector<Group>& groups)
{
  group.resize(groups.size());
  for (size_t m = 0; m < group.size(); ++m) {
    auto& local = group[m];
    local.number = groups[m].number;
    select_field(groups[m].cpu_label, local.cpu_label);
    local.update();
  }
}

void MultiGPU::Partition::initialize_atoms(
  const Atom& global, const std::vector<Group>& groups, GPU_Vector<double>& thermo)
{
  const size_t N = global.number_of_atoms;
  const int n = static_cast<int>(cpu_global_id.size());
  if (n > INT_MAX / 9)
    PRINT_INPUT_ERROR("Too many atoms in one GPU partition.");
  atom.number_of_atoms = n;
  atom.type_symbols = global.type_symbols;
  update_groups(groups);
  select_field(global.cpu_type, atom.cpu_type);
  select_field(global.cpu_mass, atom.cpu_mass);
  select_field(global.cpu_charge, atom.cpu_charge);
  select_field(global.cpu_position_per_atom, atom.cpu_position_per_atom, 3, N);
  select_field(global.cpu_velocity_per_atom, atom.cpu_velocity_per_atom, 3, N);
  atom.has_spin = global.has_spin;
  atom.spin_velocity_initialized = global.spin_velocity_initialized;
  if (atom.has_spin) {
    select_field(global.cpu_spin_per_atom, atom.cpu_spin_per_atom, 3, N);
    select_field(global.cpu_spin_velocity_per_atom, atom.cpu_spin_velocity_per_atom, 3, N);
  }

  gpu_detail::Device_Guard guard(device_id);
  create_streams();
  allocate_memory_gpu(group, atom, thermo);
  atom.position_image.resize(3 * n, 0);
  global_id.resize(n);
  global_id.copy_from_host(cpu_global_id.data());
  CHECK(gpuStreamSynchronize(nullptr));

  std::vector<int>().swap(atom.cpu_type);
  std::vector<double>().swap(atom.cpu_mass);
  std::vector<float>().swap(atom.cpu_charge);
  std::vector<double>().swap(atom.cpu_position_per_atom);
  std::vector<double>().swap(atom.cpu_velocity_per_atom);
  std::vector<double>().swap(atom.cpu_spin_per_atom);
  std::vector<double>().swap(atom.cpu_spin_velocity_per_atom);
}

void MultiGPU::Partition::resize_owned(int n)
{
  if (atom.number_of_atoms == n)
    return;
  atom.number_of_atoms = n;
  resize_field(global_id, n);
  resize_field(atom.type, n);
  resize_field(atom.mass, n);
  resize_field(atom.charge, n);
  resize_field(atom.position_per_atom, 3 * n);
  resize_field(atom.velocity_per_atom, 3 * n);
  resize_field(atom.position_image, 3 * n);
  resize_field(atom.potential_per_atom, n);
  resize_field(atom.force_per_atom, 3 * n);
  resize_field(atom.virial_per_atom, 9 * n);
  if (atom.has_spin) {
    resize_field(atom.spin_per_atom, 3 * n);
    resize_field(atom.spin_velocity_per_atom, 3 * n);
    resize_field(atom.mforce_per_atom, 3 * n);
  }
}

void MultiGPU::update_metadata()
{
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& moved = partitions_[p].exchange.moved;
    if (moved.empty())
      continue;
    auto& ids = partitions_[p].cpu_global_id;
    for (int& index : moved) {
      const int id = ids[index];
      ids[index] = -1;
      index = id;
    }
    ids.erase(std::remove(ids.begin(), ids.end(), -1), ids.end());
  }
  for (int p = 0; p < number_of_partitions_; ++p) {
    const auto& route = migration_[p];
    if (!route.active)
      continue;
    auto& part = partitions_[p];
    auto& ids = part.cpu_global_id;
    if (ids.size() != size_t(route.kept))
      PRINT_INPUT_ERROR("Invalid migration of global atom indices.");
    ids.resize(route.count);
    for (int q = 0; q < number_of_partitions_; ++q) {
      const auto& block = route.incoming[q];
      if (block.size)
        std::copy_n(
          partitions_[q].exchange.moved.data() + block.start,
          block.size,
          ids.data() + block.offset);
    }
    part.update_groups(*group_);
    gpu_detail::Device_Guard guard(part.device_id);
    for (auto& g : part.group) {
      resize_field(g.label, g.cpu_label.size());
      resize_field(g.contents, g.cpu_contents.size());
      g.label.copy_from_host_async(g.cpu_label.data(), part.stream.get());
      g.size.copy_from_host_async(g.cpu_size.data(), part.stream.get());
      g.size_sum.copy_from_host_async(g.cpu_size_sum.data(), part.stream.get());
      g.contents.copy_from_host_async(g.cpu_contents.data(), part.stream.get());
    }
  }
}

template <typename T>
void MultiGPU::Partition::begin_readback(GPU_Vector<T>& source)
{
  constexpr size_t limit = 32 * 1024 * 1024;
  const size_t bytes = source.size() * sizeof(T);
  if (bytes > limit)
    return;
  if (bytes > readback.size())
    readback.resize(std::min(bytes + bytes / 8, limit));
  source.copy_to_host_async(reinterpret_cast<T*>(readback.data()), stream.get());
}

template <typename T>
const T* MultiGPU::Partition::finish_readback(GPU_Vector<T>& source, std::vector<T>& scratch)
{
  CHECK(gpuStreamSynchronize(stream.get()));
  if (source.size() * sizeof(T) <= readback.size())
    return reinterpret_cast<const T*>(readback.data());
  scratch.resize(source.size());
  source.copy_to_host(scratch.data());
  return scratch.data();
}

static bool index_partition(
  const std::vector<int>& ids, int p, std::vector<signed char>& owner, int* local = nullptr)
{
  for (size_t i = 0; i < ids.size(); ++i) {
    const size_t id = ids[i];
    if (id >= owner.size() || owner[id] != -1)
      return false;
    owner[id] = static_cast<signed char>(p);
    if (local)
      local[id] = static_cast<int>(i);
  }
  return true;
}

void MultiGPU::validate_order()
{
  if (validated_generation_ == atom_generation_)
    return;
  const size_t total = number_of_atoms();
  std::vector<signed char> owner(total, -1);
  size_t count = 0;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    if (part.cpu_global_id.size() != size_t(part.atom.number_of_atoms))
      PRINT_INPUT_ERROR("Invalid partition data size.");
    if (!index_partition(part.cpu_global_id, p, owner))
      PRINT_INPUT_ERROR("Invalid global atom index.");
    count += part.cpu_global_id.size();
  }
  if (count != total)
    PRINT_INPUT_ERROR("Missing atoms in partition data.");
  validated_generation_ = atom_generation_;
}

template <typename T>
void MultiGPU::gather(
  GPU_Vector<T> Atom::* field,
  std::vector<T>& values,
  GPU_Vector<T>* source,
  std::vector<T>* scratch,
  bool ready)
{
  validate_order();
  if (!ready)
    synchronize();
  const size_t total = number_of_atoms();
  size_t width = 0;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    const size_t n = part.atom.number_of_atoms;
    if (!n)
      continue;
    auto& data = source ? source[p] : part.atom.*field;
    if (!width)
      width = data.size() / n;
    if (!width || data.size() != width * n)
      PRINT_INPUT_ERROR("Invalid partition data size.");
    gpu_detail::Device_Guard guard(part.device_id);
    part.begin_readback(data);
  }
  values.resize(width * total);
  std::vector<T> buffer;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    const size_t n = part.atom.number_of_atoms;
    if (!n)
      continue;
    auto& data = source ? source[p] : part.atom.*field;
    gpu_detail::Device_Guard guard(part.device_id);
    const auto* local = part.finish_readback(data, scratch ? *scratch : buffer);
    for (size_t i = 0; i < n; ++i)
      for (size_t d = 0; d < width; ++d)
        values[part.cpu_global_id[i] + d * total] = local[i + d * n];
  }
}

template void MultiGPU::gather(
  GPU_Vector<double> Atom::*,
  std::vector<double>&,
  GPU_Vector<double>*,
  std::vector<double>*,
  bool);
template void MultiGPU::gather(
  GPU_Vector<float> Atom::*, std::vector<float>&, GPU_Vector<float>*, std::vector<float>*, bool);
template void MultiGPU::gather(
  GPU_Vector<int> Atom::*, std::vector<int>&, GPU_Vector<int>*, std::vector<int>*, bool);

template <typename T>
void MultiGPU::scatter(
  GPU_Vector<T> Atom::* field, const std::vector<T>& values, GPU_Vector<T>* target)
{
  validate_order();
  if (!target)
    synchronize();
  const size_t total = number_of_atoms();
  const size_t width = values.size() / total;
  std::vector<T> local;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    const size_t n = part.atom.number_of_atoms;
    if (!n)
      continue;
    auto& data = target ? target[p] : part.atom.*field;
    if (!width || values.size() != width * total || data.size() != width * n)
      PRINT_INPUT_ERROR("Invalid distributed atom field.");
    gpu_detail::Device_Guard guard(part.device_id);
    part.select_field(values, local, width, total);
    data.copy_from_host_async(local.data(), part.stream.get());
    CHECK(gpuStreamSynchronize(part.stream.get()));
  }
}

template void
MultiGPU::scatter(GPU_Vector<double> Atom::*, const std::vector<double>&, GPU_Vector<double>*);
template void
MultiGPU::scatter(GPU_Vector<float> Atom::*, const std::vector<float>&, GPU_Vector<float>*);
template void MultiGPU::scatter(GPU_Vector<int> Atom::*, const std::vector<int>&, GPU_Vector<int>*);

void Local_Atom_Range::gather(GPU_Vector<double> Atom::* field, std::vector<double>& values) const
{
  if (multi_) {
    multi_->gather(field, values);
    return;
  }
  const auto& data = global().*field;
  values.resize(data.size());
  data.copy_to_host(values.data());
}

void Local_Atom_Range::scatter(
  GPU_Vector<double> Atom::* field, const std::vector<double>& values) const
{
  if (multi_) {
    multi_->scatter(field, values);
    return;
  }
  auto& data = global().*field;
  if (data.size() != values.size())
    PRINT_INPUT_ERROR("Atom field size mismatch.");
  data.copy_from_host(values.data());
}

Structure_Data Structure_Data::Partition::bind(MultiGPU& gpu, int p)
{
  const auto& local = gpu.partition(p);
  groups = &local.group;
  global_ids = &local.cpu_global_id;
  cells.candidates = local.candidates();
  cells.global_id = local.local_id.data();
  return {local.local_type, local.local_position, cells, local.atom.number_of_atoms, nullptr, this};
}

void Structure_Data::Partition::collect_rows(
  const GPU_Vector<double>& buffer, std::vector<double>& values, size_t columns)
{
  const auto& ids = *global_ids;
  host.resize(ids.size() * columns);
  buffer.copy_to_host(host.data(), host.size());
  for (size_t i = 0; i < ids.size(); ++i)
    std::copy_n(host.data() + i * columns, columns, values.data() + size_t(ids[i]) * columns);
}

const double*
MultiGPU::read_partials(const GPU_Vector<double>* partial, size_t width, bool include_empty)
{
  const size_t size = number_of_partitions_ * width;
  if (partial_sums_.size() < size)
    partial_sums_.resize(size);
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto* output = partial_sums_.data() + width * p;
    if (!include_empty && !part.atom.number_of_atoms) {
      std::fill_n(output, width, 0.0);
      continue;
    }
    if (partial[p].size() < width)
      PRINT_INPUT_ERROR("Insufficient workspace for partition reduction.");
    gpu_detail::Device_Guard guard(part.device_id);
    CHECK(gpuMemcpyAsync(
      output, partial[p].data(), width * sizeof(double), gpuMemcpyDeviceToHost, part.stream.get()));
  }
  for (int p = 0; p < number_of_partitions_; ++p)
    if (include_empty || partitions_[p].atom.number_of_atoms)
      partitions_[p].synchronize_stream(p);
  return partial_sums_.data();
}

void MultiGPU::reduce_sum(
  const GPU_Vector<double>* partial, double* totals, size_t width, bool include_empty)
{
  const auto* values = read_partials(partial, width, include_empty);
  std::fill_n(totals, width, 0.0);
  for (int p = 0; p < number_of_partitions_; ++p) {
    for (size_t i = 0; i < width; ++i)
      totals[i] += values[width * p + i];
  }
}

bool MultiGPU::find_thermo(
  int effective_atoms,
  double volume,
  GPU_Vector<double>& thermo,
  const GPU_Vector<double>* virial,
  double* host,
  int count,
  bool feedback_only,
  double* sample)
{
  const bool publish = publish_thermo_ && !feedback_only;
  if (!sample_thermo_ || feedback_only)
    sample = nullptr;
  if (!publish && !sample && !host)
    return false;
  if (host && (count < 1 || count > 8))
    PRINT_INPUT_ERROR("Invalid number of thermodynamic properties.");
  const int properties = publish || sample ? 8 : count;
  for (int p = 0; p < number_of_partitions_; ++p) {
    auto& part = partitions_[p];
    auto& atom = part.atom;
    if (!atom.number_of_atoms)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    part.thermo_calculator.compute(
      effective_atoms,
      volume,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      virial ? virial[p] : atom.virial_per_atom,
      local_thermo_[p],
      part.stream.get(),
      properties);
  }
  double total[8];
  reduce_sum(local_thermo_, total, properties);
  if (sample)
    std::copy_n(total, 8, sample);
  if (host)
    std::copy_n(total, count, host);
  if (publish) {
    gpu_detail::Device_Guard guard(0);
    thermo.copy_from_host(total, 8);
    CHECK(gpuStreamSynchronize(nullptr));
  }
  return sample != nullptr;
}

const double* Local_Atom_Range::read_partials(
  const GPU_Vector<double>* partial, double* single, size_t width, bool include_empty) const
{
  if (multi_)
    return multi_->read_partials(partial, width, include_empty);
  if (include_empty || number_of_atoms()) {
    if (stream_)
      CHECK(gpuStreamSynchronize(stream_));
    partial->copy_to_host(single, width);
  } else
    std::fill_n(single, width, 0.0);
  return single;
}

void Local_Atom_Range::reduce_sum(
  const GPU_Vector<double>* partial, double* totals, size_t width, bool include_empty) const
{
  if (multi_)
    multi_->reduce_sum(partial, totals, width, include_empty);
  else
    read_partials(partial, totals, width, include_empty);
}

void Local_Atom_Range::resize_partials(std::vector<GPU_Vector<double>>& partial, size_t width)
{
  const int count = static_cast<int>(partial.size());
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(MultiGPU::partition_device(p), count > 1);
    partial[p].resize(width);
  }
}

void MultiGPU::reduce_locals(
  GPU_Vector<double>* partial, std::vector<double>& values, size_t width, Result result)
{
  std::vector<double> previous_broadcast;
  if (width > values.size()) {
    previous_broadcast.swap(values);
    values.resize(width);
  }
  reduce_sum(partial, values.data(), width);
  if (result == Result::Host)
    return;
  for (auto local : make_atom_range(this)) {
    if (!local.atom.number_of_atoms && local.index != 0)
      continue;
    partial[local.index].copy_from_host_async(values.data(), width, local.stream);
    if (result == Result::Root || !local.atom.number_of_atoms)
      CHECK(gpuStreamSynchronize(local.stream));
    if (result == Result::Root)
      break;
  }
}

void MultiGPU::Atom_Samples::select(int n, const int* selected)
{
  const int count = gpu->number_of_partitions();
  target.resize(count);
  for (int p = 0; p < count; ++p) {
    const auto range = Partition::split_range(n, p, count);
    if (!range.count)
      continue;
    blocks.push_back({p, target[p].size(), size_t(range.count), {}, nullptr});
    for (int i = range.begin; i < range.begin + range.count; ++i)
      target[p].push_back(selected ? selected[i] : i);
  }
}

void MultiGPU::Atom_Samples::build_routes()
{
  const int count = gpu->number_of_partitions_;
  routes.resize(count);
  pack.resize(count);
  unpack.resize(count);
  std::vector<signed char> owner(number_of_atoms(), -1);
  std::vector<int> index(number_of_atoms());
  std::vector<int> send[max_partitions], receive[max_partitions];
  for (int p = 0; p < count; ++p) {
    auto& route = routes[p];
    const auto& ids = gpu->partitions_[p].cpu_global_id;
    route.active = true;
    route.count = target[p].size();
    send[p].reserve(ids.size());
    receive[p].resize(target[p].size());
    if (!index_partition(ids, p, owner, index.data()))
      PRINT_INPUT_ERROR("Invalid global atom index in partition layout.");
  }
  for (int p = 0; p < count; ++p) {
    auto* incoming = routes[p].incoming;
    for (int q = 0; q < count; ++q)
      incoming[q] = {static_cast<int>(send[q].size()), 0, 0};
    for (size_t i = 0; i < target[p].size(); ++i) {
      const int id = target[p][i];
      if (id < 0 || id >= number_of_atoms() || owner[id] < 0)
        PRINT_INPUT_ERROR("Per-atom state lost an atom during migration.");
      const int q = owner[id];
      receive[p][i] = incoming[q].size++;
      send[q].push_back(index[id]);
    }
    for (int q = 1; q < count; ++q)
      incoming[q].offset = incoming[q - 1].offset + incoming[q - 1].size;
    for (size_t i = 0; i < target[p].size(); ++i)
      receive[p][i] += incoming[owner[target[p][i]]].offset;
  }
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(gpu->device_id(p));
    MultiGPU::resize_field(pack[p], send[p].size());
    MultiGPU::resize_field(unpack[p], receive[p].size());
    pack[p].copy_from_host_async(send[p].data(), gpu->stream(p));
    unpack[p].copy_from_host_async(receive[p].data(), gpu->stream(p));
  }
  for (int p = 0; p < count; ++p)
    gpu->partitions_[p].synchronize_stream(p);
}

static __global__ void pack_samples(
  size_t count,
  size_t n,
  const int* index,
  const double* values,
  const double* virial,
  int virial_count,
  int direction,
  double* send)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const size_t atom = index[i];
  double* packet = send + i * (3 + virial_count);
  for (int d = 0; d < 3; ++d)
    packet[d] = values[d * n + atom];
  const int tensor[3][3] = {{0, 3, 4}, {6, 1, 5}, {7, 8, 2}};
  for (int d = 0; d < virial_count; ++d) {
    const int component = tensor[direction][d];
    packet[3 + d] = virial[component * n + atom];
  }
}

static __global__ void unpack_samples(
  MultiGPU::Atom_Samples::Block block, const int* index, const double* receive, int width, int step)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= block.size)
    return;
  const size_t atom = index[block.offset + i];
  for (int d = 0; d < width; ++d)
    block.fields[d][step * block.size + i] = receive[atom * width + d];
}

void MultiGPU::Atom_Samples::sample(GPU_Vector<double> Atom::* field, int direction)
{
  if (direction >= 3)
    PRINT_INPUT_ERROR("Invalid virial components for atom sampling.");
  if (routes.empty() || generation != gpu->atom_generation_) {
    build_routes();
    generation = gpu->atom_generation_;
  }
  const int virial_count = direction < 0 ? 0 : 3;
  width = 3 + virial_count;
  const size_t bytes = width * sizeof(double);
  for (int p = 0; p < gpu->number_of_partitions_; ++p) {
    auto& part = gpu->partition(p);
    gpu_detail::Device_Guard guard(part.device_id);
    const auto& atom = part.atom;
    const size_t n = atom.number_of_atoms;
    const size_t count = pack[p].size();
    auto* send = Partition::state_buffer(part.state_send, count * bytes);
    if (!count)
      continue;
    if ((atom.*field).size() != 3 * n || (virial_count && atom.virial_per_atom.size() != 9 * n))
      PRINT_INPUT_ERROR("Invalid partition data size for transport sampling.");
    pack_samples<<<(count + 127) / 128, 128, 0, part.stream.get()>>>(
      count,
      n,
      pack[p].data(),
      (atom.*field).data(),
      atom.virial_per_atom.data(),
      virial_count,
      direction,
      reinterpret_cast<double*>(send));
    GPU_CHECK_KERNEL
  }
  gpu->transfer_state(routes.data(), bytes);
}

Local_Atoms MultiGPU::Atom_Samples::store(size_t i, int step) const
{
  auto atoms = local(i);
  const auto& block = blocks[i];
  const int p = block.partition;
  unpack_samples<<<(block.size + 127) / 128, 128, 0, atoms.stream>>>(
    block,
    unpack[p].data(),
    reinterpret_cast<const double*>(gpu->partitions_[p].state_receive.data()),
    width,
    step);
  GPU_CHECK_KERNEL
  return atoms;
}

int MultiGPU::Atom_Samples::global_id(size_t i, size_t j) const
{
  const auto& block = blocks[i];
  return target[block.partition][block.offset + j];
}

Local_Atoms MultiGPU::Atom_Samples::local(size_t i) const
{
  const int p = blocks[i].partition;
  return Local_Atoms(gpu->partition(p), p);
}

const double*
MultiGPU::Atom_Samples::read_block(size_t i, size_t width, GPU_Pinned_Vector<double>& partial) const
{
  const size_t batch = gpu->number_of_partitions();
  if (!i)
    partial.resize(width * std::min(batch, blocks.size()));
  if (i % batch == 0) {
    for (size_t j = i; j < std::min(i + batch, blocks.size()); ++j) {
      auto atoms = local(j);
      CHECK(gpuMemcpyAsync(
        partial.data() + (j - i) * width,
        blocks[j].sum,
        width * sizeof(double),
        gpuMemcpyDeviceToHost,
        atoms.stream));
    }
  }
  auto atoms = local(i);
  CHECK(gpuStreamSynchronize(atoms.stream));
  return partial.data() + (i % batch) * width;
}

void MultiGPU::configure_integration(Integration mode)
{
  integration_ = mode;
  prepare_thermo(true);
}

bool MultiGPU::uses_partition_streams() const
{
  return integration_ == Integration::Streams || integration_ == Integration::ScaleAfterThermo;
}

void MultiGPU::prepare_thermo(bool last_step, bool sample)
{
  if (!distributed())
    return;
  const bool on_host = uses_partition_streams() || integration_ == Integration::HostThermo;
  publish_thermo_ = !on_host || last_step;
  sample_thermo_ = on_host && sample;
}

void MultiGPU::finish_updates(bool updated)
{
  if (updated && !uses_partition_streams())
    synchronize();
}

void MultiGPU::finish_integration(const Box& box, bool read_atoms, bool unwrapped)
{
  if (!distributed()) {
    atom_->update_unwrapped_position(box);
    return;
  }
  finish_updates();
  if (unwrapped_enabled_ && (unwrapped || atom_->has_spin))
    update_unwrapped_position(box);
  else if (
    uses_partition_streams() && read_atoms &&
    (integration_ == Integration::ScaleAfterThermo || (!sample_thermo_ && !publish_thermo_)))
    synchronize();
  check_box(box);
}

bool MultiGPU::scale_ghosts_for_sampling(int components, const double* factors) const
{
  if (!(structure_cutoff > 0))
    return false;
  double minimum = factors[0];
  if (components == 3)
    minimum = std::min({factors[0], factors[1], factors[2]});
  if (components == 6) {
    double distortion = 0;
    for (int i = 0; i < 9; ++i) {
      double change = factors[i] - (i % 4 == 0);
      distortion += change * change;
    }
    minimum = 1.0 - sqrt(distortion);
  }
  if (!(minimum * cutoff() >= structure_cutoff))
    PRINT_INPUT_ERROR("NPT deformation exceeds the structure neighbor margin. Reduce the time "
                      "step or analysis cutoff, or use one GPU.");
  return true;
}

void MultiGPU::change_box(const Box& box, const double deformation_matrix[3][3])
{
  if (distributed() && !initialized()) {
    auto& x = atom_->cpu_position_per_atom;
    const int n = atom_->number_of_atoms;
    for (int i = 0; i < n; ++i) {
      double old[3] = {x[i], x[i + n], x[i + 2 * n]};
      for (int d = 0; d < 3; ++d)
        x[i + d * n] = deformation_matrix[d][0] * old[0] + deformation_matrix[d][1] * old[1] +
                       deformation_matrix[d][2] * old[2];
    }
  } else {
    check_box(box);
    deform_atoms(make_atom_range(*atom_), deformation_matrix);
    synchronize();
  }
}

void Local_Atom_Range::scale_positions(
  int components,
  const double* factors,
  void (*scale)(int, double*, int, const double*, gpuStream_t)) const
{
  const bool sample = multi_ && multi_->scale_ghosts_for_sampling(components, factors);
  for (auto local : *this) {
    auto& atom = local.atom;
    scale(atom.number_of_atoms, atom.position_per_atom.data(), components, factors, local.stream);
    if (sample) {
      auto& position = multi_->local_position(local.index);
      scale(
        static_cast<int>(position.size() / 3), position.data(), components, factors, local.stream);
    }
  }
}
